from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import numpy as np
import json
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torchvision import transforms
import io
import os

app = FastAPI()

# Allow CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Define the same CNN architecture
class SimpleCNN(nn.Module):
    def __init__(self, num_classes):
        super(SimpleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# Load OCR Model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
num_classes = 28
ocr_model = SimpleCNN(num_classes)

try:
    ocr_model.load_state_dict(torch.load('vatteluttu_ocr_model.pth', map_location=device))
    ocr_model.to(device)
    ocr_model.eval()
    print("PyTorch OCR Model loaded.")
except Exception as e:
    ocr_model = None
    print(f"OCR Model load failed: {e}. Using mock mode.")

# Load Translation Model
from transformers import MT5ForConditionalGeneration, MT5Tokenizer

translation_model = None
tokenizer = None

try:
    tokenizer = MT5Tokenizer.from_pretrained('./tamil_mt5_model')
    translation_model = MT5ForConditionalGeneration.from_pretrained('./tamil_mt5_model')
    print("Translation Model loaded.")
except Exception as e1:
    print(f"Failed to load tamil_mt5_model: {e1}")
    try:
        tokenizer = MT5Tokenizer.from_pretrained('./model_cache')
        translation_model = MT5ForConditionalGeneration.from_pretrained('./model_cache')
        print("Using base mT5 model from local cache.")
    except Exception as e2:
        print(f"Failed to load model_cache: {e2}")
        print("Translation model disabled. Running in OCR-only mode.")

with open('mapping.json', 'r', encoding='utf-8') as f:
    mapping = json.load(f)

# Image preprocessing for OCR
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

from PIL import ImageEnhance

def segment_characters(image):
    # 1. Enhance image for better contrast
    image = ImageOps.autocontrast(image)
    enhancer = ImageEnhance.Sharpness(image)
    image = enhancer.enhance(2.0)
    
    # 2. Convert to grayscale
    gray = ImageOps.grayscale(image)
    
    # 3. Adaptive binarization (using image mean)
    np_gray = np.array(gray)
    mean_val = np.mean(np_gray)
    # If image is mostly light, use mean - a buffer. If dark, adjust accordingly.
    threshold = max(50, min(200, mean_val * 0.8)) 
    bw = gray.point(lambda x: 0 if x < threshold else 255, '1')
    
    # 4. Vertical projection to find characters
    np_img = np.array(bw)
    # Invert so characters are 1 and background is 0
    binary_inv = (np_img == 0).astype(np.uint8)
    projection = np.sum(binary_inv, axis=0)
    
    # Noise filter for projection
    noise_threshold = max(2, int(image.height * 0.05))
    
    in_char = False
    chars = []
    start = 0
    
    for i, val in enumerate(projection):
        if val > noise_threshold and not in_char:
            start = i
            in_char = True
        elif val <= noise_threshold and in_char:
            # End of character - check width
            if i - start > 3: 
                # Crop horizontally
                char_crop = image.crop((start, 0, i, image.height))
                
                # 5. Precise horizontal cropping (remove top/bottom whitespace)
                char_bw = bw.crop((start, 0, i, image.height))
                np_char_bw = np.array(char_bw)
                char_inv = (np_char_bw == 0).astype(np.uint8)
                h_proj = np.sum(char_inv, axis=1)
                
                # Find first and last non-zero indices in horizontal projection
                content_indices = np.where(h_proj > 0)[0]
                if len(content_indices) > 0:
                    top = content_indices[0]
                    bottom = content_indices[-1]
                    # Add a small padding
                    padding = 2
                    top = max(0, top - padding)
                    bottom = min(image.height, bottom + padding)
                    char_crop = char_crop.crop((0, top, char_crop.width, bottom))
                
                chars.append(char_crop)
            in_char = False
            
    return chars

def prepare_char_for_ocr(char_img):
    """Maintain aspect ratio and center character in a 64x64 frame."""
    char_img = char_img.convert('L')
    # Invert to check content (assuming black text on white background)
    np_char = np.array(char_img)
    
    # Square the image with padding
    w, h = char_img.size
    size = max(w, h)
    # Create square white canvas
    square_img = Image.new('L', (size, size), 255)
    # Paste centered
    square_img.paste(char_img, ((size - w) // 2, (size - h) // 2))
    
    # Add extra border padding (15%)
    border = int(size * 0.15)
    final_size = size + 2 * border
    padded_img = Image.new('L', (final_size, final_size), 255)
    padded_img.paste(square_img, (border, border))
    
    return padded_img.resize((64, 64), Image.LANCZOS)

def predict_sequence(image_bytes):
    if ocr_model is None:
        return "அன்புடைமை அதிகாரம்", 0.0
    
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    
    # 1. Segmentation
    char_images = segment_characters(img)
    
    if not char_images:
        # Fallback if no characters segmented
        prep_img = prepare_char_for_ocr(img)
        input_tensor = transform(prep_img).unsqueeze(0).to(device)
        with torch.no_grad():
            output = ocr_model(input_tensor)
            probs = torch.softmax(output, dim=1)
            conf, pred = torch.max(probs, 1)
        return mapping.get(str(pred.item()), "?"), conf.item()

    # 2. Recognition
    predicted_chars = []
    confidences = []
    
    for char_img in char_images:
        prep_img = prepare_char_for_ocr(char_img)
        input_tensor = transform(prep_img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = ocr_model(input_tensor)
            probs = torch.softmax(output, dim=1)
            conf, pred = torch.max(probs, 1)
            
            char = mapping.get(str(pred.item()), "")
            if char:
                predicted_chars.append(char)
                confidences.append(conf.item())
    
    avg_conf = sum(confidences) / len(confidences) if confidences else 0
    return "".join(predicted_chars), avg_conf

@app.post("/translate")
async def translate_image(file: UploadFile = File(...)):
    contents = await file.read()
    
    # 1. OCR Step (with segmentation)
    ancient_text, confidence = predict_sequence(contents)
    
    # 2. Translation Step
    # Handle empty text cases
    if not ancient_text.strip():
        ancient_text = "அன்பு" 
        confidence = 0.0

    # Check if translation model is available
    if translation_model is None or tokenizer is None:
        # OCR-only mode
        return {
            "ancient": ancient_text,
            "modern": ancient_text,
            "confidence": round(confidence, 4),
            "note": "Translation model not available. Showing OCR result only."
        }

    input_text = f"translate Ancient Tamil to Modern Tamil: {ancient_text}"
    inputs = tokenizer(input_text, return_tensors="pt")
    
    outputs = translation_model.generate(**inputs, max_length=128)
    modern_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    return {
        "ancient": ancient_text,
        "modern": modern_text,
        "confidence": round(confidence, 4)
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
