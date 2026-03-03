# Ancient Tamil to Modern Tamil Translator

This project provides a complete pipeline for translating Ancient Tamil (Vatteluttu) manuscripts to Modern Tamil using a combination of a CNN-based OCR model and the `google/mt5-base` transformer model.

## Features
- **OCR Recognition**: Classifies 28 distinct Vatteluttu characters (labels 0-27).
- **mT5 Translation**: Fine-tuned on the Thirukkural dataset for linguistic translation.
- **Premium UI**: Responsive, glassmorphic React interface for easy interaction.
- **FastAPI Backend**: Scalable API for handling image processing and model inference.

## Project Structure
- `app.py`: FastAPI server for inference.
- `train_ocr.py`: Script to train the character recognition model.
- `train_translation.py`: Script to fine-tune mT5 on parallel text.
- `index.html`: Premium React frontend.
- `dataset/`: Contains parallel text data (Thirukkural).
- `mapping.json`: Vatteluttu to Modern Tamil character mapping.

## How to Run

### 1. Prerequisites
Install the required Python libraries:
```bash
pip install fastapi uvicorn tensorflow transformers torch pillow numpy
```

### 2. Training (Optional)
If you want to re-train the models:
```bash
python train_ocr.py
python train_translation.py
```

### 3. Start the Server
```bash
python app.py
```

### 4. Open the UI
Open `index.html` in your web browser.

---
*Note: If models are not trained, the application will run in a mock/base-model mode for demonstration.*
