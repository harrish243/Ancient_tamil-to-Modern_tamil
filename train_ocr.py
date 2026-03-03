import tensorflow as tf
from tensorflow.keras import layers, models
import os
import numpy as np
from PIL import Image

def load_data(data_dir):
    images = []
    labels = []
    # Using 'images_categorised' for initial training
    base_path = os.path.join(data_dir, 'images_categorised')
    for label in os.listdir(base_path):
        label_path = os.path.join(base_path, label)
        if os.path.isdir(label_path):
            for img_file in os.listdir(label_path):
                img_path = os.path.join(label_path, img_file)
                try:
                    img = Image.open(img_path).convert('L') # Convert to grayscale
                    img = img.resize((64, 64))
                    img_array = np.array(img) / 255.0
                    images.append(img_array)
                    labels.append(int(label))
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
    
    return np.array(images).reshape(-1, 64, 64, 1), np.array(labels)

def build_model(num_classes):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 1)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(num_classes, activation='softmax')
    ])
    
    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

if __name__ == "__main__":
    DATA_DIR = r"c:\Users\Lenovo\OneDrive\Desktop\ancient_tamil"
    X, y = load_data(DATA_DIR)
    
    num_classes = len(np.unique(y))
    model = build_model(num_classes + 1) # Support labels 0-27
    
    print(f"Training on {len(X)} images for {num_classes} classes...")
    model.fit(X, y, epochs=10, batch_size=32, validation_split=0.2)
    
    # Save the model
    model.save('vatteluttu_ocr_model.h5')
    print("Model saved as vatteluttu_ocr_model.h5")
