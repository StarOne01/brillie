import glob
import os
import cv2
import pandas as pd
import shutil
import yaml
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
from ultralytics import YOLO
from PIL import Image

# ==========================================
# CONFIGURATION
# ==========================================
# Update this to the folder containing 'books', 'handwritten', etc.
DATASET_ROOT = "./AngelinaDataset" 
OUTPUT_YOLO_DIR = "./yolo_dataset"
OUTPUT_CNN_DIR = "./cnn_dataset"
cv2.setNumThreads(0)

# RTX 5060 Settings
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
YOLO_BATCH_SIZE = 32
CNN_BATCH_SIZE = 128

# ==========================================
# PHASE 1: PREPROCESSING & DATA SPLITTING
# ==========================================
def preprocess_dataset():
    print("--- Starting Phase 1: Preprocessing ---")
    
    # Create output directories
    for split in ['train', 'val']:
        os.makedirs(os.path.join(OUTPUT_YOLO_DIR, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_YOLO_DIR, 'labels', split), exist_ok=True)
        for class_id in range(1, 64): # Classes 1 to 63
            os.makedirs(os.path.join(OUTPUT_CNN_DIR, split, str(class_id)), exist_ok=True)

    subfolders = ['books', 'handwritten', 'not_braille'] 
    crop_counter = 0

    for folder in subfolders:
        folder_path = os.path.join(DATASET_ROOT, folder)
        if not os.path.exists(folder_path):
            continue
            
        for split_file, split_name in [('train.txt', 'train'), ('val.txt', 'val')]:
            split_path = os.path.join(folder_path, split_file)
            if not os.path.exists(split_path):
                continue
                
            with open(split_path, 'r') as f:
                image_paths = f.readlines() # Read lines, keeping newlines for processing
                
            for line in image_paths:
                # THE FIX: Strip invisible Windows characters and flip backslashes for Linux
                img_rel_path = line.strip().replace('\\', '/')
                
                img_path = os.path.join(folder_path, img_rel_path)
                csv_path = img_path.replace('.jpg', '.csv')
                
                # Check if file exists, warn if it fails
                if not os.path.exists(img_path):
                    print(f"⚠️ SKIPPED (Image Not Found): {img_path}")
                    continue
                    
                img = cv2.imread(img_path)
                if img is None:
                    print(f"⚠️ SKIPPED (Corrupt Image): {img_path}")
                    continue
                
                img_h, img_w = img.shape[:2]

                # 1. Copy image to YOLO directory
                yolo_img_dest = os.path.join(OUTPUT_YOLO_DIR, 'images', split_name, os.path.basename(img_path))
                shutil.copy(img_path, yolo_img_dest)
                
                # 2. YOLO Label formatting
                yolo_label_dest = os.path.join(OUTPUT_YOLO_DIR, 'labels', split_name, os.path.basename(img_path).replace('.jpg', '.txt'))
                
                if folder == 'not_braille' or not os.path.exists(csv_path):
                    open(yolo_label_dest, 'w').close()
                    continue

                try:
                    df = pd.read_csv(csv_path, sep=';', header=None, names=['left', 'top', 'right', 'bottom', 'label'])
                except Exception:
                    open(yolo_label_dest, 'w').close()
                    continue

                yolo_labels = []
                
                for _, row in df.iterrows():
                    left, top, right, bottom, label = row['left'], row['top'], row['right'], row['bottom'], row['label']
                    
                    if not (1 <= label <= 63):
                        continue

                    # YOLO FORMATTING
                    w = right - left
                    h = bottom - top
                    x_center = left + (w / 2)
                    y_center = top + (h / 2)
                    yolo_labels.append(f"0 {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
                    
                    # CNN FORMATTING
                    abs_left, abs_right = int(left * img_w), int(right * img_w)
                    abs_top, abs_bottom = int(top * img_h), int(bottom * img_h)
                    
                    abs_left, abs_top = max(0, abs_left), max(0, abs_top)
                    abs_right, abs_bottom = min(img_w, abs_right), min(img_h, abs_bottom)
                    
                    crop = img[abs_top:abs_bottom, abs_left:abs_right]
                    if crop.size > 0:
                        crop_resized = cv2.resize(crop, (32, 32))
                        crop_filename = f"crop_{crop_counter}.jpg"
                        crop_dest = os.path.join(OUTPUT_CNN_DIR, split_name, str(label), crop_filename)
                        cv2.imwrite(crop_dest, crop_resized)
                        crop_counter += 1

                with open(yolo_label_dest, 'w') as f:
                    f.write('\n'.join(yolo_labels))

    print(f"Preprocessing complete. Extracted {crop_counter} character crops.")

    yaml_content = {
        'path': os.path.abspath(OUTPUT_YOLO_DIR),
        'train': 'images/train',
        'val': 'images/val',
        'nc': 1,
        'names': ['braille_cell']
    }
    with open('braille_yolo.yaml', 'w') as f:
        yaml.dump(yaml_content, f)


def train_yolo():
    print("\n--- Resuming Phase 2: YOLOv8 Training ---")
    
    # Dynamically find the latest checkpoint across yolo_finder, yolo_finder2, etc.
    checkpoints = glob.glob('./Braille_OCR/*/weights/last.pt')
    
    if not checkpoints:
        print("Error: No YOLO checkpoints found. Starting fresh...")
        model = YOLO('yolov8n.pt')
        model.train(data='braille_yolo.yaml', epochs=50, imgsz=640, batch=4, workers=0, device=DEVICE, project='Braille_OCR', name='yolo_finder', plots=False)
    else:
        # Get the most recently modified checkpoint
        latest_checkpoint = max(checkpoints, key=os.path.getmtime)
        print(f"Resuming from: {latest_checkpoint}")
        
        model = YOLO(latest_checkpoint) 
        model.train(resume=True, plots=False)
    
    # Evaluate and Export
    metrics = model.val()
    print(f"YOLO mAP50-95: {metrics.box.map}")
    print("Exporting YOLO to ONNX...")
    model.export(format='onnx', imgsz=640, dynamic=True)


# ==========================================
# PHASE 3: TRAIN & EXPORT CNN (The Reader)
# ==========================================
class BrailleCNN(nn.Module):
    def __init__(self):
        super(BrailleCNN, self).__init__()
        # Input is 32x32 Grayscale
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Output: 16x16
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # Output: 8x8
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # Output: 4x4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 63) # 63 possible Braille characters
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# ==========================================
# 1. EXTRACT 32x32 CROPS
# ==========================================
def generate_cnn_crops():
    print("--- Phase 1: Generating 32x32 CNN Crops ---")
    crop_counter = 0
    
    # Create integer-based class folders
    for split in ['train', 'val']:
        for class_id in range(1, 64):
            os.makedirs(os.path.join(OUTPUT_CNN_DIR, split, str(class_id)), exist_ok=True)
            
    for folder in ['books', 'handwritten', 'not_braille']:
        folder_path = os.path.join(DATASET_ROOT, folder)
        if not os.path.exists(folder_path): continue
            
        for split_file, split_name in [('train.txt', 'train'), ('val.txt', 'val')]:
            split_path = os.path.join(folder_path, split_file)
            if not os.path.exists(split_path): continue
                
            with open(split_path, 'r') as f:
                lines = f.readlines()
                
            for line in lines:
                img_rel_path = line.strip().replace('\\', '/')
                img_path = os.path.join(folder_path, img_rel_path)
                csv_path = img_path.replace('.jpg', '.csv')
                
                if not os.path.exists(img_path) or not os.path.exists(csv_path):
                    continue
                    
                img = cv2.imread(img_path)
                if img is None: continue
                img_h, img_w = img.shape[:2]
                
                try:
                    df = pd.read_csv(csv_path, sep=';', header=None, names=['left', 'top', 'right', 'bottom', 'label'])
                except Exception:
                    continue
                    
                for _, row in df.iterrows():
                    try:
                        # THE FIX: Safely cast to float then to int to prevent folder routing errors
                        label = int(float(row['label'])) 
                    except Exception:
                        continue
                        
                    if not (1 <= label <= 63): continue
                    
                    left, top = row['left'], row['top']
                    right, bottom = row['right'], row['bottom']
                    
                    abs_left, abs_right = int(left * img_w), int(right * img_w)
                    abs_top, abs_bottom = int(top * img_h), int(bottom * img_h)
                    
                    abs_left, abs_top = max(0, abs_left), max(0, abs_top)
                    abs_right, abs_bottom = min(img_w, abs_right), min(img_h, abs_bottom)
                    
                    crop = img[abs_top:abs_bottom, abs_left:abs_right]
                    if crop.size > 0:
                        crop_resized = cv2.resize(crop, (32, 32))
                        crop_filename = f"crop_{crop_counter}.jpg"
                        crop_dest = os.path.join(OUTPUT_CNN_DIR, split_name, str(label), crop_filename)
                        cv2.imwrite(crop_dest, crop_resized)
                        crop_counter += 1

    print(f"✅ Extracted {crop_counter} character crops.")
    return crop_counter

class BrailleCNN(nn.Module):
    def __init__(self):
        super(BrailleCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 63) # 63 possible Braille characters
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

# THE FIX: Custom Dataset guarantees numerical mapping and ignores empty folders
class CustomBrailleDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.image_paths = []
        self.labels = []
        self.transform = transform
        
        # Force exact mapping: folder 'X' maps to class integer X
        for class_id in range(1, 64):
            folder_path = os.path.join(root_dir, str(class_id))
            if not os.path.exists(folder_path):
                continue
                
            for img_name in os.listdir(folder_path):
                if img_name.endswith(('.jpg', '.png')):
                    self.image_paths.append(os.path.join(folder_path, img_name))
                    # PyTorch CrossEntropy requires 0-indexed classes (so 1-63 becomes 0-62)
                    self.labels.append(class_id - 1) 

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('L') # Convert to Grayscale
        if self.transform:
            image = self.transform(image)
        return image, self.labels[idx]

def train_cnn():
    print("\n--- Phase 2: CNN Training ---")
    
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    
    # Using our bug-free custom dataset
    train_data = CustomBrailleDataset(root_dir=os.path.join(OUTPUT_CNN_DIR, 'train'), transform=transform)
    val_data = CustomBrailleDataset(root_dir=os.path.join(OUTPUT_CNN_DIR, 'val'), transform=transform)
    
    train_loader = DataLoader(train_data, batch_size=CNN_BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=CNN_BATCH_SIZE, shuffle=False, num_workers=0)
    
    model = BrailleCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    best_acc = 0.0
    
    for epoch in range(15): 
        model.train()
        running_loss = 0.0
        
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(DEVICE), labels.to(DEVICE)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
        # Prevent zero-division if validation set is empty for some reason
        val_acc = 100 * correct / total if total > 0 else 0
        print(f"Epoch {epoch+1:02d}/15 | Loss: {running_loss/len(train_loader):.4f} | Validation Accuracy: {val_acc:.2f}%")
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), 'best_braille_cnn.pth')
            
    print(f"\n✅ Best CNN Validation Accuracy: {best_acc:.2f}%")
    
    print("Exporting CNN to ONNX...")
    model.load_state_dict(torch.load('best_braille_cnn.pth'))
    model.eval()
    dummy_input = torch.randn(1, 1, 32, 32).to(DEVICE)
    torch.onnx.export(
        model, 
        dummy_input, 
        "braille_cnn.onnx",
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )
    print("🚀 Pipeline complete! Both models are ready.")


# ==========================================
# EXECUTE PIPELINE
# ==========================================
if __name__ == "__main__":
    #train_yolo()
    train_cnn()
    print("\n✅ Pipeline Finished! Your .onnx models are ready for mobile deployment.")