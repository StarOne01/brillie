import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO
import os

# ==========================================
# CONFIGURATION
# ==========================================
IMAGE_PATH = "heell.jpg"  # <-- PUT YOUR TEST IMAGE NAME HERE
YOLO_MODEL_PATH = "best.onnx"
CNN_MODEL_PATH = "braille_cnn.onnx"
OUTPUT_PATH = "result_" + IMAGE_PATH

if not os.path.exists(IMAGE_PATH):
    print(f"Error: Could not find '{IMAGE_PATH}'. Please check the name.")
    exit()

# ==========================================
# LOAD MODELS
# ==========================================
print("Loading YOLO Finder (ONNX)...")
# Ultralytics natively handles its own ONNX outputs perfectly
yolo_model = YOLO(YOLO_MODEL_PATH, task='detect')

print("Loading CNN Reader (ONNX Runtime)...")
# This is exactly how your C++ mobile app will load the model
cnn_session = ort.InferenceSession(CNN_MODEL_PATH, providers=['CPUExecutionProvider'])
cnn_input_name = cnn_session.get_inputs()[0].name

# ==========================================
# EXECUTE PIPELINE
# ==========================================
print(f"Processing '{IMAGE_PATH}'...")
img = cv2.imread(IMAGE_PATH)
img_h, img_w = img.shape[:2]

# --- 1. STAGE ONE: YOLO FINDER ---
# Detect the Braille cells. conf=0.25 filters out weak background noise.
results = yolo_model.predict(img, conf=0.01, verbose=False)
boxes = results[0].boxes.xyxy.cpu().numpy()  # Extract coordinates: [x1, y1, x2, y2]

print(f"Detected {len(boxes)} Braille cells. Running CNN translation...")

# --- 2. STAGE TWO: CNN READER ---
for box in boxes:
    x1, y1, x2, y2 = map(int, box)
    
    # Ensure crops don't go outside image boundaries
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(img_w, x2), min(img_h, y2)
    
    crop = img[y1:y2, x1:x2]
    if crop.size == 0:
        continue
        
    # Standardize image for the CNN (Mimicking PyTorch's transforms)
    crop_gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    crop_resized = cv2.resize(crop_gray, (32, 32))
    
    # Convert to Float32 and apply PyTorch Normalization (0.5, 0.5)
    img_array = crop_resized.astype(np.float32) / 255.0
    img_array = (img_array - 0.5) / 0.5
    
    # Add Batch and Channel dimensions -> Shape: [1, 1, 32, 32]
    tensor = np.expand_dims(img_array, axis=(0, 1))
    
    # Run ONNX Inference
    outputs = cnn_session.run(None, {cnn_input_name: tensor})
    
    # The output is an array of 63 probabilities. Get the highest one.
    predicted_idx = np.argmax(outputs[0])
    predicted_class = predicted_idx + 1  # Add 1 because we 0-indexed during training
    
    # --- 3. VISUALIZE ---
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img, f"{predicted_class}", (x1, y1 - 5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

# Save the final image to your drive
cv2.imwrite(OUTPUT_PATH, img)
print(f"✅ Success! Open '{OUTPUT_PATH}' to see the results.")
