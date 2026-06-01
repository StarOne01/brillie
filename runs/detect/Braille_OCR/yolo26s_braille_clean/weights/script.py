# Export whatever checkpoint you have
from ultralytics import YOLO
model = YOLO('best.pt')
model.export(format='onnx')
