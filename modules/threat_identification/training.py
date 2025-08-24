from ultralytics import YOLO

# Load YOLOv8 base model (Nano version for speed; use s/m/l/x for better accuracy)
model = YOLO("yolov8n.pt")

# Train on your dataset
model.train(
    data="C:\\Users\\mapav\\Downloads\\weapon detection.v1i.yolov8\\data.yaml",   # path to your dataset.yaml (update if needed)
    epochs=20,             # increase if you have more GPU time
    imgsz=640,             # image size
    batch=16,              # adjust based on GPU memory
    name="weapon_detect"   # experiment name
)
