from ultralytics import YOLO
import cv2
from IPython.display import Image, display
import os

# Load trained weights
model = YOLO("runs/detect/weapon_detect/weights/best.pt")

# Path to uploaded test image
test_img_path = "D:\\hwell\\dataset\\Screenshot 2025-08-24 023104.png" # replace with your uploaded filename

# Run inference
results = model(test_img_path, conf=0.3)   # lowered confidence threshold to 0.3

# Save annotated image
save_path = "detected.jpg"
results[0].save(filename=save_path)

# Check if file exists
if os.path.exists(save_path):
    print("✅ Detection completed. Showing result:")
    display(Image(filename=save_path))
else:
    print("⚠️ No result image saved. Something went wrong.")
