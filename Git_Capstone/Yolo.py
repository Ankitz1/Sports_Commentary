# pip install ultralytics
from ultralytics import YOLO

model = YOLO("yolov8m.pt")  # Use a custom-trained cricket model if available

results = model("frames/frame_0005.jpg")
results[0].show()
