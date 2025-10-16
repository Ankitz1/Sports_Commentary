import cv2
import os

def extract_frames(video_path, output_folder, fps_interval=1):
    os.makedirs(output_folder, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    count, saved = 0, 0
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if count % (fps * fps_interval) == 0:
            filename = os.path.join(output_folder, f"frame_{saved:04d}.jpg")
            cv2.imwrite(filename, frame)
            saved += 1
        count += 1
    cap.release()
    print(f"{saved} frames extracted.")

extract_frames("/kaggle/input/super-over/Bumrah vs Kohli AB Devilliers  Super over  MI Vs RCB.mp4", "frames/", fps_interval=1)
