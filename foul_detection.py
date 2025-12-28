# import cv2
# import numpy as np
# import torch
# from ultralytics import YOLO
# import os
# from collections import deque
#
# # Paths
# video_path = r'C:\Users\LAPTOP\Desktop\ddaaatata\1.mp4'
# model_path = 'yolofoul.pt'
# output_folder = 'outputdetection/foul'
# os.makedirs(output_folder, exist_ok=True)
#
# # Load model
# model = YOLO(model_path)
# target_classes = ['Foul', 'Guilty', 'Victim']
#
# # Helper functions
# def preprocess_frame(frame, roi_box=None):
#     if roi_box:
#         x1, y1, x2, y2 = roi_box
#         frame = frame[y1:y2, x1:x2]
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     sharpen = cv2.GaussianBlur(gray, (0, 0), 3)
#     sharpen = cv2.addWeighted(gray, 1.5, sharpen, -0.5, 0)
#     denoised = cv2.fastNlMeansDenoising(sharpen, h=10)
#     return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
#
# def contains_target_classes(results):
#     for r in results:
#         names = r.names
#         for box in r.boxes:
#             cls_name = names[int(box.cls)]
#             if cls_name in target_classes:
#                 return True
#     return False
#
# # Load video
# cap = cv2.VideoCapture(video_path)
# fps = cap.get(cv2.CAP_PROP_FPS)
# frame_buffer = deque(maxlen=5)
# prediction_log = []
#
# frame_idx = 0
# all_frames = []
#
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break
#
#     # Optional ROI (set manually if needed)
#     roi_box = None  # e.g., (x1, y1, x2, y2)
#     processed = preprocess_frame(frame, roi_box)
#     all_frames.append(frame)
#
#     # YOLO prediction
#     results = model(processed)
#     is_target = contains_target_classes(results)
#     prediction_log.append(is_target)
#     frame_buffer.append(is_target)
#     frame_idx += 1
#
# cap.release()
#
# # Find valid segments (5 consecutive target detections)
# i = 0
# clip_count = 0
# while i < len(prediction_log) - 5:
#     if all(prediction_log[i:i+5]):
#         start_idx = max(0, i-5)
#         end_idx = min(len(all_frames), i+10)
#         out_clip_path = os.path.join(output_folder, f'foul_clip_{clip_count}.mp4')
#
#         height, width, _ = all_frames[0].shape
#         writer = cv2.VideoWriter(out_clip_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
#
#         for f in all_frames[start_idx:end_idx]:
#             writer.write(f)
#
#         writer.release()
#         clip_count += 1
#         i = end_idx  # skip ahead
#     else:
#         i += 1
#
# print(f"{clip_count} foul clips saved in '{output_folder}' folder.")
# import cv2
# import numpy as np
# import torch
# from ultralytics import YOLO
# import os
# from collections import deque
#
# # Paths
# video_path = r'D:\dataset\fouls\fouls (40).mp4'
# model_path = 'yolofoul.pt'
# output_folder = 'outputdetection/foul'
# os.makedirs(output_folder, exist_ok=True)
#
# # Load model
# model = YOLO(model_path)
# target_classes = ['Foul', 'Guilty', 'Victim']
#
# # Preprocess function
# def preprocess_frame(frame, roi_box=None):
#     if roi_box:
#         x1, y1, x2, y2 = roi_box
#         frame = frame[y1:y2, x1:x2]
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     sharpen = cv2.GaussianBlur(gray, (0, 0), 3)
#     sharpen = cv2.addWeighted(gray, 1.5, sharpen, -0.5, 0)
#     denoised = cv2.fastNlMeansDenoising(sharpen, h=10)
#     return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
#
# def contains_target_classes(results):
#     for r in results:
#         for box in r.boxes:
#             cls_id = int(box.cls)
#             cls_name = r.names[cls_id]
#             if cls_name in target_classes:
#                 return True
#     return False
#
# # Load video
# cap = cv2.VideoCapture(video_path)
# fps = cap.get(cv2.CAP_PROP_FPS)
# frame_buffer = []
# prediction_log = []
# original_frames = []
#
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break
#
#     processed = preprocess_frame(frame)
#     original_frames.append(frame)
#     results = model(processed, verbose=False)
#     prediction_log.append(contains_target_classes(results))
#
# cap.release()
#
# # Save clips without overlapping
# clip_count = 0
# i = 0
# total_frames = len(prediction_log)
#
# while i < total_frames - 5:
#     if all(prediction_log[i:i+5]):
#         start_idx = max(0, i - 5)
#         end_idx = min(total_frames, i + 10)
#
#         out_clip_path = os.path.join(output_folder, f'foul_clip_{clip_count}.mp4')
#         height, width, _ = original_frames[0].shape
#         writer = cv2.VideoWriter(out_clip_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
#
#         for f in original_frames[start_idx:end_idx]:
#             writer.write(f)
#         writer.release()
#
#         print(f"Saved: {out_clip_path}")
#         clip_count += 1
#         i = end_idx  # Skip to next unseen frame
#     else:
#         i += 1
#
# print(f"\n✅ Total foul clips saved: {clip_count}")
# import cv2
# import numpy as np
# import torch
# from ultralytics import YOLO
# import os
#
# # ==== Configuration ====
# video_path = r'D:\dataset\fouls\fouls (40).mp4'
# model_path = 'yolofoul.pt'
# output_folder = 'outputdetection/foul'
# os.makedirs(output_folder, exist_ok=True)
#
# model = YOLO(model_path)
# target_classes = ['Foul', 'Guilty', 'Victim']
#
# # ==== Preprocessing Function ====
# def preprocess_frame(frame, roi_box=None):
#     if roi_box:
#         x1, y1, x2, y2 = roi_box
#         frame = frame[y1:y2, x1:x2]
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     sharpen = cv2.GaussianBlur(gray, (0, 0), 3)
#     sharpen = cv2.addWeighted(gray, 1.5, sharpen, -0.5, 0)
#     denoised = cv2.fastNlMeansDenoising(sharpen, h=10)
#     return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
#
# # ==== Detection Check ====
# def contains_target(results):
#     for r in results:
#         for box in r.boxes:
#             cls_id = int(box.cls)
#             cls_name = r.names[cls_id]
#             if cls_name in target_classes:
#                 return True
#     return False
#
# # ==== Load Video ====
# cap = cv2.VideoCapture(video_path)
# fps = cap.get(cv2.CAP_PROP_FPS)
# frame_width = int(cap.get(3))
# frame_height = int(cap.get(4))
#
# frame_buffer = []
# original_frames = []
# prediction_log = []
#
# # ==== Read & Show Frames ====
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break
#
#     processed = preprocess_frame(frame)
#     results = model(processed, verbose=False)
#
#     detected = contains_target(results)
#     prediction_log.append(detected)
#     original_frames.append(frame)
#
#     if detected:
#         cv2.putText(frame, "FOUL DETECTED", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
#
#     cv2.imshow("Video - Press ESC to exit", frame)
#     if cv2.waitKey(1) & 0xFF == 27:  # ESC key
#         break
#
# cap.release()
# cv2.destroyAllWindows()
#
# # ==== Save Clips ====
# clip_count = 0
# i = 0
# total_frames = len(prediction_log)
#
# while i < total_frames - 5:
#     if all(prediction_log[i:i+5]):
#         start_idx = max(0, i - 5)
#         end_idx = min(total_frames, i + 10)
#
#         clip_path = os.path.join(output_folder, f'foul_clip_{clip_count}.mp4')
#         out = cv2.VideoWriter(clip_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))
#
#         for j in range(start_idx, end_idx):
#             out.write(original_frames[j])
#         out.release()
#
#         print(f"✅ Saved: {clip_path}")
#         clip_count += 1
#         i = end_idx  # Skip overlapping
#     else:
#         i += 1
#
# print(f"\n🎥 Total foul clips saved: {clip_count}")
####################
# import cv2
# import os
# from ultralytics import YOLO
# import numpy as np
# from collections import deque
#
# # Load the model
# model = YOLO('yolofoul.pt')  # Update with your path if different
#
# # Load the video
# video_path = r'D:\dataset\fouls\fouls (40).mp4'
# cap = cv2.VideoCapture(video_path)
#
# # Get video info
# fps = int(cap.get(cv2.CAP_PROP_FPS))
# width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
# height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
#
# # Make output folder
# output_dir = 'outputdetection/foul'
# os.makedirs(output_dir, exist_ok=True)
#
# # Class names you're interested in
# target_classes = {'Foul', 'Guilty', 'Victim'}
#
# # Detection tracking
# detection_buffer = deque(maxlen=5)
# frame_buffer = deque(maxlen=10)
# skip_frames_until = -1
# frame_idx = 0
# clip_count = 0
#
# # Define ROI (optional - adjust based on your use case)
# def extract_roi(frame):
#     return frame  # You can crop here if needed
#
# def preprocess(frame):
#     roi = extract_roi(frame)
#     gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
#     sharp_kernel = np.array([[0, -1, 0],
#                               [-1, 5,-1],
#                               [0, -1, 0]])
#     sharp = cv2.filter2D(gray, -1, sharp_kernel)
#     denoised = cv2.fastNlMeansDenoising(sharp, h=10)
#     return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)  # Convert back for YOLO
#
# # Read frames
# all_frames = []
# while cap.isOpened():
#     ret, frame = cap.read()
#     if not ret:
#         break
#
#     processed = preprocess(frame)
#     results = model(processed, verbose=False)[0]
#
#     # Draw and show predictions
#     for box in results.boxes:
#         cls_id = int(box.cls)
#         cls_name = model.names[cls_id]
#         conf = float(box.conf)
#         if conf > 0.3:
#             xyxy = box.xyxy[0].cpu().numpy().astype(int)
#             cv2.rectangle(frame, tuple(xyxy[:2]), tuple(xyxy[2:]), (0,255,0), 2)
#             cv2.putText(frame, f'{cls_name} {conf:.2f}', (xyxy[0], xyxy[1]-10),
#                         cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
#
#     # Save last 10 frames for pre-buffer
#     frame_buffer.append(frame)
#     all_frames.append(frame)
#
#     # Detection logic
#     detected_classes = {model.names[int(b.cls)] for b in results.boxes if model.names[int(b.cls)] in target_classes}
#     detection_buffer.append(bool(detected_classes))
#
#     if frame_idx > skip_frames_until and all(detection_buffer):
#         start_idx = max(0, frame_idx - 10)
#         end_idx = min(len(all_frames), frame_idx + 90)
#         clip_frames = all_frames[start_idx:end_idx]
#
#         # Save clip
#         output_path = os.path.join(output_dir, f'foul_clip_{clip_count}.mp4')
#         out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
#         for f in clip_frames:
#             out.write(f)
#         out.release()
#         print(f'[INFO] Saved clip: {output_path}')
#
#         # Avoid overlap
#         skip_frames_until = frame_idx + 90
#         clip_count += 1
#
#     # Show video
#     cv2.imshow('Processed Video', frame)
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         break
#
#     frame_idx += 1
#
# cap.release()
# cv2.destroyAllWindows()
############
# import cv2
# import numpy as np
# import os
# from ultralytics import YOLO
#
# # ==== Configuration ====
# # video_path = r'D:\dataset\goals\goals (39).mp4'
# # # #video_path = r'D:\dataset\fouls\fouls (40).mp4'
# video_path = r'D:\dataset\fouls\fouls (142).mp4'
# model_path = 'yolofoul.pt'
# output_folder = 'outputdetection/foul'
# os.makedirs(output_folder, exist_ok=True)
#
# model = YOLO(model_path)
# target_classes = ['Foul', 'Guilty', 'Victim']
#
# # ==== Preprocessing Function ====
# def preprocess_frame(frame, roi_box=None):
#     if roi_box:
#         x1, y1, x2, y2 = roi_box
#         frame = frame[y1:y2, x1:x2]
#     gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
#     sharpen = cv2.GaussianBlur(gray, (0, 0), 3)
#     sharpen = cv2.addWeighted(gray, 1.5, sharpen, -0.5, 0)
#     denoised = cv2.fastNlMeansDenoising(sharpen, h=10)
#     return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)
#
# # ==== Detection Check ====
# def contains_target(results):
#     for r in results:
#         for box in r.boxes:
#             cls_id = int(box.cls)
#             cls_name = r.names[cls_id]
#             if cls_name in target_classes:
#                 return True
#     return False
#
# # ==== Load Video ====
# cap = cv2.VideoCapture(video_path)
# fps = cap.get(cv2.CAP_PROP_FPS)
# frame_width = int(cap.get(3))
# frame_height = int(cap.get(4))
#
# frame_buffer = []
# original_frames = []
# prediction_log = []
#
# # ==== Read & Show Frames ====
# while True:
#     ret, frame = cap.read()
#     if not ret:
#         break
#
#     processed = preprocess_frame(frame)
#     results = model(processed, verbose=False)
#
#     detected = contains_target(results)
#     prediction_log.append(detected)
#     original_frames.append(frame)
#
#     if detected:
#         cv2.putText(frame, "FOUL DETECTED", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
#
#     cv2.imshow("Video - Press ESC to exit", frame)
#     if cv2.waitKey(1) & 0xFF == 27:  # ESC key
#         break
#
# cap.release()
# cv2.destroyAllWindows()
#
# # ==== Save Clips ====
# clip_count = 0
# i = 0
# total_frames = len(prediction_log)
#
# while i < total_frames - 50:
#     if all(prediction_log[i:i+50]):
#         start_idx = max(0, i - 10)  # 10 previous
#         end_idx = min(total_frames, i + 90)  # 90 after
#         clip_frames = original_frames[start_idx:end_idx]
#
#         clip_path = os.path.join(output_folder, f'foul_clip_{clip_count}.mp4')
#         out = cv2.VideoWriter(clip_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))
#
#         for frame in clip_frames:
#             out.write(frame)
#         out.release()
#
#         print(f"✅ Saved: {clip_path}")
#         clip_count += 1
#         i = end_idx  # Skip ahead to avoid duplicate clip
#     else:
#         i += 1
#
# print(f"\n🎥 Total foul clips saved: {clip_count}")
##########################
import cv2
import numpy as np
import os
from ultralytics import YOLO

# ==== Configuration ====
#video_path = r'D:\dataset\fouls\fouls (142).mp4'
# video_path = r'D:\dataset\goals\goals (1).mp4'
video_path = r'D:\dataset\fouls\fouls (41).mp4'
model_path = 'yolofoul.pt'
output_folder = 'outputdetection/foul'
os.makedirs(output_folder, exist_ok=True)

model = YOLO(model_path)
target_classes = ['Foul', 'Guilty', 'Victim']

# ==== Preprocessing Function ====
def preprocess_frame(frame, roi_box=None):
    if roi_box:
        x1, y1, x2, y2 = roi_box
        frame = frame[y1:y2, x1:x2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharpen = cv2.GaussianBlur(gray, (0, 0), 3)
    sharpen = cv2.addWeighted(gray, 1.5, sharpen, -0.5, 0)
    denoised = cv2.fastNlMeansDenoising(sharpen, h=10)
    return cv2.cvtColor(denoised, cv2.COLOR_GRAY2BGR)

# ==== Detection Check ====
def contains_target(results):
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls)
            cls_name = r.names[cls_id]
            if cls_name in target_classes:
                return True
    return False

# ==== Load Video ====
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

original_frames = []
prediction_log = []

# ==== Read & Show Frames ====
while True:
    ret, frame = cap.read()
    if not ret:
        break

    processed = preprocess_frame(frame)
    results = model(processed, verbose=False)

    detected = contains_target(results)
    prediction_log.append(detected)
    original_frames.append(frame)

    # Check last 50 detections
    if len(prediction_log) >= 60 and all(prediction_log[-60:]):
        cv2.putText(frame, "FOUL DETECTED", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imshow("Video - Press ESC to exit", frame)
    if cv2.waitKey(1) & 0xFF == 27:  # ESC key
        break

cap.release()
cv2.destroyAllWindows()

# ==== Save Clips ====
clip_count = 0
i = 0
total_frames = len(prediction_log)

while i < total_frames - 60:
    if all(prediction_log[i:i+60]):
        start_idx = max(0, i - 30)  # 10 before
        end_idx = min(total_frames, i + 60 + 60)  # 50 after 50 detections
        clip_frames = original_frames[start_idx:end_idx]

        clip_path = os.path.join(output_folder, f'foul_clip_{clip_count}.mp4')
        out = cv2.VideoWriter(clip_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (frame_width, frame_height))

        for frame in clip_frames:
            out.write(frame)
        out.release()

        print(f"✅ Saved: {clip_path}")
        clip_count += 1
        i = end_idx  # Skip to avoid overlap
    else:
        i += 1

print(f"\n🎥 Total foul clips saved: {clip_count}")
