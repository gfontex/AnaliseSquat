import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
import csv, os

modelo_path = 'pose_landmarker.task'

options = PoseLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=modelo_path),
    running_mode=RunningMode.VIDEO)

def extrair(video_path, label, output_csv):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_idx = 0
    with open(output_csv, 'a', newline='') as f:
        writer = csv.writer(f)
        with PoseLandmarker.create_from_options(options) as landmarker:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                timestamp_ms = int(frame_idx * (1000 / fps))
                frame_idx += 1
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
                resultado = landmarker.detect_for_video(mp_image, timestamp_ms)
                if resultado.pose_landmarks:
                    coords = []
                    for lm in resultado.pose_landmarks[0]:
                        coords += [lm.x, lm.y]
                    coords = coords[:66]
                    if len(coords) < 66:
                        coords += [0.0] * (66 - len(coords))
                    writer.writerow(coords + [label])
    cap.release()
    print(f"Extraído: {video_path}")

os.makedirs('dados', exist_ok=True)
# Apaga dataset antigo e recria do zero com todos os vídeos
open('dados/dataset.csv', 'w').close()
extrair('videos/correto.mp4',    0, 'dados/dataset.csv')
extrair('videos/incorreto.mp4',  1, 'dados/dataset.csv')
extrair('videos/incorreto2.mp4', 1, 'dados/dataset.csv')
print("Extração concluída!")