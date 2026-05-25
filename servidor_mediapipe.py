import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
import socket, struct, sys, os

video_path = sys.argv[1] if len(sys.argv) > 1 else 'videos/correto.mp4'
modelo_path = 'pose_landmarker.task'

options = PoseLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=modelo_path),
    running_mode=RunningMode.VIDEO)

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.bind(('localhost', 5000))
server.listen(1)
print("Aguardando conexão do C#...")
conn, _ = server.accept()
print("C# conectado! Processando vídeo...")

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
timestamp_ms = 0

with PoseLandmarker.create_from_options(options) as landmarker:
    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        timestamp_ms += int(1000 / fps)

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
        else:
            coords = [0.0] * 66

        data = struct.pack('66f', *coords)
        try:
            conn.sendall(data)
        except:
            break

cap.release()
conn.close()
server.close()