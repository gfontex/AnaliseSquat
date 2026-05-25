import cv2
import mediapipe as mp
import csv, os

mp_pose = mp.solutions.pose
pose = mp_pose.Pose()

def extrair(video_path, label, output_csv):
    cap = cv2.VideoCapture(video_path)
    with open(output_csv, 'a', newline='') as f:
        writer = csv.writer(f)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resultado = pose.process(img_rgb)
            if resultado.pose_landmarks:
                coords = []
                for lm in resultado.pose_landmarks.landmark:
                    coords += [lm.x, lm.y]
                writer.writerow(coords + [label])
    cap.release()

os.makedirs('dados', exist_ok=True)
extrair('videos/correto.mp4',   0, 'dados/dataset.csv')
extrair('videos/incorreto.mp4', 1, 'dados/dataset.csv')
print("Extração concluída! Arquivo salvo em dados/dataset.csv")
extrair('videos/incorreto2.mp4', 1, 'dados/dataset.csv')