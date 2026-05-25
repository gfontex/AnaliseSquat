# Análise Biomecânica de Exercícios Resistidos com LSTM e Visão Computacional

Projeto desenvolvido para a disciplina de Inteligência Artificial II — Engenharia de Computação.

## Descrição

Sistema de visão computacional para análise biomecânica do agachamento (squat) em tempo real.
Utiliza MediaPipe para extração de landmarks corporais e uma rede LSTM para classificar
se a execução está correta ou incorreta.

## Tecnologias utilizadas

- Python 3.11 + MediaPipe + TensorFlow/Keras
- C# .NET 8.0 + ONNX Runtime + OpenCvSharp
- Comunicação Python ↔ C# via socket TCP

## Resultados

- Acurácia de validação: **98,79%**
- Vídeo com forma correta: scores entre 0% e 32%
- Vídeo com forma incorreta: scores entre 99% e 100%

## Como rodar

### 1. Instalar dependências Python
py -3.11 -m pip install tensorflow pandas scikit-learn tf2onnx tf_keras

### 2. Criar ambiente virtual para MediaPipe
py -3.11 -m venv venv_mediapipe
venv_mediapipe\Scripts\python.exe -m pip install mediapipe==0.10.33 opencv-python

### 3. Extrair dados e treinar o modelo
venv_mediapipe\Scripts\python.exe extrair_dados2.py
py -3.11 treinar_lstm.py

### 4. Rodar o servidor MediaPipe
venv_mediapipe\Scripts\python.exe servidor_mediapipe.py videos/correto.mp4

### 5. Rodar a aplicação C# no Visual Studio 2022
Abra o projeto em `AnaliseSquat/` e clique em Iniciar.

## Estrutura do projeto
AnaliseSquat/
├── videos/              # Vídeos de treinamento
├── dados/               # Dataset extraído (CSV)
├── modelo/              # Modelo treinado (ONNX)
├── extrair_dados2.py    # Extração de landmarks
├── treinar_lstm.py      # Treinamento da LSTM
├── servidor_mediapipe.py # Servidor de landmarks
└── AnaliseSquat/        # Projeto C# (.NET 8.0)

## Autor

Gabriel Fontes — RA: 112958