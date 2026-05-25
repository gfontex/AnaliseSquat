import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import os

os.environ['TF_USE_LEGACY_KERAS'] = '1'
import tensorflow as tf
from tensorflow import keras
import tf2onnx

SEQ_LEN = 30

df = pd.read_csv('dados/dataset.csv', header=None)
X_raw = df.iloc[:, :-1].values.astype(np.float32)
y_raw = df.iloc[:, -1].values.astype(np.float32)

def criar_sequencias(X, y, seq_len):
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i+seq_len])
        ys.append(y[i+seq_len])
    return np.array(Xs), np.array(ys)

X, y = criar_sequencias(X_raw, y_raw, SEQ_LEN)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2)

n_features = X.shape[2]

entrada = keras.Input(shape=(SEQ_LEN, n_features), name='lstm_input')
x = keras.layers.LSTM(64)(entrada)
x = keras.layers.Dense(32, activation='relu')(x)
saida = keras.layers.Dense(1, activation='sigmoid', name='output')(x)

modelo = keras.Model(inputs=entrada, outputs=saida)
modelo.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
modelo.fit(X_train, y_train, epochs=20, validation_data=(X_val, y_val))

os.makedirs('modelo', exist_ok=True)
modelo.save('modelo/lstm_squat.keras')
print(f"Acurácia de validação final: {modelo.history.history['val_accuracy'][-1]:.2%}")

modelo_tf = tf.function(lambda x: modelo(x))
concrete = modelo_tf.get_concrete_function(
    tf.TensorSpec([None, SEQ_LEN, n_features], tf.float32))

tf2onnx.convert.from_keras(
    modelo,
    opset=13,
    output_path='modelo/lstm_squat.onnx')

print("Modelo salvo em modelo/lstm_squat.onnx")