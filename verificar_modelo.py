import onnxruntime as rt
import sys

sess = rt.InferenceSession('modelo/lstm_squat.onnx')
print("Inputs do modelo:")
for inp in sess.get_inputs():
    print(f"  Nome: {inp.name} | Shape: {inp.shape}")