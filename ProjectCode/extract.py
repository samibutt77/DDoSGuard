import joblib
import numpy as np

# Load models
mlp = joblib.load("nn_model.pkl")
scaler = joblib.load("scaler.pkl")
label_encoder = joblib.load("label_encoder.pkl")

# ===== Export NN Weights =====
for i, w in enumerate(mlp.coefs_):
    np.savetxt(f"layer_{i}_weights.txt", w)

for i, b in enumerate(mlp.intercepts_):
    np.savetxt(f"layer_{i}_biases.txt", b)

# ===== Export Scaler =====
np.savetxt("scaler_mean.txt", scaler.mean_)
np.savetxt("scaler_scale.txt", scaler.scale_)

# ===== Export LabelEncoder classes =====
with open("labels.txt", "w") as f:
    for cls in label_encoder.classes_:
        f.write(cls + "\n")

print("Export complete. Files ready for C.")
