import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

# ── 1. Load model ────────────────────────────────────────────────────────────
print("Loading MiDaS model...")
model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
model.eval()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print("Model loaded")

# ── 2. Load transform ────────────────────────────────────────────────────────
transform = torch.hub.load("intel-isl/MiDaS", "transforms").small_transform

# ── 3. Load & preprocess image ───────────────────────────────────────────────
img_path = "test.jpg"
img_bgr = cv2.imread(img_path)
if img_bgr is None:
    raise FileNotFoundError(f"Could not read '{img_path}'. Place it in the same folder.")

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
input_tensor = transform(img_rgb).to(device)   # shape: (1, 3, H, W)

# ── 4. Run inference ─────────────────────────────────────────────────────────
print("Running depth inference...")
with torch.inference_mode():
    prediction = model(input_tensor)
    prediction = torch.nn.functional.interpolate(
        prediction.unsqueeze(1),
        size=img_rgb.shape[:2],
        mode="bicubic",
        align_corners=False,
    ).squeeze()

depth_map = prediction.cpu().numpy()
print(f"Depth map generated, shape: {depth_map.shape}")

# ── 5. Normalize to [0, 1] ───────────────────────────────────────────────────
depth_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())

# ── 6. Save & display ────────────────────────────────────────────────────────
output_path = "depth_map.png"
plt.imsave(output_path, depth_norm, cmap="gray")
print(f"Depth map saved to '{output_path}'")

plt.figure(figsize=(8, 6))
plt.imshow(depth_norm, cmap="gray")
plt.title("MiDaS Depth Map")
plt.axis("off")
plt.tight_layout()
plt.show()
