import cv2
import numpy as np
import open3d as o3d

# ── 1. Load inputs ────────────────────────────────────────────────────────────
print("Loading RGB image and depth map...")
img_bgr = cv2.imread("test.jpg")
if img_bgr is None:
    raise FileNotFoundError("Could not read 'test.jpg'. Place it in the same folder.")

depth_gray = cv2.imread("depth_map.png", cv2.IMREAD_GRAYSCALE)
if depth_gray is None:
    raise FileNotFoundError("Could not read 'depth_map.png'. Run depth_estimation.py first.")

# Resize depth to match RGB if they differ (shouldn't, but safety net)
h, w = img_bgr.shape[:2]
if depth_gray.shape != (h, w):
    depth_gray = cv2.resize(depth_gray, (w, h), interpolation=cv2.INTER_LINEAR)

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
depth = depth_gray.astype(np.float32) / 255.0   # back to [0, 1]
print(f"Image shape: {img_rgb.shape}, Depth shape: {depth.shape}")

# ── 2. Camera intrinsics (estimated) ─────────────────────────────────────────
print("Setting up estimated camera intrinsics...")
fx = fy = float(w)          # focal length ≈ image width (common heuristic)
cx, cy = w / 2.0, h / 2.0  # principal point at image center

# ── 3. Back-project pixels → 3D points ───────────────────────────────────────
print("Back-projecting pixels into 3D space...")
u = np.arange(w, dtype=np.float32)
v = np.arange(h, dtype=np.float32)
uu, vv = np.meshgrid(u, v)          # both shape (H, W)

x = (uu - cx) * depth / fx
y = -((vv - cy) * depth / fy)   # negate Y: image Y points down, 3D Y points up
z = depth

# Flatten to (N, 3)
points = np.stack([x, y, z], axis=-1).reshape(-1, 3)
colors = img_rgb.reshape(-1, 3).astype(np.float32) / 255.0

# ── 4. Filter out zero-depth points (background / invalid) ───────────────────
mask = depth.reshape(-1) > 0.01
points = points[mask]
colors = colors[mask]
print(f"Points after zero-depth filter: {len(points):,}")

# ── 5. Build Open3D point cloud ───────────────────────────────────────────────
print("Building Open3D point cloud...")
pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(points)
pcd.colors = o3d.utility.Vector3dVector(colors)

# ── 6. Statistical outlier removal ───────────────────────────────────────────
print("Removing statistical outliers...")
pcd_clean, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
print(f"Points before cleaning: {len(pcd.points):,}  →  after: {len(pcd_clean.points):,}")

# ── 7. Save & visualize ───────────────────────────────────────────────────────
output_path = "output_pointcloud.ply"
o3d.io.write_point_cloud(output_path, pcd_clean)
print(f"Point cloud saved to '{output_path}'")

print("Launching Open3D viewer (close the window to exit)...")
o3d.visualization.draw_geometries(
    [pcd_clean],
    window_name="3D Point Cloud",
    width=1024,
    height=768,
    point_show_normal=False,
)
