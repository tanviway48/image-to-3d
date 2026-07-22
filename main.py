"""
2D Image → 3D Mesh Pipeline
============================
This script runs a fully local, two-stage computer vision pipeline that converts
a single 2D photograph into a colored, triangulated 3D mesh.

Stage 1 — Depth Estimation (MiDaS CNN):
    The input RGB image is fed through Intel's MiDaS_small model, loaded locally via
    torch.hub. The model produces a relative depth map — a 2D array where each value
    represents the estimated distance of that pixel from the camera. The raw output is
    upsampled back to the original image resolution via bicubic interpolation and
    normalized to the [0, 1] range.

Stage 2 — Direct Grid Mesh (Pinhole Back-Projection + Quad Triangulation):
    Each pixel (u, v) with depth d is back-projected into 3D space using the standard
    pinhole camera equations: x = (u - cx) * d * scale / fx, y = -(v - cy) * d * scale / fy,
    z = d * scale, where focal length fx = fy ≈ image width and the principal point
    (cx, cy) is at the image center. Y is negated to convert from image coordinates
    (Y-down) to 3D world coordinates (Y-up). Adjacent pixels are connected into quads
    and split into two triangles each. Any triangle whose vertices span a depth
    discontinuity larger than (edge_threshold × depth_range) is discarded — this
    prevents the mesh from stretching a "skin" across object silhouettes and background
    boundaries, which was the root cause of hallucinated geometry with Poisson
    reconstruction. Vertex colors are assigned directly from the corresponding RGB pixel
    (1-to-1 grid mapping, no KD-tree). Two iterations of Laplacian smoothing soften
    depth-quantization staircase artifacts without blurring real surface detail.
"""

import argparse
import os
import sys
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import torch

from grid_mesh import run_grid_mesh
from preprocess import remove_background


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def log(stage: str, msg: str) -> None:
    """Print a labeled, timestamped progress line."""
    print(f"[{stage}] {msg}", flush=True)


def stage_timer(label: str):
    """Context manager that prints elapsed time for a named stage."""
    class _Timer:
        def __enter__(self):
            self.t0 = time.time()
            return self
        def __exit__(self, *_):
            print(f"  └─ {label} done in {time.time() - self.t0:.1f}s")
    return _Timer()


# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Depth Estimation
# ─────────────────────────────────────────────────────────────────────────────

def run_depth_estimation(img_path: str) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        img_rgb   — (H, W, 3) uint8 RGB image
        depth_norm — (H, W) float32 depth map normalized to [0, 1]
    """
    log("STAGE 1", "Loading MiDaS model...")
    try:
        model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", verbose=False)
        transform = torch.hub.load("intel-isl/MiDaS", "transforms", verbose=False).small_transform
    except Exception as e:
        raise RuntimeError(f"Failed to load MiDaS model: {e}") from e

    model.eval()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    log("STAGE 1", f"Model loaded  (device: {device})")

    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: '{img_path}'")
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    log("STAGE 1", "Running depth inference...")
    input_tensor = transform(img_rgb).to(device)
    try:
        with torch.inference_mode():
            prediction = model(input_tensor)
            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=img_rgb.shape[:2],
                mode="bicubic",
                align_corners=False,
            ).squeeze()
    except Exception as e:
        raise RuntimeError(f"Depth inference failed: {e}") from e

    depth_map = prediction.cpu().numpy()
    depth_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())
    log("STAGE 1", f"Depth map generated, shape: {depth_norm.shape}")
    return img_rgb, depth_norm


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert a single 2D image into a colored 3D mesh (fully local)."
    )
    parser.add_argument("image", help="Path to the input image (e.g. test.jpg)")
    parser.add_argument(
        "--depth-scale", type=float, default=50.0,
        help="Z-axis exaggeration multiplier (default: 50). "
             "Increase for more dramatic relief, decrease to flatten.",
    )
    parser.add_argument(
        "--edge-threshold", type=float, default=0.03,
        help="Depth-discontinuity cutoff as a fraction of the depth range (default: 0.03). "
             "Lower removes more edge triangles; higher keeps more.",
    )
    parser.add_argument(
        "--skip-bg-removal",
        action="store_true",
        help="Skip background removal (Stage 0). Use when the image already has a "
             "clean background or rembg is not installed.",
    )
    parser.add_argument(
        "--save-intermediate",
        action="store_true",
        help="Save bg-removed image and depth_map.png alongside the final mesh.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Skip the Open3D viewer at the end (useful for headless runs).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline_start = time.time()

    # ── Validate input ────────────────────────────────────────────────────────
    if not os.path.isfile(args.image):
        print(f"[ERROR] Image not found: '{args.image}'", file=sys.stderr)
        sys.exit(1)

    stem = os.path.splitext(os.path.basename(args.image))[0]
    output_dir = os.path.join(os.path.dirname(args.image) or ".", "output")
    os.makedirs(output_dir, exist_ok=True)
    final_obj = os.path.join(output_dir, f"{stem}_3d.obj")
    final_ply = os.path.join(output_dir, f"{stem}_3d.ply")

    print("=" * 60)
    print(f"  2D → 3D Pipeline")
    print(f"  Input            : {args.image}")
    print(f"  Output           : {final_obj}")
    print(f"  --depth-scale    : {args.depth_scale}")
    print(f"  --edge-threshold : {args.edge_threshold}")
    print(f"  --skip-bg-removal: {args.skip_bg_removal}")
    print("=" * 60)

    # ── Stage 0 — Background Removal ─────────────────────────────────────────────
    depth_input_path = args.image   # default: use original image
    if not args.skip_bg_removal:
        bg_removed_path = os.path.join(output_dir, f"{stem}_nobg.png")
        try:
            with stage_timer("Background removal"):
                depth_input_path = remove_background(args.image, bg_removed_path)
        except Exception as e:
            print(f"\n[ERROR] Stage 0 failed: {e}", file=sys.stderr)
            sys.exit(1)
    else:
        log("STAGE 0", "Skipped (--skip-bg-removal set)")

    # ── Stage 1 ───────────────────────────────────────────────────────────────
    try:
        with stage_timer("Depth estimation"):
            img_rgb, depth_norm = run_depth_estimation(depth_input_path)
    except (RuntimeError, FileNotFoundError) as e:
        print(f"\n[ERROR] Stage 1 failed: {e}", file=sys.stderr)
        sys.exit(1)

    if args.save_intermediate:
        depth_path = os.path.join(output_dir, f"{stem}_depth.png")
        plt.imsave(depth_path, depth_norm, cmap="gray")
        log("STAGE 1", f"Intermediate depth map saved → {depth_path}")

    # ── Stage 2 — Grid Mesh ───────────────────────────────────────────────────
    try:
        with stage_timer("Grid mesh"):
            mesh = run_grid_mesh(
                img_rgb, depth_norm,
                depth_scale=args.depth_scale,
                edge_threshold=args.edge_threshold,
            )
    except RuntimeError as e:
        print(f"\n[ERROR] Stage 2 failed: {e}", file=sys.stderr)
        sys.exit(1)

    # ── Save final outputs ────────────────────────────────────────────────────
    o3d.io.write_triangle_mesh(final_obj, mesh, write_ascii=True)
    o3d.io.write_triangle_mesh(final_ply, mesh, write_ascii=False)

    total = time.time() - pipeline_start
    print("=" * 60)
    print(f"  Pipeline complete in {total:.1f}s")
    print(f"  Vertices : {len(mesh.vertices):,}")
    print(f"  Triangles: {len(mesh.triangles):,}")
    print(f"  Saved    : {final_obj}")
    print(f"  Saved    : {final_ply}")
    print("=" * 60)

    # ── Visualize ─────────────────────────────────────────────────────────────
    if not args.no_preview:
        log("VIEWER", "Launching Open3D viewer (close the window to exit)...")
        o3d.visualization.draw_geometries(
            [mesh],
            window_name=f"3D Mesh — {stem}",
            width=1024,
            height=768,
            mesh_show_back_face=True,
        )


if __name__ == "__main__":
    main()
