"""
depth_to_mesh.py — Direct Grid Mesh from Depth Map
====================================================
Converts a MiDaS depth map + RGB image directly into a colored triangulated 3D mesh
by treating the pixel grid as a regular mesh lattice. Each 2×2 block of neighboring
pixels forms two triangles (a quad split along its diagonal). Triangles that span a
sharp depth discontinuity (object edges / foreground-background boundaries) are
discarded to prevent stretched "skin" artifacts. No Poisson reconstruction or point
cloud intermediate step is needed — vertices map 1-to-1 with pixels, so colors are
assigned trivially and the whole build is fully vectorized with NumPy.

Pinhole camera model used for back-projection:
    x =  (u - cx) * depth * scale / fx
    y = -(v - cy) * depth * scale / fy   ← negated: image Y-down → 3D Y-up
    z =   depth * scale
where fx = fy = image_width, (cx, cy) = image center, scale = depth exaggeration.
"""

import argparse
import sys
import time

import cv2
import numpy as np
import open3d as o3d


# ─────────────────────────────────────────────────────────────────────────────
# Core builder
# ─────────────────────────────────────────────────────────────────────────────

def depth_map_to_mesh(
    img_rgb: np.ndarray,
    depth: np.ndarray,
    scale: float = 50.0,
    edge_threshold: float = 0.05,
) -> o3d.geometry.TriangleMesh:
    """
    Parameters
    ----------
    img_rgb        : (H, W, 3) uint8 RGB image
    depth          : (H, W) float32 depth map, values in [0, 1]
    scale          : depth exaggeration multiplier (larger = more pronounced relief)
    edge_threshold : max allowed depth difference between quad corners before the
                     triangle is discarded as a depth-discontinuity artifact

    Returns
    -------
    o3d.geometry.TriangleMesh with vertices, triangles, vertex_colors, vertex_normals
    """
    h, w = depth.shape
    print(f"[MESH] Grid size: {w}×{h}  →  {w * h:,} vertices (before filtering)")

    # ── 1. Back-project every pixel to a 3D vertex ───────────────────────────
    print("[MESH] Back-projecting pixel grid into 3D vertices...")
    fx = fy = float(w)
    cx, cy = w / 2.0, h / 2.0

    u = np.arange(w, dtype=np.float32)
    v = np.arange(h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)                      # (H, W) each

    d = depth.astype(np.float32) * scale
    x =  (uu - cx) * d / fx
    y = -((vv - cy) * d / fy)                       # Y-flip: image → 3D
    z =  d

    # Flatten to (N, 3) — vertex index = row * w + col
    vertices = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    colors   = img_rgb.reshape(-1, 3).astype(np.float64) / 255.0

    # ── 2. Build quad indices for every 2×2 block ────────────────────────────
    # For the block at (row, col), the four corner pixel indices are:
    #   tl = row*w + col        tr = row*w + (col+1)
    #   bl = (row+1)*w + col    br = (row+1)*w + (col+1)
    print("[MESH] Building triangle index grid...")
    rows = np.arange(h - 1, dtype=np.int32)
    cols = np.arange(w - 1, dtype=np.int32)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")  # (H-1, W-1) each

    tl = (rr     * w + cc    ).ravel()
    tr = (rr     * w + cc + 1).ravel()
    bl = ((rr+1) * w + cc    ).ravel()
    br = ((rr+1) * w + cc + 1).ravel()

    # Two triangles per quad (consistent CCW winding when viewed from front):
    #   tri0: tl → tr → bl
    #   tri1: tr → br → bl
    tri0 = np.stack([tl, tr, bl], axis=1)            # (N_quads, 3)
    tri1 = np.stack([tr, br, bl], axis=1)

    # ── 3. Discard triangles at depth discontinuities ────────────────────────
    print(f"[MESH] Filtering edge triangles (threshold={edge_threshold})...")
    d_flat = depth.ravel()                           # use raw [0,1] depth for threshold

    # For each quad, the max depth spread across all 4 corners
    d_tl = d_flat[tl]
    d_tr = d_flat[tr]
    d_bl = d_flat[bl]
    d_br = d_flat[br]

    max_diff = np.maximum.reduce([
        np.abs(d_tl - d_tr),
        np.abs(d_tl - d_bl),
        np.abs(d_tl - d_br),
        np.abs(d_tr - d_bl),
        np.abs(d_tr - d_br),
        np.abs(d_bl - d_br),
    ])                                               # (N_quads,)

    keep = max_diff < edge_threshold
    tri0 = tri0[keep]
    tri1 = tri1[keep]
    triangles = np.vstack([tri0, tri1])

    n_discarded = int((~keep).sum()) * 2
    print(f"[MESH] Triangles kept: {len(triangles):,}  discarded: {n_discarded:,}")

    # ── 4. Assemble Open3D mesh ───────────────────────────────────────────────
    print("[MESH] Assembling Open3D TriangleMesh...")
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices      = o3d.utility.Vector3dVector(vertices)
    mesh.triangles     = o3d.utility.Vector3iVector(triangles)
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    return mesh


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a 3D mesh directly from a depth map + RGB image (no Poisson)."
    )
    parser.add_argument("image",     help="Path to the RGB image (e.g. test.jpg)")
    parser.add_argument("depth_map", help="Path to the depth map PNG (e.g. depth_map.png)")
    parser.add_argument(
        "--scale", type=float, default=50.0,
        help="Depth exaggeration factor (default: 50). Increase for more pronounced relief.",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.05,
        help="Depth-discontinuity threshold in [0,1] (default: 0.05). "
             "Lower = more triangles removed at edges.",
    )
    parser.add_argument(
        "--no-preview", action="store_true",
        help="Skip the Open3D viewer.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()

    # ── Load inputs ───────────────────────────────────────────────────────────
    print(f"[LOAD] Reading image: {args.image}")
    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        print(f"[ERROR] Cannot read image: '{args.image}'", file=sys.stderr)
        sys.exit(1)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    print(f"[LOAD] Reading depth map: {args.depth_map}")
    depth_gray = cv2.imread(args.depth_map, cv2.IMREAD_GRAYSCALE)
    if depth_gray is None:
        print(f"[ERROR] Cannot read depth map: '{args.depth_map}'", file=sys.stderr)
        sys.exit(1)

    # Ensure depth and image share the same spatial dimensions
    h, w = img_rgb.shape[:2]
    if depth_gray.shape != (h, w):
        print(f"[LOAD] Resizing depth map from {depth_gray.shape} to ({h}, {w})")
        depth_gray = cv2.resize(depth_gray, (w, h), interpolation=cv2.INTER_LINEAR)

    depth = depth_gray.astype(np.float32) / 255.0   # → [0, 1]
    print(f"[LOAD] Image: {w}×{h}  |  scale={args.scale}  |  threshold={args.threshold}")

    # ── Build mesh ────────────────────────────────────────────────────────────
    try:
        mesh = depth_map_to_mesh(
            img_rgb, depth,
            scale=args.scale,
            edge_threshold=args.threshold,
        )
    except Exception as e:
        print(f"[ERROR] Mesh build failed: {e}", file=sys.stderr)
        sys.exit(1)

    # ── Save ──────────────────────────────────────────────────────────────────
    o3d.io.write_triangle_mesh("output_mesh.obj", mesh, write_ascii=True)
    print("[SAVE] Saved → output_mesh.obj")

    elapsed = time.time() - t0
    print("=" * 50)
    print(f"  Vertices : {len(mesh.vertices):,}")
    print(f"  Triangles: {len(mesh.triangles):,}")
    print(f"  Time     : {elapsed:.2f}s")
    print("=" * 50)

    # ── Visualize ─────────────────────────────────────────────────────────────
    if not args.no_preview:
        print("[VIEW] Launching Open3D viewer (close window to exit)...")
        o3d.visualization.draw_geometries(
            [mesh],
            window_name="Depth Map Mesh",
            width=1024,
            height=768,
            mesh_show_back_face=True,
        )


if __name__ == "__main__":
    main()
