"""
grid_mesh.py — Direct Grid Mesh from MiDaS Depth Map
======================================================
Replaces the Poisson point-cloud pipeline (Stages 2 + 3 in main.py) with a single
function that builds a triangulated mesh directly from the pixel grid structure of
the depth map.

Why this is better than Poisson for single-view depth:
    Poisson reconstruction tries to close a watertight surface, which forces it to
    hallucinate geometry on the back and sides of objects — regions that have no real
    data. Grid meshing only connects pixels that are spatially adjacent AND have
    similar depth values, so it never invents geometry it cannot see.

Algorithm:
    1. Back-project every pixel (u, v) to a 3D vertex using the pinhole camera model.
    2. For each 2×2 block of adjacent pixels, form two triangles (quad split).
    3. Discard any triangle whose vertices span a depth discontinuity larger than
       (edge_threshold × depth_range) — this cuts the "skin" that would otherwise
       stretch across object silhouettes and background boundaries.
    4. Assign vertex colors directly from the RGB pixel (1-to-1 mapping, no KD-tree).
    5. Apply 2 iterations of Laplacian smoothing to soften quantization staircase
       artifacts without blurring real surface detail.
"""

import numpy as np
import open3d as o3d


def _log(msg: str) -> None:
    print(f"[STAGE 2] {msg}", flush=True)


def run_grid_mesh(
    img_rgb: np.ndarray,
    depth_norm: np.ndarray,
    depth_scale: float = 50.0,
    edge_threshold: float = 0.03,
) -> o3d.geometry.TriangleMesh:
    """
    Build a colored TriangleMesh directly from a depth map pixel grid.

    Parameters
    ----------
    img_rgb        : (H, W, 3) uint8 RGB image — must match depth_norm dimensions
    depth_norm     : (H, W) float32 depth map, values normalized to [0, 1]
    depth_scale    : Z-axis exaggeration multiplier so relief is visible in the viewer
                     (default 50 — increase for more dramatic depth, decrease to flatten)
    edge_threshold : fraction of the depth range used as the discontinuity cutoff;
                     triangles whose vertices differ by more than
                     (edge_threshold × depth_range) are discarded
                     (default 0.03 = 3% — lower cuts more edge triangles, higher keeps more)

    Returns
    -------
    o3d.geometry.TriangleMesh with vertices, triangles, vertex_colors, vertex_normals set
    """
    h, w = depth_norm.shape

    # ── 1. Back-project pixel grid → 3D vertices ─────────────────────────────
    _log(f"Back-projecting {w}×{h} pixel grid into 3D vertices...")
    fx = fy = float(w)
    cx, cy  = w / 2.0, h / 2.0

    u = np.arange(w, dtype=np.float32)
    v = np.arange(h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)                        # (H, W) each

    d = depth_norm.astype(np.float32) * depth_scale
    x =  (uu - cx) * d / fx
    y = -((vv - cy) * d / fy)                         # negate Y: image Y-down → 3D Y-up
    z =  d

    # vertex index = row * w + col  (matches triangle index arithmetic below)
    vertices = np.stack([x, y, z], axis=-1).reshape(-1, 3)    # (H*W, 3)
    colors   = img_rgb.reshape(-1, 3).astype(np.float64) / 255.0  # (H*W, 3)

    # ── 2. Build quad triangle indices for every 2×2 pixel block ─────────────
    _log("Building triangle index grid...")
    rows = np.arange(h - 1, dtype=np.int32)
    cols = np.arange(w - 1, dtype=np.int32)
    rr, cc = np.meshgrid(rows, cols, indexing="ij")    # (H-1, W-1) each

    #  tl ── tr
    #  |  ╲  |
    #  bl ── br
    tl = ( rr      * w + cc    ).ravel()
    tr = ( rr      * w + cc + 1).ravel()
    bl = ((rr + 1) * w + cc    ).ravel()
    br = ((rr + 1) * w + cc + 1).ravel()

    # CCW winding viewed from front (camera side):
    #   tri0: tl → tr → bl   (upper-left triangle of quad)
    #   tri1: tr → br → bl   (lower-right triangle of quad)
    tri0 = np.stack([tl, tr, bl], axis=1)              # (N_quads, 3)
    tri1 = np.stack([tr, br, bl], axis=1)

    # ── 3. Discard triangles at depth discontinuities ────────────────────────
    # Threshold is relative to the actual depth range so it adapts to any scene.
    depth_range   = float(depth_norm.max() - depth_norm.min())
    abs_threshold = edge_threshold * depth_range
    _log(
        f"Filtering depth discontinuities  "
        f"(edge_threshold={edge_threshold}, abs={abs_threshold:.4f})..."
    )

    d_flat = depth_norm.ravel()
    d_tl, d_tr, d_bl, d_br = d_flat[tl], d_flat[tr], d_flat[bl], d_flat[br]

    # Max depth spread across all 6 pairs of the 4 quad corners
    max_diff = np.maximum.reduce([
        np.abs(d_tl - d_tr),
        np.abs(d_tl - d_bl),
        np.abs(d_tl - d_br),
        np.abs(d_tr - d_bl),
        np.abs(d_tr - d_br),
        np.abs(d_bl - d_br),
    ])                                                 # (N_quads,)

    keep      = max_diff < abs_threshold
    triangles = np.vstack([tri0[keep], tri1[keep]])    # (N_kept*2, 3)

    n_total     = int(keep.size)
    n_kept      = int(keep.sum())
    n_discarded = n_total - n_kept
    _log(
        f"Quads kept: {n_kept:,}/{n_total:,}  "
        f"({100 * n_kept / n_total:.1f}%)  —  discarded: {n_discarded:,}"
    )

    # ── 4. Assemble Open3D TriangleMesh ───────────────────────────────────────
    _log("Assembling Open3D TriangleMesh...")
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices      = o3d.utility.Vector3dVector(vertices)
    mesh.triangles     = o3d.utility.Vector3iVector(triangles)
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors)

    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()

    # ── 5. Light Laplacian smoothing (2 iterations only) ─────────────────────
    # Just enough to soften depth-quantization staircase artifacts.
    # More iterations would blur real surface detail on a sharp grid mesh.
    _log("Applying Laplacian smoothing (2 iterations)...")
    mesh = mesh.filter_smooth_laplacian(number_of_iterations=2)
    mesh.compute_vertex_normals()

    _log(
        f"Mesh ready — vertices: {len(mesh.vertices):,}  "
        f"triangles: {len(mesh.triangles):,}"
    )
    return mesh
