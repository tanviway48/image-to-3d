# image-to-3d-cv

Convert a single 2D photograph into a colored 3D mesh — entirely on local hardware, no external AI APIs.

---

## Overview

This project implements a multi-stage computer vision pipeline that takes one RGB image as input and produces a textured 3D mesh as output. Every stage — background segmentation, depth estimation, 3D back-projection, and mesh triangulation — runs locally using standard CV and deep learning libraries. There are no calls to cloud APIs (no OpenAI, Gemini, Hugging Face Inference API, or Replicate); the pipeline is a genuine implementation of classical and learned CV techniques, not a wrapper around a hosted model.

---

## Pipeline

### Stage 0 — Background Removal
The input image is passed through a locally-run **U2-Net ONNX model** (via `onnxruntime`) to produce a foreground alpha mask. The subject is composited onto a solid black background before depth estimation. This ensures the background produces a uniform near-zero depth signal, which the mesh triangulation stage can cleanly discard at object boundaries.

### Stage 1 — Depth Estimation (MiDaS)
The background-removed image is fed through **Intel's MiDaS_small CNN**, loaded locally via `torch.hub`. MiDaS produces a relative per-pixel depth map — a 2D array where each value represents the estimated distance of that pixel from the camera. The raw output is upsampled back to the original image resolution via bicubic interpolation and normalized to `[0, 1]`.

### Stage 2 — 3D Back-Projection (Pinhole Camera Model)
Each pixel `(u, v)` with normalized depth `d` is back-projected into 3D space using the standard pinhole camera equations:

```
x = (u - cx) * d * scale / fx
y = -(v - cy) * d * scale / fy
z = d * scale
```

Where `fx = fy = image_width` (focal length estimated from image width), `(cx, cy)` is the principal point at the image center, and `scale` is an adjustable depth exaggeration factor. The Y-axis is negated to convert from image coordinates (Y pointing down) to 3D world coordinates (Y pointing up). Each vertex inherits the RGB color of its source pixel directly — no KD-tree lookup required.

### Stage 3 — Grid Mesh Triangulation
Rather than using surface-closing algorithms like Poisson reconstruction (which hallucinate geometry on the unseen back and sides of objects from single-view data), this pipeline triangulates the depth map's pixel grid directly. For each 2×2 block of adjacent pixels, two triangles are formed. A triangle is **discarded** if the maximum depth difference between any of its three vertices exceeds `edge_threshold × depth_range` — this prevents the mesh from stretching a "skin" across depth discontinuities at object silhouettes and background boundaries. Two iterations of Laplacian smoothing are applied to soften quantization staircase artifacts without blurring real surface detail.

---

## Tech Stack

| Component | Library |
|---|---|
| Language | Python 3.10+ |
| Depth estimation | PyTorch + MiDaS (`torch.hub`) |
| Background removal | U2-Net ONNX via `onnxruntime` |
| Image I/O & preprocessing | OpenCV, Pillow |
| 3D mesh construction & export | Open3D |
| Numerical back-projection | NumPy |
| Depth map visualization | Matplotlib |
| MiDaS model dependency | `timm` |

---

## Installation

```bash
# 1. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# 2. Install dependencies
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install opencv-python open3d matplotlib timm onnxruntime pillow numpy
```

> **Note:** On first run, two model weights are downloaded automatically and cached locally:
> - MiDaS_small (~80 MB) → cached by `torch.hub` in `~/.cache/torch/hub/`
> - U2-Net ONNX (~170 MB) → cached at `~/.u2net/u2net.onnx`
>
> All subsequent runs are fully offline.

---

## Usage

```bash
python main.py <image_path> [options]
```

**Examples:**

```bash
# Basic run — background removal on, default parameters
python main.py photo.jpg

# Save intermediate files (bg-removed image + depth map) and skip the viewer
python main.py photo.jpg --save-intermediate --no-preview

# Custom depth scale and edge threshold
python main.py photo.jpg --depth-scale 80 --edge-threshold 0.02 --no-preview

# Skip background removal (image already has a clean background)
python main.py photo.jpg --skip-bg-removal
```

**CLI flags:**

| Flag | Default | Description |
|---|---|---|
| `--depth-scale` | `50.0` | Z-axis exaggeration multiplier. Increase for more pronounced relief; decrease to flatten. |
| `--edge-threshold` | `0.03` | Depth discontinuity cutoff as a fraction of the depth range. Lower = more triangles removed at edges; higher = more kept. |
| `--skip-bg-removal` | `False` | Bypass Stage 0 and run MiDaS directly on the original image. |
| `--save-intermediate` | `False` | Save `<name>_nobg.png` and `<name>_depth.png` to `output/` for inspection. |
| `--no-preview` | `False` | Skip the Open3D viewer window at the end (useful for headless/scripted runs). |

---

## Output

All results are written to the `output/` directory alongside the input image:

| File | Description |
|---|---|
| `output/<name>_3d.obj` | Final colored mesh — open in Blender, Unity, or any online `.obj` viewer |
| `output/<name>_3d.ply` | Final colored mesh — open in MeshLab, CloudCompare, or Open3D |
| `output/<name>_nobg.png` | Background-removed image (`--save-intermediate` only) |
| `output/<name>_depth.png` | Grayscale depth map (`--save-intermediate` only) |

`.obj` and `.ply` files can be inspected immediately in free tools:
- **Blender** — `File → Import → Wavefront (.obj)`
- **MeshLab** — `File → Import Mesh`
- **Online** — [3dviewer.net](https://3dviewer.net) (drag and drop)

---

## Known Limitations

**This pipeline produces a front-surface (2.5D) reconstruction, not a full 360° model.** A single photograph contains depth information only for visible surfaces — there is no data about the back, underside, or occluded regions of the subject. The resulting mesh is essentially a depth-textured relief of the front face of the object. True 360° reconstruction requires either multiple calibrated viewpoints (multi-view stereo) or a learned volumetric method such as NeRF or 3D Gaussian Splatting.

Additionally:
- **Depth accuracy** is relative, not metric — MiDaS produces ordinal depth, not real-world distances in metres. The `--depth-scale` parameter is an artistic exaggeration factor, not a calibrated value.
- **Boundary artifacts** can occur at object-background edges in regions where the segmentation mask or depth estimate has low confidence, producing slightly ragged silhouette geometry.
- **Flat surfaces** (walls, floors, uniform-colour regions) may produce noisy geometry since MiDaS has little texture gradient to infer depth from.

---

## Sample Output

See `output/sample_result.png` for an example render of the pipeline output.

---

## Project Structure

```
image-to-3d-cv/
├── main.py               # Entry point — orchestrates all pipeline stages
├── preprocess.py         # Stage 0: background removal via U2-Net ONNX
├── grid_mesh.py          # Stage 2: depth grid → triangulated mesh
├── depth_estimation.py   # Standalone depth estimation script
├── point_cloud.py        # Standalone point cloud script (reference)
├── mesh_reconstruction.py# Standalone Poisson mesh script (reference)
├── depth_to_mesh.py      # Standalone grid mesh script (reference)
├── requirements.txt      # Dependency list
└── output/               # Generated meshes and intermediate files
```
