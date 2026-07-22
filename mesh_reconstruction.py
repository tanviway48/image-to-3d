import numpy as np
import open3d as o3d

# ── 1. Load point cloud ───────────────────────────────────────────────────────
print("Loading point cloud from 'output_pointcloud.ply'...")
pcd = o3d.io.read_point_cloud("output_pointcloud.ply")
if not pcd.has_points():
    raise ValueError("Point cloud is empty. Run point_cloud.py first.")
print(f"Loaded {len(pcd.points):,} points  |  has colors: {pcd.has_colors()}")

# ── 2. Downsample to reduce noise and speed up reconstruction ─────────────────
print("Downsampling point cloud...")
pcd = pcd.voxel_down_sample(voxel_size=0.005)
print(f"Points after downsampling: {len(pcd.points):,}")

# ── 3. Estimate normals ───────────────────────────────────────────────────────
print("Estimating normals...")
pcd.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.02, max_nn=30)
)
# Orient normals consistently toward the camera (origin)
pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, -1.0]))
print("Normals estimated and oriented")

# ── 4. Poisson surface reconstruction ────────────────────────────────────────
print("Running Poisson surface reconstruction (depth=9)...")
mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
    pcd, depth=9, width=0, scale=1.1, linear_fit=False
)
print(f"Raw mesh — vertices: {len(mesh.vertices):,}  triangles: {len(mesh.triangles):,}")

# ── 5. Remove low-density artifacts ──────────────────────────────────────────
print("Removing low-density vertices (sparse-region artifacts)...")
densities = np.asarray(densities)
# Keep vertices above the 10th percentile density threshold
density_threshold = np.quantile(densities, 0.10)
vertices_to_remove = densities < density_threshold
mesh.remove_vertices_by_mask(vertices_to_remove)
mesh.remove_degenerate_triangles()
mesh.remove_unreferenced_vertices()
print(f"Cleaned mesh — vertices: {len(mesh.vertices):,}  triangles: {len(mesh.triangles):,}")

# ── 6. Transfer vertex colors from point cloud ────────────────────────────────
print("Transferring colors from point cloud to mesh vertices...")
# Build a KD-tree on the original point cloud, query nearest neighbor per mesh vertex
pcd_tree = o3d.geometry.KDTreeFlann(pcd)
mesh_vertices = np.asarray(mesh.vertices)
pcd_colors = np.asarray(pcd.colors)
vertex_colors = np.zeros((len(mesh_vertices), 3), dtype=np.float64)

for i, vertex in enumerate(mesh_vertices):
    _, idx, _ = pcd_tree.search_knn_vector_3d(vertex, 1)
    vertex_colors[i] = pcd_colors[idx[0]]

mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
print("Colors transferred")

# ── 7. Correct orientation (image Y-down → 3D Y-up already handled in point_cloud.py)
#        This guard catches any residual flip if the PLY was generated before that fix.
vertices = np.asarray(mesh.vertices)
if vertices[:, 1].mean() < 0:   # majority of geometry still below origin → still flipped
    print("Applying Y-flip correction...")
    R = mesh.get_rotation_matrix_from_xyz((np.pi, 0, 0))  # 180° around X
    mesh.rotate(R, center=mesh.get_center())
    print("Orientation corrected")

# ── 8. Smooth mesh lightly to reduce staircase artifacts ─────────────────────
print("Applying Laplacian smoothing (5 iterations)...")
mesh = mesh.filter_smooth_laplacian(number_of_iterations=5)
mesh.compute_vertex_normals()

# ── 8. Save outputs ───────────────────────────────────────────────────────────
print("Saving mesh...")
o3d.io.write_triangle_mesh("output_mesh.ply", mesh, write_ascii=False)
o3d.io.write_triangle_mesh("output_mesh.obj", mesh, write_ascii=True)
print("Saved 'output_mesh.ply' and 'output_mesh.obj'")

print(
    f"\nFinal mesh — vertices: {len(mesh.vertices):,}  "
    f"triangles: {len(mesh.triangles):,}"
)

# ── 9. Visualize ──────────────────────────────────────────────────────────────
print("Launching Open3D viewer (close the window to exit)...")
o3d.visualization.draw_geometries(
    [mesh],
    window_name="3D Mesh",
    width=1024,
    height=768,
    mesh_show_back_face=True,
)
