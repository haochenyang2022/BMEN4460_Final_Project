from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from tifffile import imread

from .io import discover_tiff_files, strip_suffix


def _load_geometry_deps():
    try:
        import trimesh
        from skimage.filters import gaussian
        from skimage.measure import marching_cubes
    except ImportError as exc:
        raise ImportError("Geometry export requires 'trimesh' and 'scikit-image'.") from exc
    return trimesh, gaussian, marching_cubes


def load_pointcloud_file(path: str | Path) -> np.ndarray:
    trimesh, _, _ = _load_geometry_deps()
    obj = trimesh.load(str(path), process=False)
    if hasattr(obj, "vertices"):
        points = np.asarray(obj.vertices, dtype=np.float32)
    elif hasattr(obj, "geometry"):
        vertices = [np.asarray(geom.vertices) for geom in obj.geometry.values() if hasattr(geom, "vertices")]
        if not vertices:
            raise ValueError(f"No vertices found in {path}")
        points = np.concatenate(vertices, axis=0).astype(np.float32)
    else:
        raise ValueError(f"Unsupported point-cloud file: {path}")

    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Expected point cloud with shape (N, C>=3), got {points.shape}")
    return points[:, :3].astype(np.float32)


def label_to_mesh_and_pointcloud(
    mask: np.ndarray,
    label: int,
    voxel_size: np.ndarray,
    n_points: int,
    smooth: bool = False,
    smooth_sigma_um: float = 0.1,
    center_points: bool = True,
):
    trimesh, gaussian, marching_cubes = _load_geometry_deps()
    volume = (mask == label).astype(np.float32)
    if volume.sum() == 0:
        raise ValueError(f"Label {label} is empty.")

    if smooth:
        sigma_vox = np.asarray(smooth_sigma_um, dtype=np.float32) / np.asarray(voxel_size, dtype=np.float32)
        volume = gaussian(volume, sigma=sigma_vox, preserve_range=True)

    verts, faces, _, _ = marching_cubes(volume, level=0.5, spacing=voxel_size)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    points, _ = trimesh.sample.sample_surface(mesh, int(n_points))
    points = np.asarray(points, dtype=np.float32)
    center = points.mean(axis=0)
    if center_points:
        points = points - center
    return mesh, points.astype(np.float32), center.astype(np.float32)


def export_geometry_for_mask(
    mask_path: str | Path,
    output_dir: str | Path,
    mask_suffix: str = "_seg.tif",
    voxel_size_um: list[float] | tuple[float, float, float] | np.ndarray = (1.0, 1.0, 1.0),
    n_points: int = 1024,
    min_voxels: int = 100,
    smooth: bool = False,
    smooth_sigma_um: float = 0.1,
    save_mesh: bool = True,
    save_pointcloud: bool = True,
    center_points: bool = True,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    trimesh, _, _ = _load_geometry_deps()
    mask_path = Path(mask_path)
    output_dir = Path(output_dir)
    sample_id = strip_suffix(mask_path.name, mask_suffix)
    mesh_dir = output_dir / "meshes" / sample_id
    point_dir = output_dir / "point_clouds" / sample_id
    if save_mesh:
        mesh_dir.mkdir(parents=True, exist_ok=True)
    if save_pointcloud:
        point_dir.mkdir(parents=True, exist_ok=True)

    mask = np.asarray(imread(mask_path))
    voxel_size = np.asarray(voxel_size_um, dtype=np.float32)
    labels = np.unique(mask)
    labels = labels[labels > 0]
    labels = [int(label) for label in labels if int((mask == label).sum()) >= int(min_voxels)]

    rows: list[dict[str, Any]] = []
    point_clouds: list[np.ndarray] = []
    print(f"{mask_path} -> {output_dir} ({len(labels)} labels)")

    for label in labels:
        try:
            mesh, points, center = label_to_mesh_and_pointcloud(
                mask=mask,
                label=label,
                voxel_size=voxel_size,
                n_points=n_points,
                smooth=smooth,
                smooth_sigma_um=smooth_sigma_um,
                center_points=center_points,
            )
        except Exception as exc:
            print(f"skip label {label} in {mask_path.name}: {exc}")
            continue

        nucleus_id = f"{sample_id}_{label}"
        mesh_path = mesh_dir / f"{label}.ply"
        point_path = point_dir / f"{label}.ply"
        if save_mesh:
            mesh.export(mesh_path)
        if save_pointcloud:
            trimesh.PointCloud(vertices=points).export(point_path)

        voxel_count = int((mask == label).sum())
        rows.append(
            {
                "id": nucleus_id,
                "sample_id": sample_id,
                "label_id": label,
                "mask_path": str(mask_path),
                "mesh_path": str(mesh_path) if save_mesh else "",
                "pointcloud_path": str(point_path) if save_pointcloud else "",
                "voxel_count": voxel_count,
                "center_z": float(center[0]),
                "center_y": float(center[1]),
                "center_x": float(center[2]),
            }
        )
        point_clouds.append(points)

    return rows, point_clouds


def write_metadata_csv(rows: list[dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "id",
        "sample_id",
        "label_id",
        "mask_path",
        "mesh_path",
        "pointcloud_path",
        "voxel_count",
        "center_z",
        "center_y",
        "center_x",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def convert_masks_to_geometry(
    mask_root: str | Path,
    output_dir: str | Path,
    dataset_path: str | Path | None = None,
    mask_suffix: str = "_seg.tif",
    voxel_size_um: list[float] | tuple[float, float, float] | np.ndarray = (1.0, 1.0, 1.0),
    n_points: int = 1024,
    min_voxels: int = 100,
    smooth: bool = False,
    smooth_sigma_um: float = 0.1,
    save_mesh: bool = True,
    save_pointcloud: bool = True,
    center_points: bool = True,
) -> dict[str, Path]:
    mask_paths = discover_tiff_files(mask_root, mask_suffix)
    if not mask_paths:
        raise FileNotFoundError(f"No masks matching *{mask_suffix} found under {mask_root}")

    output_dir = Path(output_dir)
    all_rows: list[dict[str, Any]] = []
    all_points: list[np.ndarray] = []

    for mask_path in mask_paths:
        rows, points = export_geometry_for_mask(
            mask_path=mask_path,
            output_dir=output_dir,
            mask_suffix=mask_suffix,
            voxel_size_um=voxel_size_um,
            n_points=n_points,
            min_voxels=min_voxels,
            smooth=smooth,
            smooth_sigma_um=smooth_sigma_um,
            save_mesh=save_mesh,
            save_pointcloud=save_pointcloud,
            center_points=center_points,
        )
        all_rows.extend(rows)
        all_points.extend(points)

    if not all_points:
        raise ValueError("No valid point clouds were created from the segmentation masks.")

    metadata_path = write_metadata_csv(all_rows, output_dir / "pointcloud_metadata.csv")
    dataset_path = Path(dataset_path) if dataset_path is not None else output_dir / "point_clouds.npz"
    dataset_path.parent.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        dataset_path,
        points=np.stack(all_points, axis=0).astype(np.float32),
        ids=np.asarray([row["id"] for row in all_rows]),
        sample_ids=np.asarray([row["sample_id"] for row in all_rows]),
        label_ids=np.asarray([row["label_id"] for row in all_rows], dtype=np.int64),
        pointcloud_paths=np.asarray([row["pointcloud_path"] for row in all_rows]),
        mesh_paths=np.asarray([row["mesh_path"] for row in all_rows]),
    )
    print(f"metadata saved: {metadata_path}")
    print(f"dataset saved : {dataset_path}")
    return {"metadata": metadata_path, "dataset": dataset_path}
