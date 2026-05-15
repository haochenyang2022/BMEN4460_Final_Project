from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .dgcnn import DGCNNPointCloudAutoEncoder
from .io import load_json_config, save_json
from .mesh_pointcloud import load_pointcloud_file
from .pointcloud_core import normalize_point_cloud, resample_point_cloud, resolve_device


def _rng(random_state: int | None = None):
    return np.random.default_rng(random_state)


def load_point_clouds_from_ply(
    pointcloud_root: str | Path,
    glob_pattern: str = "**/*.ply",
    n_points: int = 1024,
    normalize: bool = True,
    random_state: int | None = 0,
) -> tuple[np.ndarray, np.ndarray]:
    pointcloud_root = Path(pointcloud_root)
    files = sorted(pointcloud_root.glob(glob_pattern))
    if not files:
        raise FileNotFoundError(f"No point-cloud files matching {glob_pattern} under {pointcloud_root}")

    rng = _rng(random_state)
    points_all = []
    ids = []
    for path in files:
        points = load_pointcloud_file(path)
        points = resample_point_cloud(points, n_points=n_points, rng=rng)
        if normalize:
            points = normalize_point_cloud(points)
        points_all.append(points)
        ids.append(f"{path.parent.name}_{path.stem}")
    return np.stack(points_all, axis=0).astype(np.float32), np.asarray(ids)


def load_point_cloud_dataset(
    dataset_path: str | Path | None = None,
    pointcloud_root: str | Path | None = None,
    n_points: int = 1024,
    normalize: bool = True,
    random_state: int | None = 0,
) -> tuple[np.ndarray, np.ndarray]:
    if dataset_path is not None:
        data = np.load(dataset_path, allow_pickle=True)
        points = np.asarray(data["points"], dtype=np.float32)
        ids = np.asarray(data["ids"]).astype(str) if "ids" in data else np.asarray([str(i) for i in range(len(points))])
        rng = _rng(random_state)
        processed = []
        for cloud in points:
            cloud = resample_point_cloud(cloud, n_points=n_points, rng=rng)
            if normalize:
                cloud = normalize_point_cloud(cloud)
            processed.append(cloud)
        return np.stack(processed, axis=0).astype(np.float32), ids

    if pointcloud_root is None:
        raise ValueError("Either dataset_path or pointcloud_root must be provided.")
    return load_point_clouds_from_ply(
        pointcloud_root=pointcloud_root,
        n_points=n_points,
        normalize=normalize,
        random_state=random_state,
    )


def encode_in_batches(model, points: np.ndarray, device, batch_size: int = 16) -> np.ndarray:
    latents = []
    for start in range(0, len(points), int(batch_size)):
        end = min(start + int(batch_size), len(points))
        latents.append(model.encode(points[start:end], device=device))
    return np.concatenate(latents, axis=0)


def write_history_csv(history: dict[str, list[float]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "loss", "chamfer", "relative"])
        writer.writeheader()
        for idx, epoch in enumerate(history["epoch"]):
            writer.writerow(
                {
                    "epoch": epoch,
                    "loss": history["loss"][idx],
                    "chamfer": history["chamfer"][idx],
                    "relative": history["relative"][idx],
                }
            )
    return path


def train_dgcnn_autoencoder(config: dict[str, Any]) -> dict[str, Path]:
    output_dir = Path(config.get("output_dir", "outputs/dgcnn_autoencoder"))
    output_dir.mkdir(parents=True, exist_ok=True)

    n_points = int(config.get("n_points", 1024))
    points, ids = load_point_cloud_dataset(
        dataset_path=config.get("dataset_path"),
        pointcloud_root=config.get("pointcloud_root"),
        n_points=n_points,
        normalize=bool(config.get("normalize", True)),
        random_state=config.get("random_state", 0),
    )
    print(f"Loaded point clouds: {points.shape}")

    device = resolve_device(device=config.get("device", "auto"))
    model = DGCNNPointCloudAutoEncoder(
        latent_dim=int(config.get("latent_dim", 128)),
        num_points=points.shape[1],
        k=int(config.get("k", 20)),
        emb_dims=int(config.get("emb_dims", 512)),
        encoder_dropout=float(config.get("encoder_dropout", 0.1)),
    ).to(device)

    history = model.train_model(
        points,
        epochs=int(config.get("epochs", 100)),
        batch_size=int(config.get("batch_size", 8)),
        lr=float(config.get("lr", 1e-3)),
        device=device,
        weight_decay=float(config.get("weight_decay", 0.0)),
        chamfer_weight=float(config.get("chamfer_weight", 1.0)),
        relative_weight=float(config.get("relative_weight", 0.0)),
        relative_mode=config.get("relative_mode", "knn"),
        knn_k=int(config.get("knn_k", 16)),
        global_num_pairs=config.get("global_num_pairs", 2048),
        relative_p=int(config.get("relative_p", 1)),
        verbose=bool(config.get("verbose", True)),
    )

    checkpoint_path = output_dir / "model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "latent_dim": model.latent_dim,
                "num_points": model.num_points,
                "k": model.k,
                "emb_dims": model.emb_dims,
                "encoder_dropout": model.encoder_dropout,
            },
            "training_config": config,
            "history": history,
            "ids": ids,
        },
        checkpoint_path,
    )

    history_path = write_history_csv(history, output_dir / "training_history.csv")
    latents = encode_in_batches(
        model,
        points,
        device=device,
        batch_size=int(config.get("encode_batch_size", config.get("batch_size", 8))),
    )
    latents_path = output_dir / "latents.npz"
    np.savez_compressed(latents_path, ids=ids, latents=latents)
    save_json({"n_point_clouds": int(len(points)), "latent_dim": int(latents.shape[1])}, output_dir / "summary.json")

    print(f"checkpoint saved: {checkpoint_path}")
    print(f"latents saved   : {latents_path}")
    return {"checkpoint": checkpoint_path, "history": history_path, "latents": latents_path}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train DGCNN point-cloud autoencoder.")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    train_dgcnn_autoencoder(load_json_config(args.config))


if __name__ == "__main__":
    main()
