from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np

from .io import (
    center_crop_xy,
    discover_czi_files,
    limit_z,
    load_czi_volume,
    load_json_config,
    percentile_normalize,
    relative_output_path,
    write_tiff_volume,
)


DEFAULT_N2V_CONFIG: dict[str, Any] = {
    "data_root": "DATA/eGFP-LaminB3",
    "glob": "*.czi",
    "skip_stems": ["settings"],
    "channel": 0,
    "model_name": "n2v_nuclei_3d",
    "model_mode": "3d",
    "layout": [0, 0, "channel", 0, "z", "y", "x", 0],
    "n_tiles_3d": [2, 4, 4, 1],
}


def _load_n2v_classes():
    try:
        from n2v.models import N2V, N2VConfig
    except ImportError as exc:
        raise ImportError("Noise2Void stages require the 'n2v' package.") from exc
    return N2V, N2VConfig


def load_n2v_config(config_path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    config = dict(DEFAULT_N2V_CONFIG)
    if config_path is not None:
        config.update(load_json_config(config_path))
    if overrides:
        config.update(overrides)
    return config


def build_3d_dataset(
    image_paths: list[Path],
    config: dict[str, Any],
    crop_size: int | None = 256,
    max_z: int | None = 32,
) -> np.ndarray:
    """Return N2V training data shaped (N, Z, Y, X, 1)."""
    volumes = []
    for image_path in image_paths:
        volume = load_czi_volume(
            image_path,
            layout=config.get("layout"),
            channel=int(config.get("channel", 0)),
        )
        volume = percentile_normalize(volume)
        volume = limit_z(volume, max_z=max_z)
        volume = center_crop_xy(volume, crop_size=crop_size)

        if float(np.std(volume)) <= 1e-6:
            print(f"{image_path.name}: skipped empty volume")
            continue

        volumes.append(volume[..., np.newaxis])
        print(f"{image_path.name}: kept volume {volume.shape}")

    if not volumes:
        raise ValueError("No non-empty nuclei volumes found for N2V training.")
    return np.stack(volumes, axis=0)


def split_image_paths(image_paths: list[Path], val_image_count: int) -> tuple[list[Path], list[Path]]:
    if len(image_paths) <= 1:
        return image_paths, []
    val_image_count = min(int(val_image_count), len(image_paths) - 1)
    return image_paths[:-val_image_count], image_paths[-val_image_count:]


def train_n2v(
    config: dict[str, Any],
    image_paths: list[str | Path] | None = None,
    model_dir: str | Path = "models",
    model_name: str | None = None,
    val_image_count: int = 1,
    crop_size: int | None = 256,
    max_z: int | None = 32,
    patch_size_xy: int = 64,
    patch_size_z: int = 16,
    batch_size: int = 1,
    epochs: int = 50,
    steps_per_epoch: int = 100,
):
    N2V, N2VConfig = _load_n2v_classes()
    model_name = model_name or config.get("model_name") or DEFAULT_N2V_CONFIG["model_name"]

    if image_paths is None:
        image_paths = discover_czi_files(
            data_root=config.get("data_root", DEFAULT_N2V_CONFIG["data_root"]),
            glob_pattern=config.get("glob", "*.czi"),
            skip_stems=config.get("skip_stems", []),
        )
    else:
        image_paths = [Path(path) for path in image_paths]

    if not image_paths:
        raise FileNotFoundError("No .czi files found for N2V training.")

    train_paths, val_paths = split_image_paths(list(image_paths), val_image_count)
    print(f"Training N2V from {len(image_paths)} CZI file(s)")
    print(f"train images: {len(train_paths)}")
    print(f"val images: {len(val_paths)}")

    x_train = build_3d_dataset(train_paths, config=config, crop_size=crop_size, max_z=max_z)
    x_val = (
        build_3d_dataset(val_paths, config=config, crop_size=crop_size, max_z=max_z)
        if val_paths
        else x_train[:1]
    )

    n2v_config = N2VConfig(
        x_train,
        unet_kern_size=3,
        train_steps_per_epoch=int(steps_per_epoch),
        train_epochs=int(epochs),
        train_loss="mse",
        batch_norm=True,
        train_batch_size=int(batch_size),
        n2v_perc_pix=0.198,
        n2v_patch_shape=(int(patch_size_z), int(patch_size_xy), int(patch_size_xy)),
        n2v_manipulator="uniform_withCP",
        n2v_neighborhood_radius=5,
    )

    model = N2V(config=n2v_config, name=model_name, basedir=str(model_dir))
    history = model.train(x_train, x_val)
    print(f"Saved N2V model to: {Path(model_dir) / model_name}")
    return model, history


def predict_2d(model, volume: np.ndarray, n_tiles_2d: tuple[int, int] = (2, 2)) -> np.ndarray:
    pred_slices = []
    for z_idx in range(volume.shape[0]):
        pred = model.predict(volume[z_idx], axes="YX", n_tiles=n_tiles_2d)
        pred_slices.append(np.asarray(pred, dtype=np.float32))
    return np.stack(pred_slices, axis=0)


def predict_3d(model, volume: np.ndarray, n_tiles_3d: tuple[int, int, int, int]) -> np.ndarray:
    volume_zyxc = volume[..., np.newaxis]
    pred = model.predict(volume_zyxc, axes="ZYXC", n_tiles=n_tiles_3d)
    return np.squeeze(pred, axis=-1).astype(np.float32)


def predict_n2v(
    config: dict[str, Any],
    image_paths: list[str | Path] | None = None,
    model_dir: str | Path = "models",
    model_name: str | None = None,
    model_mode: str | None = None,
    output_dir: str | Path | None = None,
    input_root: str | Path | None = None,
    crop_size: int | None = None,
    max_z: int | None = None,
    overwrite: bool = False,
) -> list[Path]:
    N2V, _ = _load_n2v_classes()
    model_name = model_name or config.get("model_name")
    model_mode = model_mode or config.get("model_mode", "3d")
    if model_name is None:
        raise ValueError("model_name must be provided for N2V prediction.")
    if model_mode not in {"2d", "3d"}:
        raise ValueError("model_mode must be '2d' or '3d'.")

    if image_paths is None:
        image_paths = discover_czi_files(
            data_root=config.get("data_root", DEFAULT_N2V_CONFIG["data_root"]),
            glob_pattern=config.get("glob", "*.czi"),
            skip_stems=config.get("skip_stems", []),
        )
    else:
        image_paths = [Path(path) for path in image_paths]

    if not image_paths:
        raise FileNotFoundError("No .czi files found for N2V prediction.")

    n_tiles_3d = tuple(config.get("n_tiles_3d", [2, 4, 4, 1]))
    n_tiles_2d = tuple(config.get("n_tiles_2d", [2, 2]))
    crop_size = crop_size if crop_size is not None else config.get("predict_crop_size", config.get("crop_size", 0))
    max_z = max_z if max_z is not None else config.get("predict_max_z", config.get("max_z", 0))
    crop_size = None if not crop_size else int(crop_size)
    max_z = None if not max_z else int(max_z)

    model = N2V(config=None, name=model_name, basedir=str(model_dir))
    output_paths = []
    suffix = f"_n2v_{model_mode}.tif"

    print(f"N2V model: {Path(model_dir) / model_name}")
    print(f"CZI files: {len(image_paths)}")

    for image_path in image_paths:
        image_path = Path(image_path)
        if output_dir is None:
            out_path = image_path.with_name(f"{image_path.stem}{suffix}")
        else:
            out_path = relative_output_path(image_path, output_dir, input_root=input_root, suffix=suffix)

        if out_path.exists() and not overwrite:
            print(f"skip existing: {out_path}")
            output_paths.append(out_path)
            continue

        print(f"denoise: {image_path}")
        volume = load_czi_volume(
            image_path,
            layout=config.get("layout"),
            channel=int(config.get("channel", 0)),
        )
        volume = percentile_normalize(volume)
        volume = limit_z(volume, max_z=max_z)
        volume = center_crop_xy(volume, crop_size=crop_size)

        if model_mode == "2d":
            volume_pred = predict_2d(model, volume, n_tiles_2d=n_tiles_2d)
        else:
            volume_pred = predict_3d(model, volume, n_tiles_3d=n_tiles_3d)

        write_tiff_volume(out_path, volume_pred, dtype=np.float32)
        print(f"saved: {out_path}")
        output_paths.append(out_path)

    return output_paths


def main_predict(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Noise2Void prediction for MorphoNuc3D.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--model-mode", choices=["2d", "3d"], default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    config = load_n2v_config(args.config)
    predict_n2v(
        config=config,
        model_dir=args.model_dir,
        model_name=args.model_name,
        model_mode=args.model_mode,
        output_dir=args.output_dir,
        input_root=config.get("data_root"),
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main_predict()
