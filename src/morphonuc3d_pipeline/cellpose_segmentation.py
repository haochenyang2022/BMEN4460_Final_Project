from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from tifffile import imread, imwrite

from .io import discover_tiff_files, load_json_config, relative_output_path, strip_suffix


DEFAULT_CELLPOSE_CONFIG: dict[str, Any] = {
    "data_root": "DATA/eGFP-LaminB3",
    "image_suffix": "_n2v_3d.tif",
    "annotation_suffix": "_anno.tif",
    "segmentation_suffix": "_seg.tif",
    "model_dir": "models",
    "model_name": "cellpose_n2v_3d",
    "pretrained_model": "cpsam",
    "epochs": 100,
    "learning_rate": 2e-4,
    "weight_decay": 1e-4,
    "batch_size": 4,
    "gpu": False,
}


def _load_cellpose():
    try:
        from cellpose import models, train
    except ImportError as exc:
        raise ImportError("Cellpose stages require the 'cellpose' package.") from exc
    return models, train


def load_cellpose_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = dict(DEFAULT_CELLPOSE_CONFIG)
    if config_path is not None:
        config.update(load_json_config(config_path))
    if overrides:
        config.update(overrides)
    return config


def find_training_pairs(
    data_root: str | Path,
    image_suffix: str,
    annotation_suffix: str,
) -> list[tuple[Path, Path]]:
    data_root = Path(data_root)
    masks = sorted(data_root.rglob(f"*{annotation_suffix}"))
    pairs = []
    for mask_path in masks:
        stem = strip_suffix(mask_path.name, annotation_suffix)
        image_path = mask_path.with_name(stem + image_suffix)
        if image_path.exists():
            pairs.append((image_path, mask_path))
        else:
            print(f"missing image for mask: {mask_path}")
    return pairs


def volume_to_annotated_slices(image_path: str | Path, mask_path: str | Path):
    image = np.asarray(imread(image_path), dtype=np.float32)
    mask = np.asarray(imread(mask_path))
    if image.shape != mask.shape:
        raise ValueError(f"Shape mismatch for {image_path}: image {image.shape}, mask {mask.shape}")

    images, masks = [], []
    for z_idx in range(mask.shape[0]):
        if mask[z_idx].max() > 0:
            images.append(image[z_idx])
            masks.append(mask[z_idx].astype(np.int32))

    print(f"{Path(image_path).name}: {len(images)} annotated slices, {len(np.unique(mask)) - 1} objects")
    return images, masks


def train_cellpose(config: dict[str, Any]):
    models, train = _load_cellpose()

    data_root = Path(config.get("train_data_root") or config.get("data_root"))
    image_suffix = config.get("image_suffix", DEFAULT_CELLPOSE_CONFIG["image_suffix"])
    annotation_suffix = config.get("annotation_suffix", DEFAULT_CELLPOSE_CONFIG["annotation_suffix"])
    model_dir = Path(config.get("model_dir", "models"))
    model_name = config.get("model_name", DEFAULT_CELLPOSE_CONFIG["model_name"])
    pretrained_model = config.get("pretrained_model") or "cpsam"
    gpu = bool(config.get("gpu", False))

    pairs = find_training_pairs(data_root, image_suffix, annotation_suffix)
    if not pairs:
        raise FileNotFoundError(
            f"No Cellpose training pairs found under {data_root} with "
            f"{image_suffix=} and {annotation_suffix=}."
        )

    train_images, train_masks = [], []
    for image_path, mask_path in pairs:
        images, masks = volume_to_annotated_slices(image_path, mask_path)
        train_images.extend(images)
        train_masks.extend(masks)

    if not train_images:
        raise ValueError("No annotated slices found for Cellpose fine-tuning.")

    model = models.CellposeModel(gpu=gpu, pretrained_model=pretrained_model)
    new_model_path, train_losses, test_losses = train.train_seg(
        model.net,
        train_data=train_images,
        train_labels=train_masks,
        normalize=True,
        n_epochs=int(config.get("epochs", 100)),
        learning_rate=float(config.get("learning_rate", 2e-4)),
        weight_decay=float(config.get("weight_decay", 1e-4)),
        batch_size=int(config.get("batch_size", 4)),
        min_train_masks=1,
        model_name=model_name,
        save_path=str(model_dir),
    )

    model_dir.mkdir(parents=True, exist_ok=True)
    plot_path = model_dir / f"{model_name}_loss.png"
    plt.figure(figsize=(6, 4))
    plt.plot(train_losses, label="train")
    if test_losses is not None and len(test_losses) > 0:
        plt.plot(test_losses, label="test")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()

    print(f"Cellpose model saved to: {new_model_path}")
    print(f"Loss plot saved to: {plot_path}")
    return new_model_path


def _cellpose_eval(model, volume: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    do_3d = bool(config.get("do_3d", True))
    channels = config.get("channels", [0, 0])
    diameter = config.get("diameter", None)
    anisotropy = config.get("anisotropy", None)
    normalize = bool(config.get("normalize", True))
    stitch_threshold = config.get("stitch_threshold", None)

    kwargs: dict[str, Any] = {
        "do_3D": do_3d,
        "diameter": diameter,
        "normalize": normalize,
    }
    if channels is not None:
        kwargs["channels"] = channels
    if anisotropy is not None:
        kwargs["anisotropy"] = anisotropy
    if stitch_threshold is not None and not do_3d:
        kwargs["stitch_threshold"] = stitch_threshold

    try:
        result = model.eval(volume, **kwargs)
    except TypeError:
        minimal_kwargs = {"do_3D": do_3d, "diameter": diameter}
        if anisotropy is not None:
            minimal_kwargs["anisotropy"] = anisotropy
        result = model.eval(volume, **minimal_kwargs)

    masks = result[0] if isinstance(result, (tuple, list)) else result
    if isinstance(masks, list):
        masks = masks[0]
    return np.asarray(masks, dtype=np.int32)


def segment_volume(image_path: str | Path, output_path: str | Path, config: dict[str, Any]) -> Path:
    models, _ = _load_cellpose()
    image_path = Path(image_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pretrained_model = config.get("pretrained_model")
    if not pretrained_model:
        model_dir = Path(config.get("model_dir", "models"))
        model_name = config.get("model_name", DEFAULT_CELLPOSE_CONFIG["model_name"])
        pretrained_model = str(model_dir / model_name)

    model = models.CellposeModel(gpu=bool(config.get("gpu", False)), pretrained_model=pretrained_model)
    volume = np.asarray(imread(image_path), dtype=np.float32)
    if volume.ndim == 2:
        volume = volume[np.newaxis, ...]
    masks = _cellpose_eval(model, volume, config)
    imwrite(output_path, masks.astype(np.int32))
    print(f"segmentation saved: {output_path}")
    return output_path


def segmentation_output_path(
    image_path: str | Path,
    output_dir: str | Path,
    input_root: str | Path | None,
    image_suffix: str,
    segmentation_suffix: str,
) -> Path:
    image_path = Path(image_path)
    stem = strip_suffix(image_path.name, image_suffix)
    rel_path = relative_output_path(image_path, output_dir, input_root=input_root)
    return rel_path.parent / f"{stem}{segmentation_suffix}"


def segment_directory(
    image_root: str | Path,
    output_dir: str | Path,
    config: dict[str, Any],
    overwrite: bool = False,
) -> list[Path]:
    image_suffix = config.get("image_suffix", DEFAULT_CELLPOSE_CONFIG["image_suffix"])
    segmentation_suffix = config.get("segmentation_suffix", DEFAULT_CELLPOSE_CONFIG["segmentation_suffix"])
    image_paths = discover_tiff_files(image_root, image_suffix)
    if not image_paths:
        raise FileNotFoundError(f"No images matching *{image_suffix} found under {image_root}")

    outputs = []
    for image_path in image_paths:
        out_path = segmentation_output_path(
            image_path,
            output_dir=output_dir,
            input_root=image_root,
            image_suffix=image_suffix,
            segmentation_suffix=segmentation_suffix,
        )
        if out_path.exists() and not overwrite:
            print(f"skip existing segmentation: {out_path}")
            outputs.append(out_path)
            continue
        outputs.append(segment_volume(image_path, out_path, config))
    return outputs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train or run Cellpose segmentation.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--mode", choices=["train", "segment"], required=True)
    parser.add_argument("--image-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    config = load_cellpose_config(args.config)
    if args.mode == "train":
        train_cellpose(config)
    else:
        if args.image_root is None or args.output_dir is None:
            raise ValueError("--image-root and --output-dir are required for segmentation.")
        segment_directory(args.image_root, args.output_dir, config, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
