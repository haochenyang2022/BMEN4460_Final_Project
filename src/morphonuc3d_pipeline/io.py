from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


DEFAULT_CZI_LAYOUT = [0, 0, "channel", 0, "z", "y", "x", 0]


def load_json_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(data: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")
    return path


def recursive_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = recursive_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def discover_czi_files(
    data_root: str | Path,
    glob_pattern: str = "*.czi",
    skip_stems: Iterable[str] | None = None,
) -> list[Path]:
    data_root = Path(data_root)
    skip = {stem.lower() for stem in (skip_stems or [])}
    return sorted(
        path
        for path in data_root.rglob(glob_pattern)
        if path.suffix.lower() == ".czi" and path.stem.lower() not in skip
    )


def discover_tiff_files(
    data_root: str | Path,
    suffix: str,
) -> list[Path]:
    data_root = Path(data_root)
    return sorted(path for path in data_root.rglob(f"*{suffix}") if path.is_file())


def _load_czi_array(image_path: str | Path) -> np.ndarray:
    try:
        from czifile import imread as czi_imread
    except ImportError as exc:
        raise ImportError("Reading .czi files requires the 'czifile' package.") from exc

    return np.asarray(czi_imread(str(image_path)), dtype=np.float32)


def load_czi_volume(
    image_path: str | Path,
    layout: list[Any] | None = None,
    channel: int = 0,
) -> np.ndarray:
    """Load one CZI channel and return a volume shaped (Z, Y, X)."""
    image_path = Path(image_path)
    image = _load_czi_array(image_path)
    layout = layout or DEFAULT_CZI_LAYOUT

    if image.ndim != len(layout):
        raise ValueError(
            f"Layout length {len(layout)} does not match ndim {image.ndim} "
            f"for {image_path}. shape={image.shape}"
        )

    index = []
    kept_axes = []
    for token in layout:
        if token == "channel":
            index.append(int(channel))
        elif token in {"z", "y", "x"}:
            index.append(slice(None))
            kept_axes.append(token)
        else:
            index.append(int(token))

    volume = np.asarray(image[tuple(index)], dtype=np.float32)
    if volume.ndim != len(kept_axes):
        raise ValueError(f"Unexpected extracted shape {volume.shape}; kept_axes={kept_axes}")

    axis_map = {name: idx for idx, name in enumerate(kept_axes)}
    if set(kept_axes) == {"z", "y", "x"}:
        volume = np.transpose(volume, [axis_map["z"], axis_map["y"], axis_map["x"]])
    elif kept_axes == ["y", "x"]:
        volume = volume[np.newaxis, ...]
    else:
        raise ValueError(f"Layout must keep z/y/x or y/x, got {kept_axes}")

    return np.asarray(volume, dtype=np.float32)


def load_tiff_volume(path: str | Path) -> np.ndarray:
    try:
        from tifffile import imread
    except ImportError as exc:
        raise ImportError("Reading TIFF volumes requires the 'tifffile' package.") from exc

    volume = np.asarray(imread(path), dtype=np.float32)
    if volume.ndim == 2:
        volume = volume[np.newaxis, ...]
    if volume.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D TIFF volume, got shape {volume.shape} for {path}")
    return volume


def write_tiff_volume(path: str | Path, volume: np.ndarray, dtype: Any | None = None) -> Path:
    try:
        from tifffile import imwrite
    except ImportError as exc:
        raise ImportError("Writing TIFF volumes requires the 'tifffile' package.") from exc

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(volume)
    if dtype is not None:
        data = data.astype(dtype)
    imwrite(path, data)
    return path


def percentile_normalize(img: np.ndarray, pmin: float = 1.0, pmax: float = 99.8) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)
    lo = np.percentile(img, pmin)
    hi = np.percentile(img, pmax)
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    img = np.clip(img, lo, hi)
    return ((img - lo) / (hi - lo)).astype(np.float32)


def center_crop_xy(volume: np.ndarray, crop_size: int | None) -> np.ndarray:
    if crop_size is None or crop_size <= 0:
        return volume
    z, height, width = volume.shape
    crop = min(int(crop_size), height, width)
    y0 = (height - crop) // 2
    x0 = (width - crop) // 2
    return volume[:, y0 : y0 + crop, x0 : x0 + crop]


def limit_z(volume: np.ndarray, max_z: int | None) -> np.ndarray:
    if max_z is None or max_z <= 0 or volume.shape[0] <= max_z:
        return volume
    z0 = (volume.shape[0] - int(max_z)) // 2
    return volume[z0 : z0 + int(max_z)]


def prepare_volume(
    volume: np.ndarray,
    normalize: bool = True,
    crop_size: int | None = None,
    max_z: int | None = None,
) -> np.ndarray:
    volume = np.asarray(volume, dtype=np.float32)
    if normalize:
        volume = percentile_normalize(volume)
    volume = limit_z(volume, max_z=max_z)
    volume = center_crop_xy(volume, crop_size=crop_size)
    return np.asarray(volume, dtype=np.float32)


def relative_output_path(
    source_path: str | Path,
    output_root: str | Path,
    input_root: str | Path | None = None,
    suffix: str = "",
) -> Path:
    source_path = Path(source_path)
    output_root = Path(output_root)

    if input_root is not None:
        try:
            rel = source_path.resolve().relative_to(Path(input_root).resolve())
        except ValueError:
            rel = Path(source_path.name)
    else:
        rel = Path(source_path.name)

    filename = f"{source_path.stem}{suffix}" if suffix else source_path.name
    return output_root / rel.parent / filename


def strip_suffix(name: str, suffix: str) -> str:
    return name[: -len(suffix)] if suffix and name.endswith(suffix) else Path(name).stem


def write_manifest(paths: Iterable[str | Path], path: str | Path, column: str = "path") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=[column])
        writer.writeheader()
        for item in paths:
            writer.writerow({column: str(item)})
    return path
