from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .io import (
    discover_czi_files,
    load_czi_volume,
    load_json_config,
    recursive_update,
    relative_output_path,
    write_manifest,
    write_tiff_volume,
)


DEFAULT_STAGE_ORDER = ["read", "denoise", "cellpose", "geometry", "train_ae", "analysis"]


def _as_config(config: str | Path | dict[str, Any]) -> dict[str, Any]:
    return load_json_config(config) if isinstance(config, (str, Path)) else dict(config)


def _output_root(config: dict[str, Any]) -> Path:
    return Path(config.get("outputs", {}).get("root", "outputs/final_project_demo"))


def _discover_data(config: dict[str, Any]) -> list[Path]:
    data_cfg = config.get("data", {})
    return discover_czi_files(
        data_root=data_cfg.get("root", "DATA"),
        glob_pattern=data_cfg.get("glob", "*.czi"),
        skip_stems=data_cfg.get("skip_stems", []),
    )


def run_read_stage(config: dict[str, Any], output_root: Path) -> dict[str, Path]:
    data_cfg = config.get("data", {})
    read_cfg = config.get("read", {})
    czi_paths = _discover_data(config)
    if not czi_paths:
        raise FileNotFoundError(f"No CZI files found under {data_cfg.get('root', 'DATA')}")

    manifest_path = write_manifest(czi_paths, output_root / "manifests" / "czi_files.csv")
    print(f"CZI manifest saved: {manifest_path}")

    if bool(read_cfg.get("export_tiff", False)):
        raw_dir = output_root / "raw"
        suffix = read_cfg.get("raw_suffix", "_raw_nuclei.tif")
        for czi_path in czi_paths:
            out_path = relative_output_path(czi_path, raw_dir, input_root=data_cfg.get("root"), suffix=suffix)
            volume = load_czi_volume(
                czi_path,
                layout=data_cfg.get("layout"),
                channel=int(data_cfg.get("channel", 0)),
            )
            write_tiff_volume(out_path, volume)
            print(f"raw TIFF saved: {out_path}")

    return {"manifest": manifest_path}


def run_denoise_stage(config: dict[str, Any], output_root: Path) -> dict[str, list[Path]]:
    denoise_cfg = config.get("denoise", {})
    if not bool(denoise_cfg.get("enabled", True)):
        print("N2V denoise stage disabled.")
        return {"denoised": []}

    from .denoise import predict_n2v, train_n2v

    data_cfg = config.get("data", {})
    n2v_cfg = recursive_update(
        {
            "data_root": data_cfg.get("root"),
            "glob": data_cfg.get("glob", "*.czi"),
            "skip_stems": data_cfg.get("skip_stems", []),
            "channel": data_cfg.get("channel", 0),
            "layout": data_cfg.get("layout"),
        },
        denoise_cfg,
    )

    czi_paths = _discover_data(config)
    if bool(denoise_cfg.get("train", False)):
        train_n2v(
            config=n2v_cfg,
            image_paths=czi_paths,
            model_dir=denoise_cfg.get("model_dir", "models"),
            model_name=denoise_cfg.get("model_name"),
            val_image_count=int(denoise_cfg.get("val_image_count", 1)),
            crop_size=None if not denoise_cfg.get("train_crop_size", 256) else int(denoise_cfg.get("train_crop_size", 256)),
            max_z=None if not denoise_cfg.get("train_max_z", 32) else int(denoise_cfg.get("train_max_z", 32)),
            patch_size_xy=int(denoise_cfg.get("patch_size", 64)),
            patch_size_z=int(denoise_cfg.get("patch_size_z", 16)),
            batch_size=int(denoise_cfg.get("batch_size", 1)),
            epochs=int(denoise_cfg.get("epochs", 50)),
            steps_per_epoch=int(denoise_cfg.get("steps_per_epoch", 100)),
        )

    outputs = []
    if bool(denoise_cfg.get("predict", True)):
        outputs = predict_n2v(
            config=n2v_cfg,
            image_paths=czi_paths,
            model_dir=denoise_cfg.get("model_dir", "models"),
            model_name=denoise_cfg.get("model_name"),
            model_mode=denoise_cfg.get("model_mode", "3d"),
            output_dir=denoise_cfg.get("output_dir", output_root / "denoised"),
            input_root=data_cfg.get("root"),
            crop_size=denoise_cfg.get("crop_size", 0),
            max_z=denoise_cfg.get("max_z", 0),
            overwrite=bool(denoise_cfg.get("overwrite", False)),
        )
    return {"denoised": outputs}


def run_cellpose_stage(config: dict[str, Any], output_root: Path) -> dict[str, list[Path] | Path | None]:
    cellpose_cfg = config.get("cellpose", {})
    if not bool(cellpose_cfg.get("enabled", True)):
        print("Cellpose stage disabled.")
        return {"model": None, "segmentations": []}

    from .cellpose_segmentation import segment_directory, train_cellpose

    model_path = None
    if bool(cellpose_cfg.get("train", False)):
        model_path = train_cellpose(cellpose_cfg)
        if model_path is not None:
            cellpose_cfg = dict(cellpose_cfg)
            cellpose_cfg["pretrained_model"] = str(model_path)

    outputs = []
    if bool(cellpose_cfg.get("segment", True)):
        image_root = Path(cellpose_cfg.get("image_root", output_root / "denoised"))
        output_dir = Path(cellpose_cfg.get("output_dir", output_root / "segmentation"))
        outputs = segment_directory(
            image_root=image_root,
            output_dir=output_dir,
            config=cellpose_cfg,
            overwrite=bool(cellpose_cfg.get("overwrite", False)),
        )
    return {"model": model_path, "segmentations": outputs}


def run_geometry_stage(config: dict[str, Any], output_root: Path) -> dict[str, Path]:
    geometry_cfg = config.get("geometry", {})
    if not bool(geometry_cfg.get("enabled", True)):
        print("Geometry stage disabled.")
        return {}

    from .mesh_pointcloud import convert_masks_to_geometry

    data_cfg = config.get("data", {})
    dataset_path = Path(geometry_cfg.get("dataset_path", output_root / "datasets" / "point_clouds.npz"))
    result = convert_masks_to_geometry(
        mask_root=geometry_cfg.get("mask_root", output_root / "segmentation"),
        output_dir=geometry_cfg.get("output_dir", output_root / "geometry"),
        dataset_path=dataset_path,
        mask_suffix=geometry_cfg.get("mask_suffix", "_seg.tif"),
        voxel_size_um=geometry_cfg.get("voxel_size_um", data_cfg.get("voxel_size_um", [1.0, 1.0, 1.0])),
        n_points=int(geometry_cfg.get("n_points", 1024)),
        min_voxels=int(geometry_cfg.get("min_voxels", 100)),
        smooth=bool(geometry_cfg.get("smooth", False)),
        smooth_sigma_um=float(geometry_cfg.get("smooth_sigma_um", 0.1)),
        save_mesh=bool(geometry_cfg.get("save_mesh", True)),
        save_pointcloud=bool(geometry_cfg.get("save_pointcloud", True)),
        center_points=bool(geometry_cfg.get("center_points", True)),
    )
    return result


def run_autoencoder_stage(config: dict[str, Any], output_root: Path) -> dict[str, Path]:
    ae_cfg = dict(config.get("autoencoder", {}))
    if not bool(ae_cfg.get("enabled", True)):
        print("DGCNN autoencoder stage disabled.")
        return {}

    from .train_autoencoder import train_dgcnn_autoencoder

    geometry_cfg = config.get("geometry", {})
    ae_cfg.setdefault("dataset_path", geometry_cfg.get("dataset_path", output_root / "datasets" / "point_clouds.npz"))
    ae_cfg.setdefault("output_dir", output_root / "dgcnn_autoencoder")
    ae_cfg.setdefault("n_points", geometry_cfg.get("n_points", 1024))
    return train_dgcnn_autoencoder(ae_cfg)


def run_analysis_stage(config: dict[str, Any], output_root: Path):
    analysis_cfg = dict(config.get("analysis", {}))
    if not bool(analysis_cfg.get("enabled", True)):
        print("Analysis stage disabled.")
        return {}

    from .analysis import run_analysis

    analysis_cfg.setdefault("latents_path", output_root / "dgcnn_autoencoder" / "latents.npz")
    analysis_cfg.setdefault("output_dir", output_root / "analysis")
    return run_analysis(analysis_cfg)


def run_pipeline(config: str | Path | dict[str, Any], stages: list[str] | None = None) -> dict[str, Any]:
    config = _as_config(config)
    output_root = _output_root(config)
    output_root.mkdir(parents=True, exist_ok=True)
    stages = stages or config.get("stages", DEFAULT_STAGE_ORDER)

    results: dict[str, Any] = {}
    for stage in stages:
        print(f"\n=== Stage: {stage} ===")
        if stage == "read":
            results[stage] = run_read_stage(config, output_root)
        elif stage == "denoise":
            results[stage] = run_denoise_stage(config, output_root)
        elif stage == "cellpose":
            results[stage] = run_cellpose_stage(config, output_root)
        elif stage == "geometry":
            results[stage] = run_geometry_stage(config, output_root)
        elif stage == "train_ae":
            results[stage] = run_autoencoder_stage(config, output_root)
        elif stage == "analysis":
            results[stage] = run_analysis_stage(config, output_root)
        else:
            raise ValueError(f"Unknown stage: {stage}")
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the MorphoNuc3D final project pipeline.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--stages", nargs="*", default=None, choices=DEFAULT_STAGE_ORDER)
    args = parser.parse_args(argv)
    run_pipeline(args.config, stages=args.stages)


if __name__ == "__main__":
    main()
