# MorphoNuc3D Final Project Pipeline

This folder is a self-contained, cleaned-up workflow for the full MorphoNuc3D
analysis:

1. Read Zeiss CZI microscopy volumes.
2. Denoise nuclei channels with Noise2Void.
3. Segment nuclei with Cellpose.
4. Convert segmentation masks to meshes and point clouds.
5. Train a DGCNN point-cloud autoencoder.
6. Run UMAP and optional embedding-based classification.

The original repository files under `scripts/`, `model/`, `notebooks/`, and
`configs/` are not modified by this package.

## Layout

```text
project/final_project/
  configs/
    example_pipeline.json
    labels_template.csv
  notebooks/
    example_workflow.ipynb
  scripts/
    run_pipeline.py
  src/morphonuc3d_pipeline/
    io.py
    denoise.py
    cellpose_segmentation.py
    mesh_pointcloud.py
    dgcnn.py
    pointcloud_core.py
    train_autoencoder.py
    analysis.py
    pipeline.py
```

## Quick Start

From this folder:

```bash
python scripts/run_pipeline.py --config configs/example_pipeline.json --stages read
```

Edit `configs/example_pipeline.json` for your data paths, trained model paths,
voxel size, and output directory. Then run more stages:

```bash
python scripts/run_pipeline.py --config configs/example_pipeline.json \
  --stages read denoise cellpose geometry train_ae analysis
```

For notebook use, open `notebooks/example_workflow.ipynb`.

## Expected Inputs

- Raw microscopy input: `.czi`
- Optional manual annotation masks for Cellpose fine-tuning: `*_anno.tif`
- Optional labels for classification: CSV with `id,label` columns

The default CZI layout in the example config follows the current project
convention:

```json
[0, 0, "channel", 0, "z", "y", "x", 0]
```

Change `data.channel` if your nuclei channel differs.

## Outputs

The pipeline keeps derived files under `outputs.root` from the config:

```text
outputs/final_project_demo/
  manifests/czi_files.csv
  denoised/*_n2v_3d.tif
  segmentation/*_seg.tif
  geometry/
    meshes/
    point_clouds/
    pointcloud_metadata.csv
  datasets/point_clouds.npz
  dgcnn_autoencoder/
    model.pt
    latents.npz
    training_history.csv
  analysis/
    embedding.csv
    umap.png
    classifier_metrics.json
```

## Dependencies

See `requirements.txt`. Heavy packages such as `n2v`, `cellpose`, `torch`, and
`umap-learn` are imported only by the stages that need them.
