from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np


def load_latents(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    latents = np.asarray(data["latents"], dtype=np.float32)
    ids = np.asarray(data["ids"]).astype(str) if "ids" in data else np.asarray([str(i) for i in range(len(latents))])
    return latents, ids


def compute_umap(
    latents: np.ndarray,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    random_state: int = 42,
) -> np.ndarray:
    latents = np.asarray(latents, dtype=np.float32)
    if len(latents) < 3:
        padded = np.zeros((len(latents), 2), dtype=np.float32)
        padded[:, : min(2, latents.shape[1])] = latents[:, : min(2, latents.shape[1])]
        return padded

    try:
        import umap.umap_ as umap
    except ImportError as exc:
        raise ImportError("UMAP analysis requires the 'umap-learn' package.") from exc

    reducer = umap.UMAP(
        n_components=2,
        n_neighbors=min(int(n_neighbors), len(latents) - 1),
        min_dist=float(min_dist),
        metric="euclidean",
        random_state=int(random_state),
    )
    return reducer.fit_transform(latents)


def read_labels_csv(path: str | Path, id_column: str = "id", label_column: str = "label") -> dict[str, str]:
    labels: dict[str, str] = {}
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if id_column not in reader.fieldnames or label_column not in reader.fieldnames:
            raise ValueError(f"Label CSV must contain columns {id_column!r} and {label_column!r}.")
        for row in reader:
            labels[str(row[id_column])] = str(row[label_column])
    return labels


def write_embedding_csv(
    path: str | Path,
    ids: np.ndarray,
    embedding: np.ndarray,
    labels: list[str | None] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["id", "umap_1", "umap_2"]
    if labels is not None:
        fieldnames.append("label")

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for idx, nucleus_id in enumerate(ids):
            row = {
                "id": str(nucleus_id),
                "umap_1": float(embedding[idx, 0]),
                "umap_2": float(embedding[idx, 1]),
            }
            if labels is not None:
                row["label"] = labels[idx]
            writer.writerow(row)
    return path


def plot_umap(
    embedding: np.ndarray,
    output_path: str | Path,
    labels: list[str | None] | None = None,
    title: str = "DGCNN latent UMAP",
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    if labels is None or all(label is None for label in labels):
        ax.scatter(embedding[:, 0], embedding[:, 1], s=28, alpha=0.85)
    else:
        label_values = np.asarray(labels, dtype=object)
        unique_labels = list(dict.fromkeys(label_values))
        cmap = plt.cm.get_cmap("tab10", max(len(unique_labels), 1))
        for idx, label in enumerate(unique_labels):
            mask = label_values == label
            ax.scatter(embedding[mask, 0], embedding[mask, 1], s=28, alpha=0.85, label=str(label), color=cmap(idx))
        ax.legend(title="label", frameon=False)

    ax.set_title(title)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def train_embedding_classifier(
    latents: np.ndarray,
    ids: np.ndarray,
    label_map: dict[str, str],
    output_dir: str | Path,
    classifier: str = "logistic_regression",
    random_state: int = 42,
) -> dict[str, Any]:
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, classification_report
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
    except ImportError as exc:
        raise ImportError("Classification requires scikit-learn.") from exc

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    matched_idx = [idx for idx, nucleus_id in enumerate(ids) if str(nucleus_id) in label_map]
    if not matched_idx:
        raise ValueError("No latent ids matched labels_csv.")
    x = latents[matched_idx]
    y = np.asarray([label_map[str(ids[idx])] for idx in matched_idx])
    matched_ids = ids[matched_idx]

    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Classification requires at least two label classes.")

    stratify = y if np.all(counts >= 2) and len(y) >= 6 else None
    if stratify is None or len(y) < 6:
        x_train, x_test, y_train, y_test, ids_train, ids_test = x, x, y, y, matched_ids, matched_ids
        split_note = "trained_and_evaluated_on_all_labeled_samples"
    else:
        x_train, x_test, y_train, y_test, ids_train, ids_test = train_test_split(
            x,
            y,
            matched_ids,
            test_size=0.25,
            random_state=int(random_state),
            stratify=stratify,
        )
        split_note = "stratified_75_25_split"

    if classifier != "logistic_regression":
        raise ValueError("Only 'logistic_regression' is currently implemented.")

    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=int(random_state)),
    )
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    predictions_path = output_dir / "classifier_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "label_true", "label_pred"])
        writer.writeheader()
        for nucleus_id, true_label, pred_label in zip(ids_test, y_test, y_pred):
            writer.writerow({"id": nucleus_id, "label_true": true_label, "label_pred": pred_label})

    model_path = output_dir / "classifier.pkl"
    with model_path.open("wb") as handle:
        pickle.dump(model, handle)

    metrics = {
        "classifier": classifier,
        "n_labeled": int(len(y)),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "split": split_note,
        "accuracy": accuracy,
        "classes": classes.tolist(),
        "classification_report": report,
        "model_path": str(model_path),
        "predictions_path": str(predictions_path),
    }
    metrics_path = output_dir / "classifier_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
        handle.write("\n")

    return metrics


def run_analysis(config: dict[str, Any]) -> dict[str, Path | dict[str, Any]]:
    output_dir = Path(config.get("output_dir", "outputs/analysis"))
    output_dir.mkdir(parents=True, exist_ok=True)
    latents, ids = load_latents(config["latents_path"])

    label_map = None
    labels = None
    labels_csv = config.get("labels_csv")
    if labels_csv:
        label_map = read_labels_csv(
            labels_csv,
            id_column=config.get("id_column", "id"),
            label_column=config.get("label_column", "label"),
        )
        labels = [label_map.get(str(nucleus_id)) for nucleus_id in ids]

    embedding = compute_umap(
        latents,
        n_neighbors=int(config.get("n_neighbors", 15)),
        min_dist=float(config.get("min_dist", 0.1)),
        random_state=int(config.get("random_state", 42)),
    )
    embedding_path = write_embedding_csv(output_dir / "embedding.csv", ids=ids, embedding=embedding, labels=labels)
    plot_path = plot_umap(embedding, output_dir / "umap.png", labels=labels)

    results: dict[str, Path | dict[str, Any]] = {"embedding": embedding_path, "plot": plot_path}
    if label_map:
        metrics = train_embedding_classifier(
            latents=latents,
            ids=ids,
            label_map=label_map,
            output_dir=output_dir,
            classifier=config.get("classifier", "logistic_regression"),
            random_state=int(config.get("random_state", 42)),
        )
        results["classifier_metrics"] = metrics
    print(f"embedding saved: {embedding_path}")
    print(f"UMAP plot saved : {plot_path}")
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run UMAP and optional classification on DGCNN latents.")
    parser.add_argument("--latents", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--labels-csv", default=None)
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--label-column", default="label")
    args = parser.parse_args(argv)
    run_analysis(
        {
            "latents_path": args.latents,
            "output_dir": args.output_dir,
            "labels_csv": args.labels_csv,
            "id_column": args.id_column,
            "label_column": args.label_column,
        }
    )


if __name__ == "__main__":
    main()
