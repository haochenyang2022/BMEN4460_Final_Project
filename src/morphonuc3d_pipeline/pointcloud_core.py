from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


def ensure_point_cloud_array(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(f"Each point cloud must have shape (N, C>=3), got {points.shape}")
    return points[:, :3]


def resample_point_cloud(points: np.ndarray, n_points: int, rng=None) -> np.ndarray:
    points = ensure_point_cloud_array(points)
    if len(points) == int(n_points):
        return points.astype(np.float32)
    rng = rng or np.random
    replace = len(points) < int(n_points)
    idx = rng.choice(len(points), int(n_points), replace=replace)
    return points[idx].astype(np.float32)


def normalize_point_cloud(points: np.ndarray) -> np.ndarray:
    points = ensure_point_cloud_array(points).copy()
    points -= points.mean(axis=0, keepdims=True)
    scale = np.max(np.linalg.norm(points, axis=1))
    if scale > 1e-8:
        points /= scale
    return points.astype(np.float32)


def to_tensor(x, device=None, dtype=torch.float32):
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    elif not torch.is_tensor(x):
        raise TypeError("Input must be a numpy array or torch tensor.")
    x = x.to(dtype=dtype)
    if x.ndim == 2:
        x = x.unsqueeze(0)
    if x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError("Input must have shape (N, 3) or (B, N, 3).")
    if device is not None:
        x = x.to(device)
    return x


def resolve_device(module=None, device=None):
    if device is None or device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device)


def squeeze_if_single_batch(x):
    return x.squeeze(0) if x.shape[0] == 1 else x


def pairwise_squared_distance(x, y=None):
    if y is None:
        y = x
    x2 = (x ** 2).sum(dim=-1, keepdim=True)
    y2 = (y ** 2).sum(dim=-1).unsqueeze(1)
    xy = torch.bmm(x, y.transpose(1, 2))
    return torch.clamp(x2 + y2 - 2.0 * xy, min=0.0)


def safe_sqrt(x):
    return torch.where(x > 0, torch.sqrt(x), torch.zeros_like(x))


def chamfer_distance(x, y):
    dist2 = pairwise_squared_distance(x, y)
    min_x_to_y = dist2.min(dim=2)[0]
    min_y_to_x = dist2.min(dim=1)[0]
    return (min_x_to_y.mean(dim=1) + min_y_to_x.mean(dim=1)).mean()


def knn_indices(x, k):
    dist2 = pairwise_squared_distance(x)
    _, num_points, _ = dist2.shape
    diag_mask = torch.eye(num_points, device=x.device, dtype=torch.bool).unsqueeze(0)
    dist2 = dist2.masked_fill(diag_mask, float("inf"))
    k = min(int(k), num_points - 1)
    if k < 1:
        raise ValueError("kNN requires at least 2 points.")
    return dist2.topk(k=k, dim=-1, largest=False)[1]


def gather_knn_points(x, idx):
    batch_size, num_points, channels = x.shape
    k = idx.shape[-1]
    idx_expanded = idx.unsqueeze(-1).expand(batch_size, num_points, k, channels)
    x_expanded = x.unsqueeze(1).expand(batch_size, num_points, num_points, channels)
    return torch.gather(x_expanded, dim=2, index=idx_expanded)


def relative_distance_loss(x_true, x_pred, mode="knn", k=16, num_pairs=2048, p=1):
    if x_true.shape != x_pred.shape:
        raise ValueError("x_true and x_pred must have the same shape.")
    batch_size, num_points, _ = x_true.shape
    device = x_true.device

    if mode == "knn":
        idx = knn_indices(x_true, k=k)
        true_neighbors = gather_knn_points(x_true, idx)
        pred_neighbors = gather_knn_points(x_pred, idx)
        d_true = torch.norm(true_neighbors - x_true.unsqueeze(2), dim=-1)
        d_pred = torch.norm(pred_neighbors - x_pred.unsqueeze(2), dim=-1)
    elif mode == "global":
        if num_pairs is None or num_pairs == "all":
            pair_i, pair_j = torch.triu_indices(num_points, num_points, offset=1, device=device)
            d_true = safe_sqrt(pairwise_squared_distance(x_true)[:, pair_i, pair_j])
            d_pred = safe_sqrt(pairwise_squared_distance(x_pred)[:, pair_i, pair_j])
        else:
            num_pairs = int(num_pairs)
            i_idx = torch.randint(0, num_points, (batch_size, num_pairs), device=device)
            j_idx = torch.randint(0, num_points, (batch_size, num_pairs), device=device)
            x_true_i = torch.gather(x_true, 1, i_idx.unsqueeze(-1).expand(-1, -1, 3))
            x_true_j = torch.gather(x_true, 1, j_idx.unsqueeze(-1).expand(-1, -1, 3))
            x_pred_i = torch.gather(x_pred, 1, i_idx.unsqueeze(-1).expand(-1, -1, 3))
            x_pred_j = torch.gather(x_pred, 1, j_idx.unsqueeze(-1).expand(-1, -1, 3))
            d_true = torch.norm(x_true_i - x_true_j, dim=-1)
            d_pred = torch.norm(x_pred_i - x_pred_j, dim=-1)
    else:
        raise ValueError("mode must be 'knn' or 'global'.")

    if int(p) == 1:
        return torch.abs(d_true - d_pred).mean()
    if int(p) == 2:
        return ((d_true - d_pred) ** 2).mean()
    raise ValueError("p must be 1 or 2.")


class MLPDecoder(nn.Module):
    def __init__(self, latent_dim=128, num_points=1024):
        super().__init__()
        self.num_points = int(num_points)
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_points * 3),
        )

    def forward(self, z):
        x = self.net(z)
        return x.view(z.shape[0], self.num_points, 3)


class ReconstructionLoss(nn.Module):
    def __init__(
        self,
        chamfer_weight=1.0,
        relative_weight=0.0,
        relative_mode="knn",
        knn_k=16,
        global_num_pairs=2048,
        relative_p=1,
    ):
        super().__init__()
        self.chamfer_weight = float(chamfer_weight)
        self.relative_weight = float(relative_weight)
        self.relative_mode = relative_mode
        self.knn_k = int(knn_k)
        self.global_num_pairs = global_num_pairs
        self.relative_p = int(relative_p)

    def forward(self, x_true, x_pred):
        zero = x_true.new_zeros(())
        loss_chamfer = zero if self.chamfer_weight == 0 else chamfer_distance(x_true, x_pred)
        loss_relative = (
            zero
            if self.relative_weight == 0
            else relative_distance_loss(
                x_true,
                x_pred,
                mode=self.relative_mode,
                k=self.knn_k,
                num_pairs=self.global_num_pairs,
                p=self.relative_p,
            )
        )
        total = self.chamfer_weight * loss_chamfer + self.relative_weight * loss_relative
        return {"loss": total, "chamfer": loss_chamfer, "relative": loss_relative}


class PointCloudDataset(Dataset):
    def __init__(self, points):
        self.points = to_tensor(points, dtype=torch.float32).cpu().contiguous()

    def __len__(self):
        return self.points.shape[0]

    def __getitem__(self, index):
        return self.points[index]


def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    totals = {"loss": 0.0, "chamfer": 0.0, "relative": 0.0}
    n_batches = 0
    for batch in dataloader:
        x = to_tensor(batch, device=device)
        optimizer.zero_grad()
        x_recon, _ = model(x)
        losses = criterion(x, x_recon)
        losses["loss"].backward()
        optimizer.step()
        for key in totals:
            totals[key] += float(losses[key].item())
        n_batches += 1
    return {key: value / max(n_batches, 1) for key, value in totals.items()}


class BasePointCloudAutoEncoder(nn.Module):
    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder(z)
        return x_recon, z

    def train_model(
        self,
        points,
        epochs=50,
        batch_size=8,
        lr=1e-3,
        device=None,
        shuffle=True,
        num_workers=0,
        weight_decay=0.0,
        chamfer_weight=1.0,
        relative_weight=0.0,
        relative_mode="knn",
        knn_k=16,
        global_num_pairs=2048,
        relative_p=1,
        verbose=True,
    ):
        dataset = PointCloudDataset(points)
        input_num_points = dataset.points.shape[1]
        if input_num_points != self.num_points:
            raise ValueError(
                f"Input point clouds have {input_num_points} points, "
                f"but model expects {self.num_points}."
            )

        device = resolve_device(self, device)
        self.to(device)
        dataloader = DataLoader(
            dataset,
            batch_size=int(batch_size),
            shuffle=bool(shuffle),
            num_workers=int(num_workers),
            pin_memory=device.type == "cuda",
        )
        optimizer = torch.optim.Adam(self.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        criterion = ReconstructionLoss(
            chamfer_weight=chamfer_weight,
            relative_weight=relative_weight,
            relative_mode=relative_mode,
            knn_k=min(int(knn_k), input_num_points - 1),
            global_num_pairs=global_num_pairs,
            relative_p=relative_p,
        )
        history = {"epoch": [], "loss": [], "chamfer": [], "relative": []}
        for epoch_idx in range(int(epochs)):
            metrics = train_one_epoch(self, dataloader, optimizer, criterion, device=device)
            history["epoch"].append(epoch_idx + 1)
            for key in ["loss", "chamfer", "relative"]:
                history[key].append(metrics[key])
            if verbose:
                print(
                    f"Epoch {epoch_idx + 1:03d}/{int(epochs):03d} | "
                    f"loss={metrics['loss']:.6f} | "
                    f"chamfer={metrics['chamfer']:.6f} | "
                    f"relative={metrics['relative']:.6f}"
                )
        self.training_history = history
        return history

    @torch.no_grad()
    def encode(self, x, device=None):
        self.eval()
        device = resolve_device(self, device)
        x = to_tensor(x, device=device)
        z = self.encoder(x)
        return squeeze_if_single_batch(z).cpu().numpy()

    @torch.no_grad()
    def reconstruct(self, x, device=None):
        self.eval()
        device = resolve_device(self, device)
        x = to_tensor(x, device=device)
        x_recon, z = self(x)
        return squeeze_if_single_batch(x_recon).cpu().numpy(), squeeze_if_single_batch(z).cpu().numpy()
