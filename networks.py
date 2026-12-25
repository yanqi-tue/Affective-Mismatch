"""Window classifiers and segment-level early stopping (Sections 2.7–2.8)."""

__author__ = "Yanqi Wu"

from copy import deepcopy

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from torch import nn
from torch.utils.data import DataLoader


def validation_split(train_ids, positive_ids, seed, fraction=0.20):
    """Reserve whole dyads, stratified by the presence of at least one AM episode."""
    ids = np.asarray(list(dict.fromkeys(train_ids)))
    has_am = [dyad in positive_ids for dyad in ids]
    n_validation = round(fraction * len(ids))
    split = StratifiedShuffleSplit(n_splits=1, test_size=n_validation, random_state=seed)
    fit, val = next(split.split(ids, has_am))
    return ids[fit].tolist(), ids[val].tolist()


def _standardize(x, fit_windows):
    """Use only the fitting windows to estimate the location and scale of each channel."""
    x = np.asarray(x, dtype=np.float32)
    if x.shape != (len(fit_windows), 10, 30):
        raise ValueError("Expected windows of shape (n_windows, 10, 30).")
    z = np.zeros_like(x)
    for channel in range(10):
        values = x[:, channel, :]
        valid = np.isfinite(values)
        reference = values[fit_windows[:, None] & valid]
        mean = reference.mean() if reference.size else 0.0
        scale = max(reference.std(), 1e-8) if reference.size else 1.0
        z[:, channel, :][valid] = (values[valid] - mean) / scale
    return torch.from_numpy(z)


def _cnn(widths):
    layers = []
    previous = 10
    for block, width in enumerate(widths):
        layers.extend([
            nn.Conv1d(previous, width, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(width),
            nn.ReLU(),
        ])
        if block < 2:
            layers.append(nn.MaxPool1d(2, stride=2))
        previous = width
    return nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                         nn.Dropout(0.30), nn.Linear(previous, 1))


def _mlp(n_descriptors):
    return nn.Sequential(
        nn.BatchNorm1d(n_descriptors), nn.Linear(n_descriptors, 16),
        nn.ReLU(), nn.Dropout(0.30), nn.Linear(16, 1),
    )


class _Joint(nn.Module):
    """Learn a convex combination of the two logits with equal initial weights."""

    def __init__(self, temperature):
        super().__init__()
        self.hrv = _cnn((32, 64, 128))
        self.coupling = _mlp(20)
        self.theta = nn.Parameter(torch.zeros(2))
        self.temperature = temperature

    def weights(self):
        return torch.softmax(self.theta / self.temperature, dim=0)

    def forward(self, hrv, descriptors):
        h = self.hrv(hrv)
        c = self.coupling(descriptors)
        a, b = self.weights()
        return torch.cat((a * h + b * c, h, c), dim=1)


def _model_and_inputs(name, hrv, coupling, fit_windows, temperature):
    if name == "cnn_hrv":
        return _cnn((32, 64, 128)), (_standardize(hrv, fit_windows),)

    x = _standardize(coupling, fit_windows)
    level = x.mean(dim=2)
    if name in ("cnn_coupling", "cnn_flat"):
        if name == "cnn_flat":
            # Remove within-window variation in all three partitions.
            x = level.unsqueeze(2).expand_as(x).contiguous()
        return _cnn((16, 32, 64)), (x,)
    if name == "mlp_mean":
        return _mlp(10), (level,)

    descriptors = torch.cat((level, x.std(dim=2, unbiased=False)), dim=1)
    if name == "mlp":
        return _mlp(20), (descriptors,)
    if name == "joint":
        return _Joint(temperature), (_standardize(hrv, fit_windows), descriptors)
    raise ValueError(f"Unknown network: {name}")


def fit_predict(model_name, hrv, coupling, segment, y, part, seed, temperature=1.0):
    """Train a network for one outer fold and return test segment probabilities.

    hrv and coupling are free-play standardized, interpolated 10 × 30 windows.
    Unavailable channels contain NaN. Each entry in segment indexes a row of y
    and part. The caller assigns whole dyads to 'fit', 'val' and 'test'.
    Scores follow the order of the test rows in y. For the joint network the
    diagnostic output also includes separate scores for both branches.
    """
    segment = np.asarray(segment, dtype=int)
    y = np.asarray(y)
    part = np.asarray(part)
    if y.ndim != 1 or y.shape != part.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Provide one binary label and partition per segment.")
    if set(part) != {"fit", "val", "test"} or temperature <= 0:
        raise ValueError("Three nonempty partitions and a positive temperature are required.")
    if not np.array_equal(np.unique(segment), np.arange(len(y))):
        raise ValueError("Each segment must have at least one window.")
    for split in ("fit", "val"):
        if np.unique(y[part == split]).size != 2:
            raise ValueError(f"Both classes are needed in the {split} partition.")

    counts = np.bincount(segment)
    win_weight = torch.tensor(1.0 / counts[segment], dtype=torch.float32)
    target = torch.tensor(y[segment], dtype=torch.float32)
    n0, n1 = np.bincount(y[part == "fit"].astype(int))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n0 / n1, dtype=torch.float32),
                                     reduction="none")
    fit_windows = part[segment] == "fit"
    train_rows = np.flatnonzero(fit_windows)
    # Avoid a one-window batch in the MLP's batch normalization layer.
    batches = DataLoader(train_rows, batch_size=64, shuffle=True,
                         drop_last=len(train_rows) % 64 == 1)

    @torch.no_grad()
    def evaluate(split):
        model.eval()
        index = np.flatnonzero(part[segment] == split)
        logits = model(*(x[index] for x in inputs))
        scores = np.zeros((len(y), logits.shape[1]))
        np.add.at(scores, segment[index], logits.sigmoid().numpy())
        scores /= counts[:, None]
        return scores[part == split], logits.numpy()

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        model, inputs = _model_and_inputs(model_name, hrv, coupling, fit_windows, temperature)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=0.0001)
        best = (-np.inf, -np.inf)
        for epoch in range(1, 41):
            model.train()
            for idx in batches:
                logits = model(*(x[idx] for x in inputs))
                losses = criterion(logits, target[idx, None].expand_as(logits))
                weights = win_weight[idx]
                branch_loss = (losses * weights[:, None]).sum(dim=0) / weights.sum()
                loss = branch_loss[0]
                if model_name == "joint":
                    loss = loss + 0.5 * (branch_loss[1] + branch_loss[2])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            val_scores, _ = evaluate("val")
            truth = y[part == "val"]
            metrics = (average_precision_score(truth, val_scores[:, 0]),
                       roc_auc_score(truth, val_scores[:, 0]))
            # The first column holds the combined score for the joint model.
            if metrics > best:
                best, selected_epoch = metrics, epoch
                checkpoint = deepcopy(model.state_dict())
            elif epoch - selected_epoch >= 6:
                break

    model.load_state_dict(checkpoint)
    test, logits = evaluate("test")
    details = {"epoch": selected_epoch, "validation_ap": best[0], "validation_auc": best[1]}
    if model_name == "joint":
        fit, _ = evaluate("fit")
        val, _ = evaluate("val")
        for j, branch in enumerate(("hrv", "coupling"), start=1):
            weight = model.weights()[j - 1].item()
            details[f"weight_{branch}"] = weight
            details[f"scores_{branch}"] = test[:, j]
            details[f"fit_auc_{branch}"] = roc_auc_score(y[part == "fit"], fit[:, j])
            details[f"val_auc_{branch}"] = roc_auc_score(y[part == "val"], val[:, j])
            details[f"logit_sd_{branch}"] = float(logits[:, j].std())
            details[f"weighted_logit_sd_{branch}"] = weight * details[f"logit_sd_{branch}"]
    return test[:, 0], details
