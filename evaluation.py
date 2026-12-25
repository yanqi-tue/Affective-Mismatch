"""Out-of-fold performance and paired dyad bootstrap inference (Section 2.9)."""

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from statsmodels.stats.multitest import multipletests

__author__ = "Yanqi Wu"

TABLE_5 = (("coupling", "level"), ("fluctuation", "level"),
           ("coupling", "fluctuation"), ("coupling", "shuffled"))
OTHER_PAIRS = (("combined", "context"), ("combined", "coupling"), ("coupling", "context"),
               ("recalibrated", "coupling"), ("mlp", "mlp_mean"), ("cnn_flat", "cnn_coupling"),
               ("joint", "joint_coupling"), ("joint", "joint_hrv"), ("coupling", "joint"),
               ("coupling", "cnn_hrv"), ("separate", "coupling"))


def _weights(n, n_boot, seed):
    """Row zero is the original cohort. Other rows count copies of each sampled dyad."""
    ids = np.random.default_rng(seed).integers(n, size=(n_boot, n))
    return np.vstack([np.ones(n), *(np.bincount(row, minlength=n) for row in ids)])


def _ratio(num, den):
    return np.divide(num, den, out=np.full_like(num, np.nan, dtype=float), where=den > 0)


def _summary(**metrics):
    row = {}
    for key, values in metrics.items():
        row[key] = values[0]
        boot = values[1:][np.isfinite(values[1:])]
        bounds = np.quantile(boot, [0.025, 0.975]) if len(boot) else (np.nan, np.nan)
        row[key + "_low"], row[key + "_high"] = bounds
    return row


def _ranking(y, score, dyad, weights):
    """Only thresholds at positive scores contribute to AP or pairwise concordance."""
    cuts = np.unique(score[y])
    if not len(cuts) or y.all():
        return {key: np.full(len(weights), np.nan) for key in ("auc", "ap", "lift")}
    # Each dyad supplies counts at all cutoffs. Half credit is given for a tied pair.
    counts = np.zeros((weights.shape[1], len(cuts), 3))
    for d in np.unique(dyad):
        pos = score[(dyad == d) & y]
        neg = np.sort(score[(dyad == d) & ~y])
        counts[d, :, 0] = np.bincount(np.searchsorted(cuts, pos), minlength=len(cuts))
        counts[d, :, 1] = np.searchsorted(neg, cuts, side="left")
        counts[d, :, 2] = np.searchsorted(neg, cuts, side="right")
    positive, below, at_or_below = (weights @ matrix for matrix in counts.transpose(2, 0, 1))
    tp = np.cumsum(positive[:, ::-1], axis=1)[:, ::-1]
    n_pos = tp[:, 0]
    n_neg = weights @ np.bincount(dyad[~y], minlength=weights.shape[1])
    wins = (positive * (below + at_or_below) / 2).sum(axis=1)
    precision = np.nan_to_num(_ratio(tp, tp + n_neg[:, None] - below))
    ap = _ratio((positive * precision).sum(axis=1), n_pos)
    return dict(auc=_ratio(wins, n_pos * n_neg), ap=ap,
                lift=_ratio(ap, _ratio(n_pos, n_pos + n_neg)))


def _paired(results):
    rows = []
    for model, reference in TABLE_5 + OTHER_PAIRS:
        if model not in results or reference not in results:
            continue
        delta = {m: results[model][m] - results[reference][m] for m in ("auc", "ap")}
        row = dict(model=model, reference=reference, **_summary(**delta))
        if (model, reference) in TABLE_5:
            d = delta["auc"][1:]
            d = d[np.isfinite(d)]
            tail = min((d <= 0).sum(), (d >= 0).sum())
            row["p"] = min(1.0, 2 * (tail + 1) / (len(d) + 1)) if len(d) else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    if "p" in table and len(table) >= 4 and table.p.iloc[:4].notna().all():
        table.loc[:3, "p_holm"] = multipletests(table.p.iloc[:4], method="holm")[1]
    return table


def _within_dyad(meta, y, scores, n_boot):
    """For task matching, pool the eligible pairs across tasks within each dyad."""
    models = ("context", "coupling", "combined")
    matrix = np.column_stack([scores[m] for m in models])
    rows = []
    for same_task in (False, True):
        grouping = ["dyad", "task"] if same_task else ["dyad"]
        counts = {}
        for idx in meta.groupby(grouping, observed=True).indices.values():
            positive, negative = matrix[idx[y[idx]]], matrix[idx[~y[idx]]]
            pairs = len(positive) * len(negative)
            if pairs:
                diff = positive[:, None] - negative
                wins = ((diff > 0) + 0.5 * (diff == 0)).sum(axis=(0, 1))
                d = meta["dyad"].iat[idx[0]]
                counts[d] = counts.get(d, np.zeros(4)) + np.r_[wins, pairs]
        if not counts:
            continue
        table = np.stack([counts[d] for d in sorted(counts)])
        # This restricted comparison resamples only dyads with eligible pairs.
        w = _weights(len(table), n_boot, seed=0)
        for method in ("pair", "dyad"):
            totals = w @ (table if method == "pair" else table / table[:, [-1]])
            auc = totals[:, :3] / totals[:, [-1]]
            metrics = dict(zip(models, auc.T))
            metrics["increment"] = metrics["combined"] - metrics["context"]
            rows.append(dict(same_task=same_task, weighting=method, n_dyads=len(table),
                             n_pairs=int(table[:, 3].sum()), **_summary(**metrics)))
    return pd.DataFrame(rows)


def _operating(y, decisions, dyad, weights):
    """Pool folds within each repetition before averaging the five performance estimates."""
    def totals(x):
        counts = np.zeros((weights.shape[1], x.shape[1]))
        np.add.at(counts, dyad, x)
        return weights @ counts

    positive, negative = totals(y[:, None]), totals(~y[:, None])
    rows = []
    for rule, calls in decisions.items():
        tp, fp = totals(calls.T & y[:, None]), totals(calls.T & ~y[:, None])
        rates = dict(sensitivity=_ratio(tp, positive), specificity=1 - _ratio(fp, negative),
                     ppv=_ratio(tp, tp + fp), fp_per_100=_ratio(100 * fp, positive + negative))
        means = {k: _ratio(np.nansum(v, axis=1), np.isfinite(v).sum(axis=1))
                 for k, v in rates.items()}
        rows.append(dict(rule=rule, **_summary(**means)))
    return pd.DataFrame(rows)


def _slopes(x, y, dyad, weights):
    """Fit intercept and slope jointly by weighted logistic regression in small batches."""
    design = np.column_stack([np.ones(len(x)), x])
    slopes = np.full(len(weights), np.nan)
    for start in range(0, len(weights), 96):
        w = weights[start:start + 96, dyad]
        prevalence = (w @ y) / w.sum(axis=1)
        beta = np.zeros((len(w), 2))
        beta[:, 0] = logit(prevalence.clip(1e-10, 1 - 1e-10))
        valid = (prevalence > 0) & (prevalence < 1)
        for _ in range(40):
            prob = expit(beta @ design.T)
            gradient = (w * (y - prob)) @ design
            curvature = (w * prob * (1 - prob)) @ np.column_stack([np.ones(len(x)), x, x*x])
            hessian = curvature[:, [[0, 1], [1, 2]]]
            valid &= np.linalg.det(hessian) > 1e-10
            if not valid.any():
                break
            step = np.linalg.solve(hessian[valid], gradient[valid, :, None])[:, :, 0]
            beta[valid] += np.clip(step, -5, 5)
            done = np.flatnonzero(valid)[np.abs(step).max(axis=1) < 1e-8]
            slopes[start + done] = beta[done, 1]
            valid[done] = False
    return slopes


def _calibration(y, scores, dyad, weights):
    rows, bins, curves = [], [], []
    for model in ("coupling", "recalibrated"):
        p = scores[model]
        x = logit(np.clip(p, 1e-12, 1 - 1e-12))
        citl = brentq(lambda a: expit(x + a).mean() - y.mean(), -60, 60)
        slope = _slopes(x, y, dyad, weights)
        rows.append(dict(model=model, mean_score=p.mean(), prevalence=y.mean(), citl=citl,
                         brier=np.mean((p - y)**2), auc=roc_auc_score(y, p),
                         ap=average_precision_score(y, p), **_summary(slope=slope)))
        precision, recall, thresholds = precision_recall_curve(y, p)
        curves.append(pd.DataFrame(dict(model=model, precision=precision, recall=recall,
                                        threshold=np.r_[thresholds, np.nan])))
        labels = pd.qcut(p, 5, labels=False, duplicates="drop") if np.ptp(p) else np.zeros(len(y))
        for b in np.unique(labels):
            mask = labels == b
            w = weights[:, dyad[mask]]
            observed = _ratio(w @ y[mask], w.sum(axis=1))
            bins.append(dict(model=model, quintile=int(b + 1), n=mask.sum(),
                             predicted=p[mask].mean(), **_summary(observed=observed)))
    return pd.DataFrame(rows), pd.DataFrame(bins), pd.concat(curves, ignore_index=True)


def evaluate(meta, predictions, decisions, n_boot=2000, seed=42) -> dict[str, pd.DataFrame]:
    """Evaluate one task at a time. Arrays contain five rows of held-out segment results."""
    if meta[["state", "task", "dyad"]].isna().any().any() or meta.state.eq("Free-play").any():
        raise ValueError("Evaluation requires labeled segments from the structured tasks.")
    y = meta.state.eq("AM").to_numpy(dtype=bool)
    if y.all() or not y.any() or n_boot < 1:
        raise ValueError("Both classes and a positive bootstrap count are required.")
    required = {"coupling", "context", "combined", "recalibrated", "level", "fluctuation", "shuffled"}
    if not required.issubset(predictions) or not {"youden", "spec90"}.issubset(decisions):
        raise ValueError("Missing a primary model or threshold rule.")
    for name, a in predictions.items():
        if a.shape != (5, len(y)) or not ((a >= 0) & (a <= 1)).all():
            raise ValueError(f"{name} must supply five probabilities per segment.")
    if any(a.shape != (5, len(y)) or a.dtype != bool for a in decisions.values()):
        raise ValueError("Each rule must supply five boolean decisions per segment.")

    dyad, ids = pd.factorize(meta.dyad, sort=False)
    weights = _weights(len(ids), n_boot, seed)
    scores = {model: a.mean(axis=0) for model, a in predictions.items()}
    metrics = {m: _ranking(y, p, dyad, weights) for m, p in scores.items()}
    performance = [dict(model=m, **_summary(**v)) for m, v in metrics.items()]
    repeats = [dict(model=m, repetition=i, auc=roc_auc_score(y, p), ap=average_precision_score(y, p))
               for m, values in predictions.items() for i, p in enumerate(values, 1)]
    by_task = []
    for task, idx in meta.groupby("task", observed=True).indices.items():
        group, labels = pd.factorize(dyad[idx], sort=False)
        stats = _ranking(y[idx], scores["coupling"][idx], group, _weights(len(labels), n_boot, seed))
        by_task.append(dict(task=task, n=len(idx), n_am=y[idx].sum(), **_summary(**stats)))
    calibration, bins, curves = _calibration(y, scores, dyad, weights)
    return {
        "performance": pd.DataFrame(performance), "by_repeat": pd.DataFrame(repeats),
        "paired": _paired(metrics), "within_dyad": _within_dyad(meta, y, scores, n_boot),
        "by_task": pd.DataFrame(by_task), "operating": _operating(y, decisions, dyad, weights),
        "calibration": calibration, "calibration_bins": bins, "pr_curve": curves,
    }
