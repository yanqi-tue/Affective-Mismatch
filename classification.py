"""Grouped validation, elastic nets and model comparisons (§§2.7–2.9)."""

__author__ = "Yanqi Wu"

from itertools import product

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from segments import COUPLING, INDIVIDUAL, TASKS

SEEDS = (42, 43, 44, 45, 46)
GRID = tuple(product((0.01, 0.03, 0.1, 0.3, 1.0), (0.25, 0.50, 0.75)))
LINEAR = ("coupling", "level", "fluctuation", "shuffled", "context", "combined")
NETWORKS = ("mlp", "mlp_mean", "cnn_coupling", "cnn_flat", "cnn_hrv", "joint")


def grouped_folds(dyads, n, seed):
    """Shuffle unique dyads once. Each contributes to exactly one test fold."""
    ids = np.unique(dyads)
    if len(ids) < n:
        raise ValueError(f"At least {n} dyads are required.")
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    for held_out in np.array_split(ids, n):
        yield ids[~np.isin(ids, held_out)], held_out


def shuffle_windows(groups, segment, seed):
    """Exchange entire segments within a dyad, cycling shorter donor sequences."""
    rng = np.random.default_rng(seed + 7919)
    donor = np.arange(len(groups))
    for dyad in pd.unique(groups):
        order = rng.permutation(np.flatnonzero(groups == dyad))
        donor[order] = np.roll(order, -1)
    sizes = np.bincount(segment)
    starts = sizes.cumsum() - sizes
    offset = np.arange(len(segment)) - starts[segment]
    src = donor[segment]
    return starts[src] + offset % sizes[src]


def fit_elastic_net(x, y, weight, C, ratio):
    """Minimize the weighted logistic loss plus an elastic-net penalty.

    Positive and negative coefficient parts allow a smooth, bound-constrained
    fit. The intercept is free. The likelihood is a sum over training windows.
    """
    if np.unique(y).size != 2:
        raise ValueError("Both classes are required for fitting.")
    p = x.shape[1]

    def objective(params):
        pos, neg = params[:p], params[p:2*p]
        beta = pos - neg
        z = x @ beta + params[-1]
        loss = weight @ (np.logaddexp(0.0, z) - y * z)
        loss += (ratio * (pos + neg).sum() + (1 - ratio) * (beta @ beta) / 2) / C
        residual = weight * (expit(z) - y)
        gradient = x.T @ residual + (1 - ratio) * beta / C
        return loss, np.r_[ratio / C + gradient, ratio / C - gradient, residual.sum()]

    # For sufficiently strong shrinkage the optimum is the intercept alone.
    prevalence = np.average(y, weights=weight)
    if np.max(np.abs(x.T @ (weight * (prevalence - y)))) <= ratio / C:
        return np.zeros(p), 0.0 if abs(prevalence - 0.5) < 1e-14 else logit(prevalence)
    bounds = [(0, None)] * (2*p) + [(None, None)]
    start = np.r_[np.zeros(2*p), logit(prevalence)]
    fit = minimize(objective, start, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"ftol": 1e-14, "gtol": 1e-7, "maxiter": 2000, "maxls": 50})
    if not fit.success:
        fit = minimize(objective, fit.x, jac=True, method="SLSQP", bounds=bounds,
                       options={"ftol": 1e-11, "maxiter": 1000})
    if not fit.success:
        raise RuntimeError(f"Elastic net did not converge: {fit.message}")
    return fit.x[:p] - fit.x[p:2*p], fit.x[-1]


def segment_probabilities(features, segment, y, train, test, grid):
    """Fit preprocessing on training windows and average probabilities by segment."""
    a, b = train[segment], test[segment]
    impute = SimpleImputer(strategy="median", keep_empty_features=True)
    scale = StandardScaler()
    x = scale.fit_transform(impute.fit_transform(features[a]))
    x_test = scale.transform(impute.transform(features[b]))
    target = y[segment[a]]
    # Each segment first contributes one unit. Each class then gets half the mass.
    weights = 1.0 / np.bincount(segment)[segment[a]]
    class_total = np.bincount(target, weights=weights, minlength=2)
    weights *= len(target) / (2 * class_total[target])
    counts = np.bincount(segment[b], minlength=len(y))[test]
    estimates = []
    for C, ratio in grid:
        beta, intercept = fit_elastic_net(x, target, weights, C, ratio)
        prob = expit(x_test @ beta + intercept)
        sums = np.bincount(segment[b], weights=prob, minlength=len(y))
        estimates.append((sums[test] / counts, beta))
    return estimates


def thresholds(y, scores):
    """Fit the two operating points to inner validation scores only."""
    fpr, tpr, cut = roc_curve(y, scores)
    negatives = np.sort(scores[y == 0])[::-1]
    # The decision rule is score >= threshold. Respect ties at the boundary.
    lower_bound = negatives[len(negatives) // 10]
    return {"youden": cut[np.argmax(tpr - fpr)], "spec90": np.nextafter(lower_bound, np.inf)}


def recalibrate(y, inner, test):
    """Unweighted logistic recalibration at segment level."""
    x = logit(np.clip(inner, 1e-12, 1 - 1e-12))
    model = LogisticRegression(penalty=None, tol=1e-10, max_iter=1000).fit(x[:, None], y)
    a, b = model.intercept_[0], model.coef_[0, 0]
    return expit(a + b * logit(np.clip(test, 1e-12, 1 - 1e-12))), a, b


class Classification:
    """One binary task. Segment IDs are local to the task, with one or more windows each."""

    def __init__(self, study, expressive):
        self.study = study
        use = study.meta.state.ne("Free-play")
        if expressive:
            use &= study.meta.state.ne("Neu-Neu")
        self.meta = study.meta.loc[use].reset_index(drop=True)
        self.groups = self.meta.dyad.to_numpy()
        self.y = self.meta.state.eq("AM").to_numpy(int)
        self.window_mask = use.to_numpy()[study.window_segment]
        segment_ids = study.window_segment[self.window_mask]
        self.segment = np.unique(segment_ids, return_inverse=True)[1]
        context = np.column_stack([self.meta.task.eq(TASKS[i]).to_numpy(float)
                                   for i in (1, 2, 3)] + [self.meta.elapsed_min.to_numpy(float)])
        self.context = context[self.segment]

    def designs(self, fit_ids, permutation):
        windows = self.study.standardized(fit_ids)[self.window_mask]
        coupling = windows[:, len(INDIVIDUAL):]
        level, fluctuation = coupling.mean(2), coupling.std(2)
        both = np.column_stack((level, fluctuation))
        return {"coupling": both, "level": level, "fluctuation": fluctuation,
                "shuffled": both[permutation], "context": self.context,
                "combined": np.column_stack((both, self.context))}

    def tune(self, train_ids, seed, permutation, models):
        """Pool the three inner test folds before computing each candidate's AUC."""
        inner = {name: np.full((len(GRID), len(self.y)), np.nan) for name in models}
        for fit_ids, val_ids in grouped_folds(train_ids, 3, seed):
            fit = np.isin(self.groups, fit_ids)
            val = np.isin(self.groups, val_ids)
            matrices = self.designs(fit_ids, permutation)
            for name in models:
                estimates = segment_probabilities(matrices[name], self.segment, self.y, fit, val, GRID)
                inner[name][:, val] = np.stack([score for score, _ in estimates])

        train = np.isin(self.groups, train_ids)
        selected = {}
        for name in models:
            scores = inner[name][:, train]
            aucs = [roc_auc_score(self.y[train], score) for score in scores]
            # Resolve exact AUC ties deterministically.
            k = min(range(len(GRID)), key=lambda i: (-aucs[i], abs(GRID[i][0] - 0.1),
                                                     abs(GRID[i][1] - 0.5), i))
            selected[name] = GRID[k], scores[k], aucs[k]
        return selected

    def neural_fold(self, train, test, seed, fraction):
        from networks import validation_split, fit_predict

        fit_ids, val_ids = validation_split(self.groups[train], set(self.groups[train & (self.y == 1)]),
                                           seed, fraction)
        part = np.where(test, "test", np.where(np.isin(self.groups, val_ids), "val", "fit"))
        windows = self.study.standardized(fit_ids)[self.window_mask]
        for name in NETWORKS:
            scores, info = fit_predict(name, windows[:, :10], windows[:, 10:],
                                       self.segment, self.y, part, seed)
            yield name, scores, info

    def predict(self, outer_folds, include_networks=True, fraction=0.20):
        """Collect one held-out probability per segment per repetition."""
        shape = (len(outer_folds), len(self.meta))
        models = LINEAR
        names = (*models, "recalibrated")
        if include_networks:
            names += (*NETWORKS, "joint_hrv", "joint_coupling", "separate")
        predictions = {name: np.full(shape, np.nan) for name in names}
        decisions = {key: np.zeros(shape, bool) for key in ("youden", "spec90")}
        details = []
        for rep, (seed, folds) in enumerate(outer_folds):
            permutation = shuffle_windows(self.groups, self.segment, seed)
            for k, (train_ids, test_ids) in enumerate(folds):
                train, test = np.isin(self.groups, train_ids), np.isin(self.groups, test_ids)
                if not test.any() or not (train ^ test).all():
                    raise ValueError("Check dyad assignments for this task.")
                chosen = self.tune(train_ids, seed, permutation, models)
                matrices = self.designs(train_ids, permutation)
                record = dict(repetition=rep + 1, fold=k + 1, test_n=test.sum(), test_am=self.y[test].sum())
                for name in models:
                    pair, inner, auc = chosen[name]
                    (score, beta), = segment_probabilities(matrices[name], self.segment, self.y,
                                                          train, test, [pair])
                    predictions[name][rep, test] = score
                    row = dict(**record, model=name, C=pair[0], l1_ratio=pair[1], inner_auc=auc)
                    if name == "coupling":
                        for channel, coefficient in zip(COUPLING, beta[len(COUPLING):]):
                            row[f"{channel}_sd"] = coefficient
                        for rule, cut in thresholds(self.y[train], inner).items():
                            decisions[rule][rep, test] = score >= cut
                            row[rule] = cut
                        calibrated, a, b = recalibrate(self.y[train], inner, score)
                        predictions["recalibrated"][rep, test] = calibrated
                        row.update(calibration_intercept=a, calibration_slope=b)
                    details.append(row)
                if include_networks:
                    for name, score, info in self.neural_fold(train, test, seed * 1000 + k, fraction):
                        predictions[name][rep, test] = score
                        if name == "joint":
                            for branch in ("hrv", "coupling"):
                                predictions[f"joint_{branch}"][rep, test] = info.pop(f"scores_{branch}")
                        details.append(dict(**record, model=name, **info))
                    both = np.stack([predictions[name][rep, test] for name in ("cnn_hrv", "coupling")])
                    predictions["separate"][rep, test] = expit(logit(np.clip(both, 1e-6, 1 - 1e-6)).mean(0))
        if not all(np.isfinite(scores).all() for scores in predictions.values()):
            raise RuntimeError("Incomplete held-out predictions.")
        return predictions, decisions, pd.DataFrame(details)


def shared_splits(study):
    """Both tasks and all models use exactly the same outer test families."""
    dyads = study.meta.loc[study.meta.state != "Free-play", "dyad"].unique()
    return [(seed, list(grouped_folds(dyads, 5, seed))) for seed in SEEDS]
