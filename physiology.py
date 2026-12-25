"""Segment-level physiological comparisons (Section 2.6)."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.stats.multitest import multipletests

from signals import COUPLING, HRV

__author__ = "Yanqi Wu"

COMPARATORS = ("Neu-Neu", "Positive-Dominant", "Negative-Dominant")
STATES = ("Free-play", *COMPARATORS, "AM")
INDIVIDUAL = tuple(f"{role}_{index}" for role in ("child", "parent") for index in HRV)
EXPRESSIVE_PLV = ("PLV_HFnu_sd", "PLV_RMSSD_sd", "PLV_logHF_sd")
ADJUSTMENTS = ("task_order", "task_elapsed_min", "duration_s", "rr_child", "rr_parent")


def _adjust(table, family):
    """Keep the original family size even if a contrast cannot be estimated."""
    def bh(p):
        adjusted = multipletests(p.fillna(1.0), method="fdr_bh")[1]
        return np.where(p.notna(), adjusted, np.nan)

    table["q"] = table.groupby(family)["p"].transform(bh)
    return table


def paired_comparisons(segments):
    """Average within dyad and state first, then give each paired dyad one vote."""
    rows = []
    means = segments.groupby(["dyad", "state"], observed=True).mean(numeric_only=True)
    for channel in (*INDIVIDUAL, *COUPLING):
        for statistic in ("mean", "sd"):
            values = means[f"{channel}_{statistic}"].unstack().reindex(columns=STATES)
            for reference, state in combinations(STATES, 2):
                difference = (values[state] - values[reference]).dropna()
                n = len(difference)
                delta = difference.mean()
                radius = stats.t.ppf(0.975, n - 1) * difference.sem() if n > 1 else np.nan
                p = np.nan
                if n >= 10 and difference.ne(0).any():
                    p = stats.wilcoxon(difference, alternative="two-sided").pvalue
                rows.append(dict(channel=channel, statistic=statistic, state=state,
                                 reference=reference, n_dyads=n, difference=delta,
                                 low=delta - radius, high=delta + radius, p=p))
    return _adjust(pd.DataFrame(rows), ["channel", "statistic"])


def _moments(values, cluster, draws):
    """For each bootstrap sample, recover counts, means and within-group sums of squares."""
    # Each row of draws selects dyads with replacement. All segments travel together.
    # Summing the three moments avoids copying segment rows for every draw.
    valid = np.isfinite(values)
    x = np.where(valid, values, 0.0)
    totals = []
    for term in (valid, x, x**2):
        by_dyad = np.bincount(cluster, weights=term, minlength=draws.shape[1])
        totals.append(np.r_[by_dyad.sum(), by_dyad[draws].sum(axis=1)])
    n, total, squares = totals
    mean = np.divide(total, n, out=np.full_like(total, np.nan), where=n > 0)
    return n, mean, squares - total * mean


def coupling_effects(tasks, n_boot, seed):
    """Hedges' g is AM minus the comparator. Each usable segment contributes once."""
    cluster, dyads = pd.factorize(tasks["dyad"], sort=False)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(dyads), size=(n_boot, len(dyads)))
    am = tasks.state.eq("AM").to_numpy(dtype=bool)
    expressive = tasks.state.ne("Neu-Neu").to_numpy(dtype=bool)
    rows = []
    for channel in COUPLING:
        for statistic in ("mean", "sd"):
            x = tasks[f"{channel}_{statistic}"].to_numpy(dtype=float)
            n1, mean1, ss1 = _moments(x[am], cluster[am], draws)
            for label, other in (("all", ~am), ("expressive", ~am & expressive)):
                if label == "expressive" and statistic == "mean":
                    continue
                n0, mean0, ss0 = _moments(x[other], cluster[other], draws)
                df = n1 + n0 - 2
                usable = (n1 >= 2) & (n0 >= 2) & (ss1 + ss0 > 0)
                g = np.full_like(df, np.nan)
                pooled_sd = np.sqrt((ss1[usable] + ss0[usable]) / df[usable])
                correction = 1 - 3 / (4 * df[usable] - 1)
                g[usable] = correction * (mean1[usable] - mean0[usable]) / pooled_sd
                # Row zero contains the original sample, followed by the resamples.
                bootstrap = g[1:][np.isfinite(g[1:])]
                row = dict(channel=channel, statistic=statistic, comparator=label,
                           n_am=int(n1[0]), n_other=int(n0[0]), g=g[0],
                           valid_draws=len(bootstrap), low=np.nan, high=np.nan)
                if len(bootstrap):
                    row["low"], row["high"] = np.quantile(bootstrap, [0.025, 0.975])
                    if statistic == "sd":
                        tail = 0.05 / (2 * len(COUPLING))
                        row["low_995"], row["high_995"] = np.quantile(bootstrap, [tail, 1 - tail])
                rows.append(row)
    return pd.DataFrame(rows)


def _fit(data, outcome, predictors, terms):
    """Random-intercept REML. Report unavailable contrasts explicitly."""
    design = predictors.assign(intercept=1.0).astype(float)
    estimable = (len(data) > design.shape[1] and data.dyad.nunique() > 1
                 and np.linalg.matrix_rank(design) == design.shape[1]
                 and data[outcome].nunique() > 1)
    result = None
    if estimable:
        model = MixedLM(data[outcome], design, groups=data.dyad)
        try:
            result = model.fit(reml=True, method="powell", maxiter=1000, disp=False)
        except np.linalg.LinAlgError:
            pass
    for term in terms:
        row = dict(channel=outcome.removesuffix("_sd"), n=len(data),
                   n_am=int(data.state.eq("AM").sum()), n_dyads=data.dyad.nunique(),
                   beta=np.nan, low=np.nan, high=np.nan, p=np.nan,
                   converged=result is not None and result.converged)
        if row["converged"]:
            row["beta"] = result.fe_params[term]
            row["low"], row["high"] = result.conf_int().loc[term]
            row["p"] = result.pvalues[term]
        yield term, row


def state_models(tasks):
    """Three state-minus-AM contrasts per channel in each of two 30-test families."""
    rows = []
    for channel in COUPLING:
        outcome = f"{channel}_sd"
        data = tasks.dropna(subset=[outcome, "elapsed_min", "task"])
        predictors = pd.DataFrame({state: data.state.eq(state) for state in COMPARATORS})
        predictors["elapsed_min"] = data.elapsed_min
        for model in ("time", "time_and_task"):
            if model == "time_and_task":
                predictors = predictors.join(pd.get_dummies(data.task, prefix="task", drop_first=True))
            for state, row in _fit(data, outcome, predictors, COMPARATORS):
                rows.append(dict(model=model, state=state, reference="AM", **row))
    return _adjust(pd.DataFrame(rows), "model")


def expressive_models(tasks):
    """Compare AM with other expressive episodes using the same complete cases in both models."""
    if not set(ADJUSTMENTS).issubset(tasks):
        return pd.DataFrame()
    events = tasks.loc[tasks.state.ne("Neu-Neu")]
    data = events.dropna(subset=["task", *EXPRESSIVE_PLV, *ADJUSTMENTS])
    if data.empty:
        return pd.DataFrame()
    basic = pd.DataFrame({"AM": data.state.eq("AM")})
    factors = pd.get_dummies(data[["task", "task_order"]], columns=["task", "task_order"],
                             drop_first=True)
    x = data[["task_elapsed_min", "duration_s", "rr_child", "rr_parent"]]
    adjusted = basic.join(factors).join((x - x.mean()) / x.std().replace(0, 1))
    rows = []
    for outcome in EXPRESSIVE_PLV:
        for model, predictors in (("unadjusted", basic), ("adjusted", adjusted)):
            for _, row in _fit(data, outcome, predictors, ["AM"]):
                rows.append(dict(model=model, state="AM", reference="other expressive", **row))
    return pd.DataFrame(rows)


def analyze(segments: pd.DataFrame, n_boot=2000, seed=42) -> dict[str, pd.DataFrame]:
    """Accept one row per segment, with window descriptors averaged within segments.

    Free play enters paired comparisons only. Missing physiological measurements
    stay missing. Both expressive models require task order and RR screening data.
    """
    if segments[["dyad", "state"]].isna().any().any() or not segments.state.isin(STATES).all():
        raise ValueError("Each segment needs a dyad identifier and a recognized state.")
    segments = segments.reset_index(drop=True)
    tasks = segments.loc[segments.state.ne("Free-play")]
    if tasks.empty or n_boot < 1:
        raise ValueError("Structured-task segments and a positive bootstrap count are required.")
    return {
        "paired": paired_comparisons(segments),
        "coupling_effects": coupling_effects(tasks, n_boot, seed),
        "state_models": state_models(tasks),
        "expressive_models": expressive_models(tasks),
    }
