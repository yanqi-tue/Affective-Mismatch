"""Interaction segments, 30-s windows and free-play standardization (§§2.3–2.5)."""

__author__ = "Yanqi Wu"

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from signals import HRV, COUPLING, coupling_series, hrv_series

TASKS = {0: "Free-play", 1: "Child-Focused", 2: "Parent-Focused", 3: "Shared"}
INDIVIDUAL = tuple(f"{role}_{index}" for role in ("child", "parent") for index in HRV)
CHANNELS = INDIVIDUAL + COUPLING
WINDOW = 30


def state_of(child, parent):
    """The two valences refer to the same annotated interval."""
    if child not in (-1, 0, 1) or parent not in (-1, 0, 1):
        raise ValueError("Valence must be -1, 0 or 1.")
    if child * parent == -1:
        return "AM"
    if child == parent == 0:
        return "Neu-Neu"
    return "Positive-Dominant" if 1 in (child, parent) else "Negative-Dominant"


def neutral_starts(start, stop, marks):
    """Half-open recording [start, stop). Marked seconds include both endpoints."""
    cursor = start
    for a, b in sorted(marks):
        # Even a mark too short for the expressive comparison excludes nearby seconds.
        left, right = min(a, b) - 2, max(a, b) + 3
        yield from range(cursor, min(left, stop) - WINDOW + 1, WINDOW)
        cursor = max(cursor, right)
    yield from range(cursor, stop - WINDOW + 1, WINDOW)


def intervals(session, annotations):
    """Use adjudicated joint intervals without inferring coder decisions."""
    free = session.condition == 0
    if not session.video and not free:
        raise ValueError("Structured tasks require complete video coding.")
    if not session.video and len(annotations):
        raise ValueError("An unannotated free-play session must have no marks.")
    marks = list(zip(annotations.start_s, annotations.end_s))
    for start in neutral_starts(session.start_s, session.stop_s, marks):
        yield start, start + WINDOW - 1, "Free-play" if free else "Neu-Neu"
    if not free:
        for mark in annotations.itertuples():
            state = state_of(mark.child, mark.parent)
            if state != "Neu-Neu" and 5 <= mark.end_s - mark.start_s <= 120:
                yield mark.start_s, mark.end_s, state


def analysis_grid(start, end):
    """Center consecutive 30-s windows on the segment midpoint."""
    duration = end - start
    count = max(1, int(duration / WINDOW + 0.5))
    midpoint = (start + end) // 2
    first = midpoint - count * WINDOW // 2 + 1
    return np.arange(first, first + count * WINDOW)


def extract_windows(series, grid):
    """Assess each channel over the entire interval, then divide into windows."""
    values = series.reindex(grid).to_numpy(dtype=float, copy=True)
    for j in range(values.shape[1]):
        valid = np.isfinite(values[:, j])
        max_missing = 0.60 if j < len(INDIVIDUAL) else 0.40
        if valid.sum() < 5 or (~valid).mean() > max_missing:
            values[:, j] = np.nan
        else:
            values[:, j] = np.interp(grid, grid[valid], values[valid, j])
    return values.reshape(-1, WINDOW, len(CHANNELS)).transpose(0, 2, 1)


def paired_series(data, raw_ecg):
    """Retain the original time grid, including seconds with no valid observations."""
    if raw_ecg:
        seconds = np.arange(int(np.floor(data.time_ms.min() / 1000)),
                            int(np.ceil(data.time_ms.max() / 1000)) + 1)
        partners = []
        for role in ("child", "parent"):
            role_data = data[data.role == role]
            result = np.full((len(seconds), len(HRV)), np.nan)
            for _, block in role_data.groupby("recording"):
                block = block.sort_values("time_ms")
                use = (seconds * 1000 >= block.time_ms.min()) & (
                    seconds * 1000 <= block.time_ms.max() + 8)
                result[use] = hrv_series(block.time_ms, block.ecg_mv, seconds[use])
            partners.append(result)
        child, parent = partners
    else:
        seconds = np.arange(data.second.min(), data.second.max() + 1)
        aligned = data.set_index("second", verify_integrity=True).reindex(seconds)
        child, parent = np.split(aligned[list(INDIVIDUAL)].to_numpy(float), 2, axis=1)
    coupling = coupling_series(child, parent)
    return pd.DataFrame(np.column_stack((child, parent, coupling)),
                        index=seconds, columns=CHANNELS)


@dataclass
class Study:
    meta: pd.DataFrame       # One row per segment, including free play
    window_segment: np.ndarray
    raw: np.ndarray          # Window × channel × second, after channel screening

    def standardized(self, fit_dyads):
        """Use each dyad's own reference. Only fitted dyads determine the SD floor."""
        group = self.meta.dyad.to_numpy()[self.window_segment]
        free = self.meta.state.to_numpy()[self.window_segment] == "Free-play"
        pool = free & np.isin(group, list(fit_dyads))
        if not pool.any():
            raise ValueError("No free-play data in this training split.")
        # Each usable window contributes all 30 points after interpolation.
        result = np.full_like(self.raw, np.nan)
        for j in range(len(CHANNELS)):
            ref = self.raw[:, j]
            values = ref[pool]
            values = values[np.isfinite(values)]
            floor = 0.10 * max(values.std() if values.size else 0.0, 1e-8)
            for dyad in pd.unique(group):
                own = group == dyad
                baseline = ref[free & own]
                baseline = baseline[np.isfinite(baseline)]
                if baseline.size >= 10:
                    scale = max(baseline.std(), floor)
                    result[own, j] = (ref[own] - baseline.mean()) / scale
        return result

    def descriptors(self):
        """Physiology uses all reference dyads and gives each segment one row."""
        x = self.standardized(self.meta.dyad.unique())
        names = [f"{c}_{stat}" for stat in ("mean", "sd") for c in CHANNELS]
        frame = pd.DataFrame(np.column_stack((x.mean(2), x.std(2))), columns=names)
        return self.meta.join(frame.groupby(self.window_segment).mean())


def prepare(folder: Path, raw_ecg=False):
    """Load common-clock CSVs. See README for the input conventions."""
    def read(name):
        return pd.read_csv(folder / name, dtype={"dyad": str})

    sessions = read("sessions.csv")
    events = read("annotations.csv")
    measurements = read("ecg.csv" if raw_ecg else "hrv.csv")
    if sessions.duplicated(["dyad", "condition"]).any():
        raise ValueError("Each dyad may have only one recording interval per task.")
    if not sessions.video.isin([0, 1]).all() or not sessions.condition.isin(TASKS).all():
        raise ValueError("Unknown condition or annotation availability.")
    keys = ["dyad", "condition"]
    if not pd.MultiIndex.from_frame(events[keys]).isin(pd.MultiIndex.from_frame(sessions[keys])).all():
        raise ValueError("An annotation has no matching session.")
    rows, blocks = [], []
    for dyad, visits in sessions.groupby("dyad", sort=False):
        if 0 not in set(visits.condition) or len(visits) == 1:
            continue
        data = measurements[measurements.dyad == dyad]
        if data.empty:
            raise ValueError(f"No physiological series for {dyad}.")
        series = paired_series(data, raw_ecg)
        origin = visits.loc[visits.condition != 0, "start_s"].min()
        local = []
        for visit in visits.itertuples():
            marks = events[(events.dyad == dyad) & (events.condition == visit.condition)]
            for a, b, state in intervals(visit, marks):
                x = extract_windows(series, analysis_grid(a, b))
                if not np.isfinite(x).any():
                    continue
                row = dict(dyad=dyad, task=TASKS[visit.condition], state=state,
                           start_s=a, end_s=b, duration_s=b - a,
                           task_order=getattr(visit, "task_order", np.nan),
                           task_elapsed_min=((a + b) / 2 - origin) / 60)
                local.append((row, x))
        included = [r["start_s"] for r, _ in local if r["state"] != "Free-play"]
        if not included or not any(r["state"] == "Free-play" for r, _ in local):
            continue
        for row, x in local:
            row["elapsed_min"] = ((row["start_s"] + row["end_s"]) / 2 - min(included)) / 60
            rows.append(row)
            blocks.append(x)
    if not rows:
        raise ValueError("No dyad has both a usable reference and a task segment.")
    meta = pd.DataFrame(rows)
    if (folder / "rr_quality.csv").is_file():
        meta = meta.merge(read("rr_quality.csv"), how="left", sort=False,
                          on=["dyad", "task", "start_s", "end_s"], validate="one_to_one")
    window_segment = np.repeat(np.arange(len(meta)), [len(x) for x in blocks])
    return Study(meta, window_segment, np.concatenate(blocks))
