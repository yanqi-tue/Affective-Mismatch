"""Generate artificial 1-Hz inputs for a functional test of the analysis.

The task lengths are deliberately short. Physiological traces are independent
of the expression labels. No participant records or fitted distributions enter.
"""

__author__ = "Yanqi Wu"

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from segments import INDIVIDUAL, TASKS, intervals


def _traces(rng, dyad, n):
    """Create five smooth, heterogeneous channels for each partner."""
    t = np.arange(n)[:, None]
    center = np.array([95, 37, 46, 51, 2.7, 75, 43, 52, 48, 2.9])
    scale = np.array([6, 8, 8, 9, 0.3] * 2)
    center += rng.uniform(-1, 1, len(center)) * scale
    phase = rng.uniform(0, 2 * np.pi, len(center))
    period = rng.uniform(14, 48, len(center))
    oscillation = np.sin(2 * np.pi * t / period + phase)
    noise = rng.normal(size=(n, len(center)))
    for i in range(1, n):
        noise[i] = 0.87 * noise[i - 1] + 0.35 * noise[i]
    values = center + scale * (oscillation + 0.55 * noise)
    # Short gaps exercise pairwise deletion and segment-level interpolation.
    for _ in range(8):
        start = rng.integers(30, n - 10)
        values[start:start + rng.integers(1, 5), rng.integers(len(center))] = np.nan
    frame = pd.DataFrame(values, columns=INDIVIDUAL)
    frame.insert(0, "second", t.ravel())
    frame.insert(0, "dyad", dyad)
    return frame


def make_example(folder):
    """Write 20 fictitious dyads to a new or empty input directory."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise FileExistsError("Choose an empty directory for the example.")

    rng = np.random.default_rng(103)
    visits, marks, traces = [], [], []
    for i in range(1, 21):
        dyad = f"S{i:02d}"
        origin = 60
        # All three expressive states occur in every dyad, in varying order.
        opposite = (1, -1) if i % 2 else (-1, 1)
        labels = [opposite, (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1)]
        rng.shuffle(labels)
        for order, task in enumerate([0, *rng.permutation([1, 2, 3])]):
            video = int(task != 0 or i not in (6, 17))
            stop = origin + 156
            visits.append((dyad, task, origin, stop, video, order))
            if task == 0:
                if video:
                    marks.append((dyad, task, origin + 44, origin + 51, 1, 0))
            else:
                # The two longer examples yield two and three analysis windows.
                length = rng.integers(6, 17)
                if order == 1 and i in (1, 2):
                    length = 50 if i == 1 else 78
                first = origin + rng.integers(34, 41)
                second = origin + rng.integers(123, 129)
                marks.append((dyad, task, first, first + length, *labels.pop()))
                marks.append((dyad, task, second, second + rng.integers(6, 12), *labels.pop()))
                if order == 3:
                    # Too brief for classification, but excluded from neutral time.
                    marks.append((dyad, task, origin + 68, origin + 70, -1, 0))
            origin = stop + 24
        traces.append(_traces(rng, dyad, stop + 30))

    sessions = pd.DataFrame(visits, columns=[
        "dyad", "condition", "start_s", "stop_s", "video", "task_order"])
    annotations = pd.DataFrame(marks, columns=[
        "dyad", "condition", "start_s", "end_s", "child", "parent"])
    # Simulated RR rejection rates for the adjusted analysis.
    quality = []
    for visit in sessions.itertuples():
        local = annotations[(annotations.dyad == visit.dyad) &
                            (annotations.condition == visit.condition)]
        for start, end, _ in intervals(visit, local):
            quality.append((visit.dyad, TASKS[visit.condition], start, end,
                            rng.uniform(0, 10), rng.uniform(0, 5)))
    quality = pd.DataFrame(quality, columns=[
        "dyad", "task", "start_s", "end_s", "rr_child", "rr_parent"])

    sessions.to_csv(folder / "sessions.csv", index=False)
    annotations.to_csv(folder / "annotations.csv", index=False)
    pd.concat(traces).to_csv(folder / "hrv.csv", index=False, float_format="%.6f")
    quality.to_csv(folder / "rr_quality.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Empty directory for the four CSV files")
    make_example(parser.parse_args().folder)
