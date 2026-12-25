"""Main analysis of affective mismatch during structured parent–child interactions."""

__author__ = "Yanqi Wu"

import argparse
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

import physiology
from classification import Classification, shared_splits
from evaluation import evaluate
from segments import COUPLING, prepare


def sample_counts(segments):
    """Distinguish the classification sample from available coupling measurements."""
    tasks = segments[segments.state != "Free-play"]
    usable = tasks[[f"{name}_sd" for name in COUPLING]].notna().any(axis=1)
    groups = {name: part for name, part in tasks.groupby("state", observed=True)}
    groups["All states"] = tasks
    groups["Expressive events"] = tasks[tasks.state != "Neu-Neu"]
    rows = []
    for state, group in groups.items():
        subset = group[usable.loc[group.index]]
        rows.append(dict(state=state, segments=len(group), dyads=group.dyad.nunique(),
                         usable_segments=len(subset), usable_dyads=subset.dyad.nunique(),
                         without_coupling=len(group) - len(subset)))
    return pd.DataFrame(rows)


def save_tables(folder, tables):
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if not table.empty:
            table.to_csv(folder / f"{name}.csv", index=False)


def run(inputs, output, raw_ecg=False, networks=True):
    """Export summary tables for the two comparison groups, using shared outer folds."""
    inputs, output = Path(inputs), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose an empty output directory.")
    print("Aligning signals and selecting segments.", flush=True)
    study = prepare(inputs, raw_ecg)
    print("Comparing physiological measures.", flush=True)
    descriptors = study.descriptors()
    save_tables(output, {"sample": sample_counts(descriptors)})
    tables = physiology.analyze(descriptors, n_boot=2000, seed=0)
    save_tables(output / "physiology", tables)

    splits = shared_splits(study)
    for name in ("all_states", "expressive_events"):
        print(f"Fitting and evaluating {name}.", flush=True)
        task = Classification(study, expressive=name == "expressive_events")
        predictions, decisions, fits = task.predict(splits, include_networks=networks)
        results = evaluate(task.meta, predictions, decisions, n_boot=2000, seed=42)
        results["fold_models"] = fits
        save_tables(output / name, results)
    print(f"Results written to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Directory containing the input CSV files")
    parser.add_argument("output", type=Path, help="New or empty results directory")
    parser.add_argument("--ecg", action="store_true", help="Start from ECG instead of 1-Hz HRV")
    parser.add_argument("--linear-only", action="store_true", help="Omit neural networks and fusion")
    args = parser.parse_args()
    if not args.linear_only:
        import torch
        torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        run(args.inputs, args.output, raw_ecg=args.ecg, networks=not args.linear_only)
