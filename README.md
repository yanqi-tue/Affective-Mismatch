# Identifying affective mismatch from parent–child HRV coupling

Author: Yanqi Wu

This Python implementation follows the primary analyses in Sections 2.3–2.9. It starts from adjudicated interaction intervals and either timestamped ECG or individual 1-Hz heart rate variability (HRV) series. The synthetic example starts with simulated 1-Hz HRV series and interaction intervals. It runs both classification tasks and the physiological comparisons. To start from ECG, supply timestamped ECG recordings as described below. No participant records or previously fitted models are included.

## Run the example

We tested the example with Python 3.13.12 and the package versions in `requirements.txt`. Run these commands from this directory. The input and result directories should be new or empty.

```bash
python -m pip install -r requirements.txt
python make_example.py example
python main.py example results
```

The example creates 20 fictitious dyads. Its deliberately short tasks and independently generated signals exercise the analysis steps. Example performance has no empirical interpretation. A small fitted variance for the dyad random intercept can produce a boundary warning in a mixed model. The output includes a convergence indicator.

To start with ECG, use `python main.py inputs results_ecg --ecg`. To omit the neural networks and fusion, add `--linear-only`.

## Analysis

| Module | Operations |
| --- | --- |
| `signals.py` | Screen measured RR intervals, estimate five HRV indices in trailing 30-s windows, then compute phase locking and mutual information in trailing 10-s windows. |
| `segments.py` | Construct the four interaction states, select neutral and free-play segments, apply channel availability criteria and interpolate gaps. Derive reference statistics and analysis windows. |
| `physiology.py` | Calculate paired state differences, segment-level Hedges’ g and random-intercept models with the relevant multiplicity corrections. |
| `classification.py` | Define both tasks and the shared outer folds. Tune the elastic nets, estimate thresholds and recalibration from inner predictions, and compare models and ablations. |
| `networks.py` | Fit the coupling MLP, temporal CNNs and joint network with dyad-level validation and segment-level early stopping. |
| `evaluation.py` | Evaluate held-out probabilities and operating points. Resample whole dyads for uncertainty and paired comparisons. |
| `main.py` | Run both analyses and export CSV tables. |

Free play supplies the reference. Only the structured tasks enter classification. AM denotes simultaneous opposite valences. The all-state task compares AM with all other states. The expressive-event task omits Neu-Neu. A segment with usable individual HRV but missing coupling can contribute to classification. Physiological estimates use the observed values available for each channel.

For descriptive comparisons, all eligible dyads contribute to the pooled SD. For prediction, each dyad supplies its own reference and only fitting dyads contribute to the pooled SD floor, including inside the three inner folds. The elastic net searches all 15 combinations of C and L1 ratio. It minimizes weighted logistic loss with an unpenalized intercept. The random seeds for the five repetitions are listed in `SEEDS` in `classification.py`. Within each repetition, all models and both tasks use the same outer test folds. Scores are averaged across windows within a segment and then across repetitions. Binary decisions are pooled within each repetition before averaging the performance measures.

## Input conventions

Use comma-separated UTF-8 files. Give every dyad a stable string identifier. Times share one origin within a dyad. Integer grid seconds continue across task boundaries. Use empty numeric fields for missing measurements.

| File | Columns and units |
| --- | --- |
| `sessions.csv` | `dyad,condition,start_s,stop_s,video,task_order`. One row per session, start inclusive and stop exclusive. Condition 0 is free play, 1 Child-Focused, 2 Parent-Focused and 3 Shared. Video is 1 for fully coded sessions. A value of 0 is allowed for free play only. Task order is the position in the structured sequence. |
| `annotations.csv` | `dyad,condition,start_s,end_s,child,parent`. One row per adjudicated joint interval, with inclusive endpoints. Each valence is −1, 0 or 1. Include short marks as well. Periods with no expression are implicit. |
| `hrv.csv` | One row per `dyad,second`, followed by `child_HR,child_RMSSD,child_SDNN,child_HFnu,child_logHF` and the same five columns prefixed with `parent_`. Use beats/min, ms, ms, percent and log10 HF power in ms². Each timestamp marks the window end. |
| `ecg.csv` | Alternative to `hrv.csv` with `--ecg`. Use `dyad,role,recording,time_ms,ecg_mv`. Role is `child` or `parent`. Each recording denotes a continuous 130-Hz trace with strictly increasing millisecond timestamps. Separate recordings for one role must have disjoint times. |
| `rr_quality.csv` | Optional covariates for the adjusted comparison of AM with other expressive episodes. Use `dyad,task,start_s,end_s,rr_child,rr_parent`. Task is the named condition. The last two columns are each partner’s mean initial RR rejection percentage over the central 30 observations. Omit the file if unavailable. |

The coding process precedes these inputs. Supply consensus intervals on the shared grid after resolving overlaps and event boundaries. Recorded duration is end minus start. Expressive intervals of 5–120 s enter analysis. All marks and the adjacent two seconds on each side are unavailable for neutral selection. Each complete neutral interval contributes consecutive 30-sample blocks. A 30-sample block spans 29 elapsed seconds between its first and last timestamps.

## Outputs

- `sample.csv` gives segment and dyad counts by interaction state.
- `physiology/` contains paired comparisons, coupling effect sizes and state-specific model estimates. Hedges’ g uses AM minus comparator. The state models use comparison state minus AM. The comparison of expressive episodes uses the same complete cases for both models. Supply task order in `sessions.csv` and both partners’ RR rejection rates in `rr_quality.csv` for these models, including when using `--ecg`.
- `all_states/` and `expressive_events/` contain discrimination, paired differences, restricted AUCs, precision–recall points, calibration, operating characteristics and model settings. Probabilities and rates are on the 0–1 scale except false positives per 100 segments.

The example covers the main analyses and descriptor ablations. Additional signal perturbations, alternative alignment experiments and publication figure rendering are outside its scope. The input files, original dyad assignments and software environment determine numerical results. Review any outputs derived from participant data before sharing them.
