Dataset raw name: EEG Motor Movement/Imagery Dataset
Dataset Link: https://openneuro.org/datasets/ds004362/versions/1.0.0

Short name: MMIDB

## Dataset

- Dataset: OpenNeuro ds004362, EEG Motor Movement/Imagery Dataset
- Subjects: 109 healthy participants
- EEG channels: 64
- Original standard sampling rate: 160 Hz
- Task: sample-level binary EEG classification
- Evaluation: cross-subject / subject-independent

Dataset page:

`https://openneuro.org/datasets/ds004362/versions/1.0.0`

## Classification task

Only motor-imagery runs 6, 10, and 14 are used.

| Label | Class |
|---:|---|
| 0 | Imagined movement of both fists |
| 1 | Imagined movement of both feet |

Within these runs:

- `T1` or `TASK4T1` means both-fists imagery.
- `T2` or `TASK4T2` means both-feet imagery.
- `T0` is rest and is excluded.

## Preprocessing

1. Keep EEG channels only.
2. Retain common channels across all selected recordings.
3. Preserve one fixed channel order across subjects.
4. Apply a 60 Hz notch filter.
5. Apply a 4-40 Hz band-pass filter.
6. Apply average reference.
7. Resample to 200 Hz.
8. Extract 0-4 s event-locked trials.
9. Concatenate runs 6, 10, and 14 within each subject.
10. Save one feature file and one label file per subject.

ICA is not applied, keeping automatic preprocessing consistent across all
subjects and avoiding component-removal differences as an extra
cross-subject confound.

## Output structure

```text
Processed/
└── 200Hz/
    └── ds004362/
        ├── Feature/
        │   ├── feature_01.npy
        │   ├── feature_02.npy
        │   └── ...
        └── Label/
            ├── label_01.npy
            ├── label_02.npy
            └── ...
```

## Output format

For each subject:

```python
X = np.load("feature_01.npy")
y = np.load("label_01.npy")
```

### Feature array

```text
X.shape = (n_trials, n_times, n_channels)
```

With the default settings:

```text
n_times = 4 s × 200 Hz = 800
```

The feature array is saved as `float32`.

### Label array

```text
y.shape = (n_trials, 2)
```

Each row contains:

```text
[label, pid]
```

- `label=0`: both-fists imagery
- `label=1`: both-feet imagery
- `pid`: integer parsed from the BIDS subject name; for example,
  `sub-001 -> 1`

Example:

```python
array([
    [0, 1],
    [1, 1],
    [0, 1],
])
```

## Cross-subject split

Training, validation, and testing must be split by `pid`. Trials belonging to
one participant must never appear in multiple partitions.

Suitable settings include:

- five-fold subject-independent cross-validation;
- leave-one-subject-out evaluation;
- fixed train/validation/test subject partitions.

Do not randomly split individual trials across partitions because that causes
subject leakage.

## Usage

Place the BIDS dataset at:

```text
ds004362/
├── sub-001/
├── sub-002/
└── ...
```

Run:

```text
ds004362_cross_subject_both_fists_vs_feet.ipynb
```

The notebook supports OpenNeuro EEGLAB `.set` files and includes an `.edf`
fallback. It detects the selected recordings through the BIDS `_run-XX_`
filename field.

## Important implementation detail

The selected runs are first accumulated into `subject_X` and `subject_y`, then
concatenated and saved outside the run loop. This prevents run 10 or run 14
from overwriting the file generated from an earlier run.
