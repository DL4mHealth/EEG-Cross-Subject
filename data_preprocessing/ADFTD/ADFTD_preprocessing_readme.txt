Dataset raw name: A dataset of 88 EEG recordings from: Alzheimer's disease, Frontotemporal dementia and Healthy subjects
Dataset Link: https://openneuro.org/datasets/ds004504/versions/1.0.1

Short name: ADFTD

I. EEG Preprocessing Steps

1. We use their preprocessed EEG data in derivatives, which has been filtered (0.5-45 Hz),
downsampled to 500 Hz, and re-referenced to the average of all channels.
2. We further downsample the data to 200 Hz to reduce computational load.

II. Data Segmentation Steps

1. We segment the continuous EEG data into 1s samples (200 time points at 200 Hz).

III. Output Format

Each subject's processed data is saved as:

- `feature_XXX.npy`: EEG data with shape (N, T, C)
- `label_XXX.npy`: Corresponding labels with shape (N, 2)

Where:
- N: number of sample
- T: number of time points per trial (e.g., 200 for 1 seconds at 200 Hz)
- C: number of EEG channels

Label Structure (`y`):

Each label row contains:

[disease_id, subject_id]

- `disease_id`:  0: HC, 1: AD, 2: FTD
- `subject_id`: numeric identifier from 'sub-XXX'


