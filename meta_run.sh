#!/bin/bash

# Run scripts sequentially

# EEGConformer
# Section 1: Subject-Dependent-Independent study
bash ./scripts/EEGConformer/supervised/EEGConformer/Subject-Dependent.sh
bash ./scripts/EEGConformer/supervised/EEGConformer/Subject-Independent.sh

# Section 2: Same dataset study
bash ./scripts/EEGConformer/supervised/EEGConformer/Same-Dataset-Study.sh

# Section 3: Subject Discrimination study
bash ./scripts/EEGConformer/supervised/EEGConformer/Subject-Discrimination.sh

# Section 4: Permutation study
bash ./scripts/EEGConformer/supervised/EEGConformer/Permutation-Study.sh