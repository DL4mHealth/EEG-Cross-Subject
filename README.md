# What Causes Performance Degradation in Cross-Subject EEG Classification? (IEEE SMC Workshop on Brain-Machine Interface Systems 2026, [Best Paper Award](https://www.ieeesmc.org/bmi/news-dates/))

#### Authors:
#### [Yihe Wang\*](https://github.com/YiheWang) (ywang145@charlotte.edu), [Taida Li\*](https://github.com/TrentLi056) (tli14@charlotte.edu), Yujun Yan, Wenzhan Song, [Xiang Zhang](http://xiangzhang.info/) (xiang.zhang@charlotte.edu)

#### Paper Link: [BMI@SMC 2026](https://doi.org/10.1109/SMC63593.2026.11789264), [Preprint](https://arxiv.org/abs/2410.03057)

## Takeaway Message

For performance degradation in cross-subject EEG classification, multi-class-per-subject (MCPS) EEG tasks
are mainly affected by **inter-subject variability**, whereas
single-class-per-subject (SCPS) EEG tasks are largely influenced by
**shortcut learning** based on subject-specific features.

## Two types of EEG tasks

![Two types of EEG task](figs/EEG_task.png)

Fig. 1: In MCPS tasks, labels are
assigned to samples and may vary across samples within a
subject (motor imagery, emotion recognition, sleep-stage classification, seizure detection). In SCPS tasks, each subject is assigned a single label,
and all samples from that subject share the same label (Alzheimer’s disease, Parkinson’s
disease, depression detection).

## Requirements

The dependencies can be installed by:

```bash
pip install -r requirements.txt
```

## Data Preparation

The datasets used in this paper are all public datasets,
and the data processing scripts are provided in `data_processing/` folder,
as well as readme files for each dataset.

## Run Experiments

Before running, make sure you have all the processed datasets put under `dataset/`.
Run `meta_run.sh` to reproduce all the experiments in paper.
The results can be found in `results/method_name/`,
and the checkpoints can be found in `checkpoints/method_name/`.

## Citation

```bibtex
@inproceedings{wang2026causes,
  title={What Causes Performance Degradation in Cross-Subject EEG Classification?},
  author={Wang, Yihe and Li, Taida and Yan, Yujun and Song, Wenzhan and Zhang, Xiang},
  booktitle={2026 IEEE International Conference on Systems, Man, and Cybernetics (SMC)},
  pages={6939--6944},
  year={2026},
  organization={IEEE}
}
```
