import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from data_provider.uea import (
    normalize_batch_ts,
    bandpass_filter_func,
    load_data_by_ids,
)
import warnings
import random
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')


def get_id_list_mtbi_odd(args, label_path, a=0.6, b=0.8):
    '''
    Loads subject IDs for all, training, validation, and test sets for mTBI-ODD data
    Use healthy and Parkinson's disease subjects
    Args:
        args: arguments
        label_path: directory of label files
        a: ratio of ids in training set
        b: ratio of ids in training and validation set
    Returns:
        all_ids: list of all IDs
        train_ids: list of IDs for training set
        val_ids: list of IDs for validation set
        test_ids: list of IDs for test set
    '''
    # random shuffle to break the potential influence of human named ID order,
    # e.g., put all healthy subjects first or put subjects with more samples first, etc.
    # (which could cause data imbalance in training, validation, and test sets)
    data_list = []
    for filename in os.listdir(label_path):
        sub_label_path = os.path.join(label_path, filename)
        subject_label = np.load(sub_label_path)
        # [task_id, stimulus_type, subject_id, session_id, disease_id]
        # [subject_id, disease_id] For mTBI-ODD
        # subject ID and disease ID should be the same for all samples a subject
        subject_id_disease_id = subject_label[0, [2, 4]]
        data_list.append(subject_id_disease_id.reshape(1, -1))
    data_list = np.concatenate(data_list, axis=0)

    all_ids = list(data_list[:, 0])  # all subjects
    mtbi_list = list(data_list[np.where(data_list[:, 1] == 0)][:, 0])  # mTBI
    hc_list = list(data_list[np.where(data_list[:, 1] == 1)][:, 0])  # Healthy Control
    ctbi_list = list(data_list[np.where(data_list[:, 1] == 2)][:, 0])  # Chronic TBI
    if args.cross_val == 'fixed' or args.cross_val == 'mccv':  # fixed split or Monte Carlo cross-validation
        if args.cross_val == 'fixed':
            random.seed(42)  # fixed seed for fixed split
        else:
            random.seed(args.seed)  # random seed for Monte Carlo cross-validation

        random.shuffle(mtbi_list)
        random.shuffle(hc_list)
        random.shuffle(ctbi_list)

        train_ids = (mtbi_list[:int(a * len(mtbi_list))] + hc_list[:int(a * len(hc_list))]
                     + ctbi_list[:int(a * len(ctbi_list))])
        val_ids = (mtbi_list[int(a * len(mtbi_list)):int(b * len(mtbi_list))] +
                   hc_list[int(a * len(hc_list)):int(b * len(hc_list))] +
                   ctbi_list[int(a * len(ctbi_list)):int(b * len(ctbi_list))])
        test_ids = (mtbi_list[int(b * len(mtbi_list)):] + hc_list[int(b * len(hc_list)):]
                    + ctbi_list[int(b * len(ctbi_list)):])

        return sorted(all_ids), sorted(train_ids), sorted(val_ids), sorted(test_ids)
    else:
        raise ValueError('Invalid cross_val. Please use fixed or mccv.')


class MTBIODDLoader(Dataset):
    def __init__(self, args, root_path, flag=None):
        self.no_normalize = args.no_normalize
        self.root_path = root_path
        self.data_path = os.path.join(root_path, 'Feature/')
        self.label_path = os.path.join(root_path, 'Label/')

        a, b = 0.6, 0.8
        self.all_ids, self.train_ids, self.val_ids, self.test_ids = get_id_list_mtbi_odd(args, self.label_path, a, b)

        if args.evaluate_protocol == 'independent':
            if flag == 'TRAIN':
                ids = self.train_ids
                print('train ids:', ids)
            elif flag == 'VAL':
                ids = self.val_ids
                print('val ids:', ids)
            elif flag == 'TEST':
                ids = self.test_ids
                print('test ids:', ids)
            else:
                raise ValueError('Invalid flag. Please use TRAIN, VAL, or TEST')

            self.X, self.y = load_data_by_ids(self.data_path, self.label_path, ids, args)

        elif args.evaluate_protocol == 'dependent':
            ids = self.all_ids

            self.X, self.y = load_data_by_ids(self.data_path, self.label_path, ids, args)
            X_train, y_train = np.array(self.X), np.array(self.y)
            X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=args.seed)
            X_train, X_test, y_train, y_test = train_test_split(X_train, y_train, test_size=0.25, random_state=args.seed)

            if flag == 'TRAIN':
                self.X, self.y = X_train, y_train
            elif flag == 'VAL':
                self.X, self.y = X_val, y_val
            elif flag == 'TEST':
                self.X, self.y = X_test, y_test
            else:
                raise Exception('Invalid flag. Please use TRAIN, VAL, or TEST')
        else:
            raise ValueError('Invalid evaluate_protocol. Please use independent or dependent.')

        self.X = normalize_batch_ts(self.X)
        if args.label_type == 'subject_id':
            self.y = self.y[:, [2, 2]]  # only keep subject_id for subject ID discrimination
            # subtract 1 as subject IDs start from 1, but we want labels to start from 0 for classification
            self.y = self.y - 1
        else:  # default to stimulus_type classification
            self.y = self.y[:, [1, 2]]  # only keep [stimulus_type, subject_id] for mTBI-ODD

        self.max_seq_len = self.X.shape[1]

    def __getitem__(self, index):
        return torch.from_numpy(self.X[index]), \
               torch.from_numpy(np.asarray(self.y[index]))

    def __len__(self):
        return len(self.y)
