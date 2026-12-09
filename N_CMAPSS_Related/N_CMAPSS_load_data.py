import random
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from sklearn.model_selection import train_test_split
import pandas as pd
from os.path import basename as opb, splitext as ops
from glob import glob
from .sample_creator_auto import sampler
from utils.stage_change import calculate_array_change_points

Rc = 130
seed = 0
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
random.seed(seed)
np.random.seed(seed)

def get_filename_without_underscore(file_path):
    filename = os.path.basename(file_path)

    return filename.split('_')[0]

def get_filename_without_ext(file_path):
    filename, extension = os.path.splitext(os.path.basename(file_path))

    return filename


def _reconstruct_window_sequence(windows, stride):
    """Rebuild a trajectory from overlapping windows."""
    stride = max(1, min(int(stride), windows.shape[1]))
    if len(windows) == 1:
        return windows[0]
    return np.concatenate(
        (windows[0], windows[1:, -stride:].reshape(-1, windows.shape[-1])),
        axis=0,
    )


def get_n_cmapss_data_(args, data_path, name="DS01", epsilon=1e-03,
                       return_change_points=False, stage_metric="KL",
                       stage_window=60, kl_stride=1, validation=0.1):

    if args.change_len:
        sampler(args,data_path)

    sample_data_path = getattr(args, 'ncmapss_cache_root',
                               os.path.join(data_path, 'Samples_whole'))
    file_devtest_df = pd.read_csv(os.path.join(os.path.dirname(__file__),
                                             'File_DevUnits_TestUnits.csv'))

    sample_file_path = None
    for data_filepath in glob(os.path.join(data_path, '*.h5')):
        if name in data_filepath:
            units_index_train = np.fromstring(
                file_devtest_df[file_devtest_df.File == opb(data_filepath)]["Dev Units"].values[0][1:-1],
                dtype=float, sep=' ').tolist()
            units_index_test = np.fromstring(
                file_devtest_df[file_devtest_df.File == opb(data_filepath)]["Test Units"].values[0][1:-1],
                dtype=float, sep=' ').tolist()
            sample_file_path = get_filename_without_ext(data_filepath)

    train_unit_list = ['Unit' + str(int(index)) for index in units_index_train]

    X_train_valid = []
    I_train_valid = []
    Y_train_valid = []
    change_points_train_valid = []

    for unit_path in glob(sample_data_path + '/' + sample_file_path + '/*'):
        unit_path_simple = get_filename_without_underscore(unit_path)
        if unit_path_simple in train_unit_list:
            unit_data = np.load(unit_path, allow_pickle=True)
            unit_samples = unit_data['sample'].transpose(2, 0, 1)
            unit_indices = unit_data['raw_index'].transpose(2, 0, 1)
            print(unit_samples.shape)
            X_train_valid.append(unit_samples)
            I_train_valid.append(unit_indices * epsilon)
            Y_train_valid.append(unit_data['label'])
            if return_change_points:
                trajectory = _reconstruct_window_sequence(unit_samples, args.s)
                trajectory_indices = _reconstruct_window_sequence(unit_indices, args.s)
                unit_change_points = calculate_array_change_points(
                    trajectory,
                    trajectory_indices[:, 0],
                    stage_metric=stage_metric,
                    window_size=stage_window,
                    kl_stride=kl_stride,
                )
                change_points_train_valid.append(np.repeat(
                    unit_change_points[np.newaxis, :], len(unit_samples), axis=0))

    X_train_valid_data = np.concatenate(X_train_valid, axis=0)
    X_train_valid_index = np.concatenate(I_train_valid, axis=0)
    Y_train_valid_label = np.concatenate(Y_train_valid, axis=0)

    if return_change_points:
        all_change_points = np.concatenate(change_points_train_valid, axis=0)
        X_train, X_vali, I_train, I_vali, y_train, y_vali, change_points_train, change_points_vali = train_test_split(
            X_train_valid_data, X_train_valid_index, Y_train_valid_label,
            all_change_points, test_size=validation, random_state=42)
    else:
        X_train, X_vali, I_train, I_vali, y_train, y_vali = train_test_split(
            X_train_valid_data, X_train_valid_index, Y_train_valid_label,
            test_size=validation, random_state=42)

    test_unit_list = ['Unit' + str(int(index)) for index in units_index_test]

    X_test_valid = []
    I_test_valid = []
    Y_test_valid = []
    print(train_unit_list)
    print(test_unit_list)
    for unit_path in glob(sample_data_path + '/' + sample_file_path + '/*'):
        unit_path_simple = get_filename_without_underscore(unit_path)
        if unit_path_simple in test_unit_list:
            unit_data = np.load(unit_path, allow_pickle=True)
            X_test_valid.append(unit_data['sample'].transpose(2, 0, 1))
            I_test_valid.append(unit_data['raw_index'].transpose(2, 0, 1) * epsilon)
            Y_test_valid.append(unit_data['label'])

    X_test_valid_data = np.concatenate(X_test_valid, axis=0)
    X_test_valid_index = np.concatenate(I_test_valid, axis=0)
    Y_test_valid_label = np.concatenate(Y_test_valid, axis=0)

    max_life = unit_data['max_life']

    result = (
        X_train, I_train, y_train, X_vali, I_vali, y_vali,
        X_test_valid_data, X_test_valid_index, Y_test_valid_label,
        max_life.tolist(),
    )
    if return_change_points:
        return result + (change_points_train, change_points_vali)
    return result


class N_CMAPSSData_index(Dataset):
    def __init__(self,data_x, idxs_x, data_y) -> None:

        super().__init__()
        self.data, self.idxs, self.label = data_x, idxs_x, data_y

    def __getitem__(self, index):
        return self.data[index], self.idxs[index], self.label[index].reshape(-1)


    def __len__(self):
        return len(self.data)


class N_CMAPSSData_index_point(N_CMAPSSData_index):
    def __init__(self, data_x, idxs_x, data_y, change_points):
        super().__init__(data_x, idxs_x, data_y)
        if len(data_x) != len(change_points):
            raise ValueError("data_x and change_points must have the same length")
        self.change_points = change_points

    def __getitem__(self, index):
        data, idxs, label = super().__getitem__(index)
        return data, idxs, label, self.change_points[index]
