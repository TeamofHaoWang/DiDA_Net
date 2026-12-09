import gc

import os
import json
import logging
import sys
import h5py
import time
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns

import sklearn as sk
from sklearn import svm
from sklearn.utils import shuffle
from sklearn import metrics
from sklearn import preprocessing
from sklearn import pipeline
from sklearn.metrics import mean_squared_error


def df_all_creator(data_filepath, sampling, condition_column=None):
    if condition_column is not None:
        return read_condition_samples(data_filepath, sampling, condition_column)

    t = time.process_time()


    with h5py.File(data_filepath, 'r') as hdf:
        W_dev = np.array(hdf.get('W_dev'))
        X_s_dev = np.array(hdf.get('X_s_dev'))
        X_v_dev = np.array(hdf.get('X_v_dev'))
        T_dev = np.array(hdf.get('T_dev'))
        Y_dev = np.array(hdf.get('Y_dev'))
        A_dev = np.array(hdf.get('A_dev'))

        W_test = np.array(hdf.get('W_test'))
        X_s_test = np.array(hdf.get('X_s_test'))
        X_v_test = np.array(hdf.get('X_v_test'))
        T_test = np.array(hdf.get('T_test'))
        Y_test = np.array(hdf.get('Y_test'))
        A_test = np.array(hdf.get('A_test'))

        W_var = np.array(hdf.get('W_var'))
        X_s_var = np.array(hdf.get('X_s_var'))
        X_v_var = np.array(hdf.get('X_v_var'))
        T_var = np.array(hdf.get('T_var'))
        A_var = np.array(hdf.get('A_var'))

        W_var = list(np.array(W_var, dtype='U20'))
        X_s_var = list(np.array(X_s_var, dtype='U20'))
        X_v_var = list(np.array(X_v_var, dtype='U20'))
        T_var = list(np.array(T_var, dtype='U20'))
        A_var = list(np.array(A_var, dtype='U20'))


    W = np.concatenate((W_dev, W_test), axis=0)
    X_s = np.concatenate((X_s_dev, X_s_test), axis=0)
    X_v = np.concatenate((X_v_dev, X_v_test), axis=0)
    T = np.concatenate((T_dev, T_test), axis=0)
    Y = np.concatenate((Y_dev, Y_test), axis=0)
    A = np.concatenate((A_dev, A_test), axis=0)


    df_W = pd.DataFrame(data=W, columns=W_var)
    df_Xs = pd.DataFrame(data=X_s, columns=X_s_var)
    df_Xv = pd.DataFrame(data=X_v, columns=X_v_var)
    df_Y = pd.DataFrame(data=Y, columns=['RUL'])
    df_A = pd.DataFrame(data=A, columns=A_var).drop(columns=['Fc', 'hs'])

    df_all = pd.concat([df_W, df_Xs, df_Xv, df_Y, df_A], axis=1)

    df_all_smp = df_all[::sampling]

    return df_all_smp


def read_condition_samples(data_filepath, sampling, condition_column):
    """Downsample with a continuous offset across the development and test sets."""
    frames = []
    with h5py.File(data_filepath, 'r') as hdf:
        offset = 0
        columns = {
            key: hdf[f'{key}_var'].asstr()[:].tolist()
            for key in ('W', 'X_s', 'X_v', 'A')
        }
        for split in ('dev', 'test'):
            start = (-offset) % sampling
            length = len(hdf[f'Y_{split}'])
            index = np.arange(offset + start, offset + length, sampling)
            frame = pd.concat([
                pd.DataFrame(hdf[f'{key}_{split}'][start::sampling],
                             columns=columns[key], index=index)
                for key in ('W', 'X_s', 'X_v')
            ], axis=1)
            frame['RUL'] = hdf[f'Y_{split}'][start::sampling].reshape(-1)
            auxiliary = pd.DataFrame(hdf[f'A_{split}'][start::sampling],
                                     columns=columns['A'], index=index)
            frames.append(frame.join(auxiliary[['unit', 'cycle', condition_column]]))
            offset += length
    return pd.concat(frames)


def normalize_by_condition(df_train, df_test, features, condition_column):
    train = df_train.copy()
    test = df_test.copy()
    for condition, rows in df_train.groupby(condition_column):
        scaler = preprocessing.MinMaxScaler(feature_range=(-1, 1))
        train.loc[rows.index, features] = scaler.fit_transform(rows[features])
        mask = df_test[condition_column] == condition
        if mask.any():
            test.loc[mask, features] = scaler.transform(df_test.loc[mask, features])
    unseen = set(df_test[condition_column]) - set(df_train[condition_column])
    if unseen:
        raise ValueError(f'No training normalization for N-CMAPSS conditions {unseen}')
    return train, test


def df_train_creator(df_all, units_index_train):
    train_df_lst= []
    for idx in units_index_train:
        df_train_temp = df_all[df_all['unit'] == np.float64(idx)]
        train_df_lst.append(df_train_temp)
    df_train = pd.concat(train_df_lst)
    df_train = df_train.reset_index(drop=True)

    return df_train


def df_test_creator(df_all, units_index_test):
    test_df_lst = []
    for idx in units_index_test:
        df_test_temp = df_all[df_all['unit'] == np.float64(idx)]
        test_df_lst.append(df_test_temp)

    df_test = pd.concat(test_df_lst)
    df_test = df_test.reset_index(drop=True)

    return df_test


def time_window_slicing_label_save (input_array, sequence_length, stride, index, sample_dir_path, sequence_cols = 'RUL'):
    window_lst = []

    input_temp = input_array[input_array['unit'] == index][sequence_cols].values
    num_samples = int((input_temp.shape[0] - sequence_length)/stride) + 1
    for i in range(num_samples):
        window = input_temp[i*stride:i*stride + sequence_length]
        window_lst.append(window)

    label_array = np.asarray(window_lst).astype(np.float32)

    return label_array[:,-1]


def time_window_slicing_sample_save (input_array, sequence_length, stride, index, sample_dir_path, sequence_cols):
    window_lst = []

    input_temp = input_array[input_array['unit'] == index][sequence_cols].values
    num_samples = int((input_temp.shape[0] - sequence_length)/stride) + 1
    for i in range(num_samples):
        window = input_temp[i*stride:i*stride + sequence_length,:]
        window_lst.append(window)

    sample_array = np.dstack(window_lst).astype(np.float32)

    return sample_array


class Input_Gen(object):

    def __init__(self, df_train, df_test, cols_normalize, index_cols, sequence_length, sequence_cols, sample_dir_path,
                 unit_index, sampling, max_life, stride, pre_normalized=False):
        self.max_life = max_life
        if not pre_normalized:
            scaler = preprocessing.MinMaxScaler(feature_range=(-1, 1))
            df_train = df_train.copy()
            df_test = df_test.copy()
            df_train[cols_normalize] = scaler.fit_transform(df_train[cols_normalize])
            df_test[cols_normalize] = scaler.transform(df_test[cols_normalize])
        df_test = df_test.reset_index(drop=True)

        self.df_train = df_train
        self.df_test = df_test

        self.cols_normalize = cols_normalize
        self.index_col = index_cols.drop(['RUL', 'unit'])
        self.sequence_length = sequence_length
        self.sequence_cols = sequence_cols
        self.sample_dir_path = sample_dir_path
        self.unit_index = np.float64(unit_index)
        self.sampling = sampling
        self.stride = stride


    def seq_gen(self):

        if any(index == self.unit_index for index in self.df_train['unit'].unique()):
            print (f"Unit{self.unit_index} for Train")
            label_array = time_window_slicing_label_save(self.df_train, self.sequence_length,
                                           self.stride, self.unit_index, self.sample_dir_path, sequence_cols='RUL')
            sample_array = time_window_slicing_sample_save(self.df_train, self.sequence_length,
                                           self.stride, self.unit_index, self.sample_dir_path, sequence_cols=self.cols_normalize)
            raw_index = time_window_slicing_sample_save(self.df_train, self.sequence_length,
                                           self.stride, self.unit_index, self.sample_dir_path, sequence_cols=self.index_col)

        else:
            print(f"Unit{self.unit_index} for Test")
            label_array = time_window_slicing_label_save(self.df_test, self.sequence_length,
                                           self.stride, self.unit_index, self.sample_dir_path, sequence_cols='RUL')
            sample_array = time_window_slicing_sample_save(self.df_test, self.sequence_length,
                                           self.stride, self.unit_index, self.sample_dir_path, sequence_cols=self.cols_normalize)
            raw_index = time_window_slicing_sample_save(self.df_test, self.sequence_length,
                                           self.stride, self.unit_index, self.sample_dir_path, sequence_cols=self.index_col)

        np.savez_compressed(os.path.join(self.sample_dir_path, 'Unit%s_win' %(str(int(self.unit_index)))),
                                         sample=sample_array, raw_index=raw_index, label=label_array, max_life=self.max_life)

        return
