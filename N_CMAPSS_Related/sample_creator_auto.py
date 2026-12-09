import gc
import argparse
import os
import numpy as np
import pandas as pd
import random
from os.path import basename as opb, splitext as ops


from .N_CMAPSS_create_sample import (
    df_all_creator, df_train_creator, df_test_creator, Input_Gen, normalize_by_condition,
)
from glob import glob

seed = 0
random.seed(0)
np.random.seed(seed)


def sampler(args,data_path):
    sequence_length = args.input_length
    stride = args.s
    sampling = args.sampling

    file_devtest_df = pd.read_csv(os.path.join(os.path.dirname(__file__),
                                             'File_DevUnits_TestUnits.csv'))
    sample_root = getattr(args, 'ncmapss_cache_root',
                          os.path.join(data_path, 'Samples_whole'))
    condition_column = getattr(args, 'ncmapss_condition_column', None)
    for data_filepath in glob(os.path.join(data_path,'*')):
        if data_filepath.endswith('.h5') is not True:
            continue

        if args.Data_id_N_CMAPSS in data_filepath:
            print(args.Data_id_N_CMAPSS)

            df_all = df_all_creator(data_filepath, sampling, condition_column)
            if condition_column is None:
                max_life = int(args.rate * df_all['RUL'].max())
                df_all['RUL'] = df_all['RUL'].clip(upper=max_life)
            units_index_train = np.fromstring(
                file_devtest_df[file_devtest_df.File == opb(data_filepath)]["Dev Units"].values[0][1:-1],
                dtype=float, sep=' ').tolist()
            units_index_test = np.fromstring(
                file_devtest_df[file_devtest_df.File == opb(data_filepath)]["Test Units"].values[0][1:-1],
                dtype=float, sep=' ').tolist()
            df_train = df_train_creator(df_all, units_index_train)

            df_test = df_test_creator(df_all, units_index_test)
            if condition_column is not None:
                max_life = int(args.rate * df_train['RUL'].max())
                df_train['RUL'] = df_train['RUL'].clip(upper=max_life)
                df_test['RUL'] = df_test['RUL'].clip(upper=max_life)
                features = df_train.columns.difference(['RUL', 'unit', 'cycle', condition_column])
                df_train, df_test = normalize_by_condition(
                    df_train, df_test, features, condition_column)
                df_train = df_train.drop(columns=condition_column)
                df_test = df_test.drop(columns=condition_column)

            del df_all
            gc.collect()
            df_all = pd.DataFrame()
            sample_dir_path = os.path.join(sample_root, ops(opb(data_filepath))[0])
            sample_folder = os.path.isdir(sample_dir_path)

            if not sample_folder:
                os.makedirs(sample_dir_path)

            cols_normalize = df_train.columns.difference(['RUL', 'unit', 'cycle'])
            sequence_cols = df_train.columns.difference(['RUL', 'unit', 'cycle'])
            index_cols = df_train.columns.difference(cols_normalize)


            for unit_index in units_index_train:
                data_class = Input_Gen(df_train, df_test, cols_normalize, index_cols, sequence_length, sequence_cols,
                                           sample_dir_path,
                                           unit_index, sampling, max_life, stride=stride,
                                           pre_normalized=condition_column is not None)
                data_class.seq_gen()


            for unit_index in units_index_test:
                data_class = Input_Gen(df_train, df_test, cols_normalize, index_cols, sequence_length, sequence_cols,
                                           sample_dir_path,
                                           unit_index, sampling, max_life, stride=stride,
                                           pre_normalized=condition_column is not None)
                data_class.seq_gen()
