import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import  os
from scipy.stats import entropy
from utils.stage_change import calculate_array_change_points


def calculate_change_point(data, stage_metric="KL", window_size=60, kl_stride=1):
    stage_metric = stage_metric.upper()
    supported = ("KL", "RMS", "WASSERSTEIN", "KURTOSIS")
    if stage_metric not in supported:
        raise ValueError(f"stage_metric must be one of: {', '.join(supported)}")
    window_size = int(window_size)
    if window_size < 1:
        raise ValueError("window_size must be a positive integer")

    sensor_columns = [
        column for column in data.columns
        if column not in ("engine_id", "cycle", "RUL")
    ]
    if len(data) < 2 * window_size:
        raise ValueError(
            "Change-point detection requires at least "
            f"{2 * window_size} cycles per engine, but got {len(data)}"
        )

    if stage_metric in ("WASSERSTEIN", "KURTOSIS"):
        return calculate_array_change_points(
            data[sensor_columns].to_numpy(),
            data["cycle"].to_numpy(),
            stage_metric=stage_metric,
            window_size=window_size,
        ).astype(np.int64).tolist()

    change_points = []
    for column in data.columns:
        if column in ("engine_id", "cycle", "RUL"):
            continue

        values = data[column].to_numpy()
        changes = []
        starts = range(0, len(values) - 2 * window_size + 1,
                       kl_stride if stage_metric == "KL" else 1)
        for start in starts:
            left = values[start:start + window_size]
            right = values[start + window_size:start + 2 * window_size]
            if stage_metric == "KL":
                # The two windows use separate histogram bin edges.
                left_hist, _ = np.histogram(left, bins=10, density=True)
                right_hist, _ = np.histogram(right, bins=10, density=True)
                score = kl_divergence(left_hist, right_hist)
            else:
                left_rms = np.sqrt(np.mean(left ** 2))
                right_rms = np.sqrt(np.mean(right ** 2))
                score = abs(right_rms - left_rms)
            changes.append(score)

        change_index = starts[int(np.argmax(np.asarray(changes)))] + window_size
        # Stage labels use the original 1-based cycle index.
        change_points.append(int(data.iloc[change_index]["cycle"]))

    return change_points


def Cmapss_train_vali_batch_generator_index(training_data, sequence_length=15,is_diff=False):
    engine_ids = list(training_data["engine_id"].unique())


    if is_diff:
        sequence_length=sequence_length+1
    temp = training_data.copy()
    for id_ in engine_ids:
        indexes = temp[temp["engine_id"] == id_].index
        traj_data = temp.loc[indexes]
        cutoff_cycle = max(traj_data['cycle']) - sequence_length + 1
        if cutoff_cycle <= 0:
            drop_range = indexes
            print("sequence_length + window_size is too large")
        else:
            cutoff_cycle_index = traj_data['cycle'][traj_data['cycle'] == cutoff_cycle + 1].index
            drop_range = list(range(cutoff_cycle_index[0], indexes[-1] + 1))

        temp.drop(drop_range, inplace=True)
    indexes = list(temp.index)
    del temp

    feature_number = training_data.shape[1] - 3

    x_shape = (len(indexes), sequence_length, feature_number)
    x_batch = np.zeros(shape=x_shape, dtype=np.float32)
    x_basis = np.zeros(shape=(len(indexes), sequence_length, 1), dtype=np.float32)
    y_shape = (len(indexes), 1)
    y_batch = np.zeros(shape=y_shape, dtype=np.float32)

    epsilon = 1e-05

    for batch_index, index in enumerate(indexes):
        y_batch[batch_index] = training_data.iloc[index + sequence_length-1:index + sequence_length, -1].values
        x_batch[batch_index] = training_data.iloc[index:index + sequence_length, 2:-1].values
        x_basis[batch_index] = training_data.iloc[index:index + sequence_length, 1:2].values * epsilon

    return x_batch, y_batch, x_basis


def Cmapss_train_vali_batch_generator_index_changepoint(
        training_data, sequence_length=15, is_diff=False, stage_metric="KL",
        stage_window=60, kl_stride=1):
    engine_ids = list(training_data["engine_id"].unique())
    effective_length = sequence_length + 1 if is_diff else sequence_length
    temp = training_data.copy()
    change_points_by_engine = {}

    for engine_id in engine_ids:
        indexes = temp[temp["engine_id"] == engine_id].index
        trajectory = temp.loc[indexes]
        change_points_by_engine[engine_id] = calculate_change_point(
            trajectory, stage_metric=stage_metric, window_size=stage_window,
            kl_stride=kl_stride)
        cutoff_cycle = max(trajectory["cycle"]) - effective_length + 1
        if cutoff_cycle <= 0:
            drop_range = indexes
            print("sequence_length + window_size is too large")
        else:
            cutoff_index = trajectory["cycle"][
                trajectory["cycle"] == cutoff_cycle + 1].index
            drop_range = list(range(cutoff_index[0], indexes[-1] + 1))
        temp.drop(drop_range, inplace=True)

    indexes = list(temp.index)
    feature_number = training_data.shape[1] - 3
    x_batch = np.zeros(
        (len(indexes), effective_length, feature_number), dtype=np.float32)
    x_basis = np.zeros(
        (len(indexes), effective_length, 1), dtype=np.float32)
    y_batch = np.zeros((len(indexes), 1), dtype=np.float32)
    all_change_points = []
    epsilon = 1e-05

    for batch_index, index in enumerate(indexes):
        y_batch[batch_index] = training_data.iloc[
            index + effective_length - 1:index + effective_length, -1].values
        x_batch[batch_index] = training_data.iloc[
            index:index + effective_length, 2:-1].values
        x_basis[batch_index] = training_data.iloc[
            index:index + effective_length, 1:2].values * epsilon
        engine_id = training_data.loc[index, "engine_id"]
        all_change_points.append(change_points_by_engine[engine_id])

    return x_batch, y_batch, x_basis, np.asarray(all_change_points, dtype=np.int64)


def Cmapss_test_batch_generator_index(test_data, sequence_length=5,is_diff=False):
    engine_ids = list(test_data["engine_id"].unique())
    if is_diff:
        sequence_length=sequence_length+1
    epsilon = 1e-05
    feature_number = test_data.shape[1] - 3

    x_batch = []
    y_batch = []
    x_basis = []

    for _id in set(test_data['engine_id']):
        test_of_one_id = test_data[test_data['engine_id'] == _id]
        # Evaluate the final window of each engine.
        if test_of_one_id.shape[0] >= sequence_length:
            x_batch.append(test_of_one_id.iloc[-sequence_length:, 2:-1].values)
            y_batch.append(test_of_one_id.iloc[-1:, -1].values)
            x_basis.append(test_of_one_id.iloc[-sequence_length:, 1:2].values * epsilon)

        else:
            num_pad = sequence_length - len(test_of_one_id)
            new_sg = test_of_one_id
            for idx in range(num_pad):
                new_sg = pd.concat([new_sg.head(1), new_sg], axis=0)

            x_batch.append(new_sg.iloc[:,2:-1].values)
            y_batch.append(new_sg.iloc[-1:, -1].values)
            x_basis.append(new_sg.iloc[:, 1:2].values * epsilon)

    return np.array(x_batch), np.array(y_batch), np.array(x_basis)


def get_cmapss_data_index(data_path,
                  Data_id,
                  flag="train",
                  sequence_length=40,
                  MAXLIFE=120,
                  is_difference=False,
                  normalization="znorm",
                  validation=0.1,
                  return_change_points=False,
                  stage_metric="KL",
                  stage_window=60,
                  kl_stride=1):

    column_name = ['engine_id', 'cycle', 'setting1', 'setting2', 'setting3', 's1', 's2', 's3',
                   's4', 's5', 's6', 's7', 's8', 's9', 's10', 's11', 's12', 's13', 's14',
                   's15', 's16', 's17', 's18', 's19', 's20', 's21']

    train_FD = pd.read_table("{}/train_{}.txt".format(data_path, Data_id), header=None, delim_whitespace=True)
    train_FD.columns = column_name

    test_FD = pd.read_table("{}/test_{}.txt".format(data_path, Data_id), header=None, delim_whitespace=True)
    test_FD.columns = column_name

    RUL_FD = pd.read_table("{}/RUL_{}.txt".format(data_path, Data_id), header=None, delim_whitespace=True)

    id = 'engine_id'
    rul = []

    for _id in set(train_FD[id]):
        trainFD_of_one_id = train_FD[train_FD[id] == _id]
        cycle_list = trainFD_of_one_id['cycle'].tolist()
        max_cycle = max(cycle_list)
        knee_point = max_cycle - MAXLIFE
        kink_RUL = []

        for i in range(0, len(cycle_list)):
            if i < knee_point:
                kink_RUL.append(MAXLIFE)

            else:
                tmp = max_cycle - i - 1
                kink_RUL.append(tmp)

        rul.extend(kink_RUL)

    train_FD["RUL"] = rul


    id = 'engine_id'
    rul = []
    for _id_test in set(test_FD[id]):
        true_rul = int(RUL_FD.iloc[_id_test - 1])
        testFD_of_one_id = test_FD[test_FD[id] == _id_test]
        cycle_list = testFD_of_one_id['cycle'].tolist()
        max_cycle = max(cycle_list) + true_rul
        knee_point = max_cycle - MAXLIFE
        kink_RUL = []
        for i in range(0, len(cycle_list)):
            if i < knee_point:
                kink_RUL.append(MAXLIFE)
            else:
                tmp = max_cycle - i - 1
                kink_RUL.append(tmp)

        rul.extend(kink_RUL)

    test_FD["RUL"] = rul


    # Use the same 14 sensors for every subset.
    col_to_drop = ['setting2','setting3','s1','s5','s6','s10','s16','s18','s19']
    train_FD = train_FD.drop(col_to_drop, axis=1)
    test_FD = test_FD.drop(col_to_drop, axis=1)

    train_FD['setting1'] = train_FD['setting1'].round(1)
    test_FD['setting1'] = test_FD['setting1'].round(1)

    grouped_train = train_FD.groupby('setting1')
    grouped_test = test_FD.groupby('setting1')

    # Fit each operating-condition scaler on the training data.
    scaler = MinMaxScaler()

    train_normalized = pd.DataFrame(columns=train_FD.columns[3:])
    test_normalized = pd.DataFrame(columns=test_FD.columns[3:])

    for train_idx, train in grouped_train:

        scaled_train = scaler.fit_transform(train.iloc[:, 3:])
        scaled_train_combine = pd.DataFrame(
            data=scaled_train,
            index=train.index,
            columns=train_FD.columns[3:])
        train_normalized = pd.concat([train_normalized, scaled_train_combine])

        for test_idx, test in grouped_test:
            if train_idx == test_idx:
                scaled_test = scaler.transform(test.iloc[:, 3:])
                scaled_test_combine = pd.DataFrame(
                    data=scaled_test,
                    index=test.index,
                    columns=test_FD.columns[3:])
                test_normalized = pd.concat([test_normalized, scaled_test_combine])

    train_normalized = train_normalized.sort_index()
    test_normalized = test_normalized.sort_index()


    train_FD.iloc[:, 3:-1]  = train_normalized.iloc[:,:]
    test_FD.iloc[:, 3:-1]  = test_normalized.iloc[:,:]

    train_FD = train_FD.drop('setting1', axis=1)
    test_FD = test_FD.drop('setting1', axis=1)

    global_input = get_global_input(train_FD.values, sequence_length, 'concat')

    if return_change_points:
        data_x, data_y, basis_x, all_change_points = (
            Cmapss_train_vali_batch_generator_index_changepoint(
                train_FD,
                sequence_length,
                is_diff=is_difference,
                stage_metric=stage_metric,
                stage_window=stage_window,
                kl_stride=kl_stride,
            )
        )
        X_train, X_vali, y_train, y_vali, B_train, B_valid, change_points_train, change_points_vali = train_test_split(
            data_x, data_y, basis_x, all_change_points,
            test_size=validation, random_state=42)
    else:
        data_x, data_y, basis_x = Cmapss_train_vali_batch_generator_index(
            train_FD, sequence_length, is_diff=is_difference)
        X_train, X_vali, y_train, y_vali, B_train, B_valid = train_test_split(
            data_x, data_y, basis_x, test_size=validation, random_state=42)
    print("the shape of X_train is:", X_train.shape)
    print("the shape of y_train is:", y_train.shape)
    print("the shape of B_train is:", B_train.shape)

    epsilon = 1e-05
    norm_index = train_normalized * epsilon

    data_x, data_y, basis_x = Cmapss_test_batch_generator_index(test_FD, sequence_length,is_diff=is_difference)

    result = (
        X_train, y_train, B_train,
        X_vali, y_vali, B_valid,
        data_x, data_y, basis_x, global_input,
    )
    if return_change_points:
        return result + (change_points_train, change_points_vali)
    return result


def kl_divergence(p, q):
    p = p / np.sum(p)
    q = q / np.sum(q)
    return entropy(p, q)

def get_global_input(train_values , sequence_length, type='mean'):

    min_num, max_num = np.min(train_values[:, 0]), np.max(train_values[:, 0])
    sample = []
    for i in range(int(min_num.tolist()), int((max_num+1).tolist())):
        sample.append(train_values[train_values[:, 0]==i])
    window_size = 60

    safe_sample = []
    for data in sample:
        kl_changes = []

        for i in range(len(data) - 2 * window_size + 1):
            window1 = data[i:i + window_size]
            window2 = data[i + window_size:i + 2 * window_size]

            hist1, bin_edges1 = np.histogram(window1, bins=10, density=True)
            hist2, bin_edges2 = np.histogram(window2, bins=10, density=True)

            kl = kl_divergence(hist1, hist2)
            kl_changes.append(kl)

        kl_changes = np.array(kl_changes)
        change_point = np.argmax(kl_changes) + window_size

        if change_point>=sequence_length:
            change_point = sequence_length
            segment = data[:change_point]
        else:
            segment = np.pad(data[:change_point], ((0, sequence_length-change_point), (0, 0)), mode='constant', constant_values=(0, 0))

        length, sensor = segment.shape
        safe_sample.append(segment.reshape((1, length, sensor)))

    if type == 'mean':
        global_sample = np.mean(np.concatenate(safe_sample, axis=0), axis=0)
        return global_sample[:, 2:-1]
    else:
        global_sample = np.concatenate(safe_sample, axis=0)
        return global_sample[:, :, 2:-1]
