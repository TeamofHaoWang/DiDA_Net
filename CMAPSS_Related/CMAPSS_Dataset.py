from torch.utils.data import Dataset


class CMAPSSData_index(Dataset):

    def __init__(self, data_x, basis_x, data_y):
        self.data_x = data_x
        self.data_y = data_y
        self.basis_x = basis_x
        self.data_channel = data_x.shape[2]

    def __getitem__(self, index):
        sample_x = self.data_x[index]
        basis_x = self.basis_x[index]
        sample_y = self.data_y[index]

        return sample_x, basis_x, sample_y

    def __len__(self):
        return len(self.data_x)


class CMAPSSData_index_point(Dataset):
    """Return each window with its sensor-wise change points."""

    def __init__(self, data_x, basis_x, data_y, change_points):
        if len(data_x) != len(change_points):
            raise ValueError("data_x and change_points must contain the same number of samples")
        self.data_x = data_x
        self.data_y = data_y
        self.basis_x = basis_x
        self.change_points = change_points
        self.data_channel = data_x.shape[2]

    def __getitem__(self, index):
        return (
            self.data_x[index],
            self.basis_x[index],
            self.data_y[index],
            self.change_points[index],
        )

    def __len__(self):
        return len(self.data_x)
