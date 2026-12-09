import hashlib
import json
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

POINTS = 32768
CACHE_VERSION = 1


def fixed_cycle_index(raw_end_offsets, scale):
    """Scale the zero-based acquisition cycle of the last observed sample."""
    return ((np.asarray(raw_end_offsets, dtype=np.int64) - 1) // POINTS) / scale


def load_bearing(root, cache_root, bearing, features, sampling, source_signature):
    key = hashlib.sha256(json.dumps([CACHE_VERSION, str(Path(root).resolve()),
                                    bearing, features, sampling, source_signature]).encode()).hexdigest()[:20]
    path = Path(cache_root) / (bearing + "_" + key + ".npz")
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            return {k: saved[k].copy() for k in saved.files}
    files = sorted((Path(root) / bearing).glob("*.csv"), key=lambda p: int(p.stem))
    streams = []
    for file in files:
        frame = pd.read_csv(file, usecols=["Horizontal_vibration_signals",
                                          "Vertical_vibration_signals"])
        if len(frame) != POINTS:
            raise ValueError("{} must have {} rows".format(file, POINTS))
        vibration = np.sqrt(np.square(frame["Horizontal_vibration_signals"].to_numpy())
                            + np.square(frame["Vertical_vibration_signals"].to_numpy()))
        if not np.isfinite(vibration).all():
            raise ValueError("Nonfinite vibration values in {}".format(file))
        streams.append(vibration)
    vibration = np.concatenate(streams)
    segment_count = len(files) * (POINTS // features)
    segment_ids = np.arange(0, segment_count, sampling, dtype=np.int64)
    starts = segment_ids * features
    ends = starts + features
    x = vibration[starts[:, None] + np.arange(features)[None, :]]
    # Cap the label index at the last recorded cycle.
    label_cycle = np.minimum(ends // POINTS, len(files) - 1)
    result = {"x": x, "raw_ends": ends, "raw_rul": len(files) - 1 - label_cycle,
              "files": np.array(len(files)), "count": np.array(len(vibration)),
              "mean": np.array(vibration.mean()), "variance": np.array(vibration.var())}
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temporary file so concurrent runs only read complete caches.
    temporary = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **result)
        if not path.exists():
            try:
                temporary.replace(path)
            except PermissionError:
                if not path.exists():
                    raise
    finally:
        temporary.unlink(missing_ok=True)
    return result


def training_normalization(records, train_bearings):
    counts = np.array([int(records[b]["count"]) for b in train_bearings])
    means = np.array([float(records[b]["mean"]) for b in train_bearings])
    variances = np.array([float(records[b]["variance"]) for b in train_bearings])
    mean = float(np.average(means, weights=counts))
    variance = float(np.average(variances + (means - mean)**2, weights=counts))
    std = float(np.sqrt(variance))
    if not np.isfinite(std) or std <= 0:
        raise ValueError("Training vibration standard deviation must be positive")
    return mean, std


class BearingWindows(Dataset):
    """Slice windows on demand from per-bearing trajectories."""

    def __init__(self, records, bearings, mean, std, cfg, training, classify):
        from utils.stage_change import calculate_array_change_points
        t = cfg["training"]
        self.length = t["input_length"]
        self.classify = classify
        self.trajectories = {}
        self.references = []
        self.max_life = None
        for bearing in bearings:
            record = records[bearing]
            x = (record["x"] - mean) / std
            positions = fixed_cycle_index(record["raw_ends"], cfg["cycle_scale"])
            raw_y = record["raw_rul"].astype(np.float64)
            if len(x) < self.length:
                raise ValueError("{} has fewer samples than input_length".format(bearing))
            if training:
                cap = int((int(record["files"]) - 1) * 0.8)
                if cap < 1:
                    raise ValueError("Training bearing has too few capture cycles")
                y = np.minimum(raw_y, cap) / cap
            else:
                # Use the test cap only for scoring.
                self.max_life = int(float(raw_y.max()) * t["rate"])
                if self.max_life < 1:
                    raise ValueError("Test max_life must be positive")
                y = np.minimum(raw_y, self.max_life)
            points = None
            if classify:
                points = calculate_array_change_points(
                    x, positions, stage_metric=t["stage_metric"],
                    window_size=t["stage_window"], kl_stride=t.get("kl_stride", 1))
            self.trajectories[bearing] = (x, positions, y, points)
            self.references.extend((bearing, start) for start in
                                   range(0, len(x) - self.length + 1, t["s"]))

    def __len__(self):
        return len(self.references)

    def __getitem__(self, index):
        bearing, start = self.references[index]
        x, positions, y, points = self.trajectories[bearing]
        end = start + self.length
        item = (x[start:end], positions[start:end, None], y[end - 1:end])
        return item + (points,) if self.classify else item


def build_datasets(records, fold, cfg, classify):
    from torch.utils.data import Subset
    mean, std = training_normalization(records, fold["train_bearings"])
    source = BearingWindows(records, fold["train_bearings"], mean, std, cfg,
                            training=True, classify=classify)
    train_ids, val_ids = train_test_split(
        np.arange(len(source)), test_size=cfg["training"]["validation"],
        random_state=cfg["training"]["split_seed"])
    test = BearingWindows(records, [fold["test_bearing"]], mean, std, cfg,
                          training=False, classify=False)
    info = {**fold, "cycle_scale": cfg["cycle_scale"], "cycle_unit": "acquisition interval (1 min)",
            "normalization_fit_bearings": fold["train_bearings"],
            "vibration_mean": mean, "vibration_std": std,
            "train_windows": len(train_ids), "validation_windows": len(val_ids),
            "test_windows": len(test), "test_label_max_life": test.max_life,
            "validation_policy": "legacy random window split; training bearings only",
            "split_seed": cfg["training"]["split_seed"],
            "test_cycle_index_range": [float(test.trajectories[fold["test_bearing"]][1].min()),
                                       float(test.trajectories[fold["test_bearing"]][1].max())]}
    return Subset(source, train_ids), Subset(source, val_ids), test, info
