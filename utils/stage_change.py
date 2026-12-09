import numpy as np
from scipy.stats import entropy


SUPPORTED_STAGE_METRICS = ("KL", "RMS", "WASSERSTEIN", "KURTOSIS")


def _window_pearson_kurtosis(windows):
    windows = np.asarray(windows, dtype=np.float64)
    result = np.full(windows.shape[0], np.nan, dtype=np.float64)
    if windows.shape[1] < 4:
        return result

    centered = windows - np.mean(windows, axis=1, keepdims=True)
    second_moment = np.mean(centered ** 2, axis=1)
    fourth_moment = np.mean(centered ** 4, axis=1)
    valid = (
        (second_moment > 0)
        & np.isfinite(second_moment)
        & np.isfinite(fourth_moment)
    )
    result[valid] = fourth_moment[valid] / second_moment[valid] ** 2
    return result


def calculate_array_change_points(values, positions, stage_metric="KL", window_size=60,
                                  kl_stride=1):
    """Find one change point per feature in a [time, feature] array.

    Return points in the same coordinates as positions.
    """
    values = np.asarray(values)
    positions = np.asarray(positions).reshape(-1)
    if values.ndim != 2:
        raise ValueError(f"values must have shape [time, feature], got {values.shape}")
    if len(values) != len(positions):
        raise ValueError("values and positions must have the same time length")
    if len(values) < 2:
        raise ValueError("At least two trajectory points are required")

    stage_metric = stage_metric.upper()
    if stage_metric not in SUPPORTED_STAGE_METRICS:
        choices = ", ".join(SUPPORTED_STAGE_METRICS)
        raise ValueError(f"stage_metric must be one of: {choices}")
    window_size = int(window_size)
    if window_size < 1:
        raise ValueError("window_size must be a positive integer")
    if kl_stride < 1:
        raise ValueError("kl_stride must be a positive integer")

    # Shrink the window when the trajectory cannot fit two full windows.
    effective_window = min(window_size, len(values) // 2)
    effective_window = max(effective_window, 1)

    if stage_metric == "RMS":
        squared = np.square(values, dtype=np.float64)
        cumulative = np.vstack((
            np.zeros((1, values.shape[1]), dtype=np.float64),
            np.cumsum(squared, axis=0),
        ))
        window_sums = cumulative[effective_window:] - cumulative[:-effective_window]
        comparison_count = len(values) - 2 * effective_window + 1
        left_rms = np.sqrt(window_sums[:comparison_count] / effective_window)
        right_rms = np.sqrt(
            window_sums[effective_window:effective_window + comparison_count]
            / effective_window
        )
        change_indices = (
            np.argmax(np.abs(right_rms - left_rms), axis=0) + effective_window)
        return positions[change_indices].astype(np.float64, copy=False)

    if stage_metric in ("WASSERSTEIN", "KURTOSIS"):
        comparison_count = len(values) - 2 * effective_window + 1
        change_indices = []

        for feature_index in range(values.shape[1]):
            trajectory = np.asarray(values[:, feature_index], dtype=np.float64)
            if not np.isfinite(trajectory).all():
                raise ValueError(
                    f"Feature {feature_index} contains nonfinite values"
                )
            windows = np.lib.stride_tricks.sliding_window_view(
                trajectory, effective_window
            )

            if stage_metric == "WASSERSTEIN":
                # For equally weighted samples, W1 is the mean distance between sorted values.
                sorted_windows = np.sort(windows, axis=1)
                scores = np.mean(
                    np.abs(
                        sorted_windows[
                            effective_window:effective_window + comparison_count
                        ]
                        - sorted_windows[:comparison_count]
                    ),
                    axis=1,
                )
            else:
                kurtosis = _window_pearson_kurtosis(windows)
                scores = np.abs(
                    kurtosis[
                        effective_window:effective_window + comparison_count
                    ]
                    - kurtosis[:comparison_count]
                )

            finite = np.isfinite(scores)
            if not finite.any():
                raise ValueError(
                    f"No valid {stage_metric} change-point score for feature "
                    f"{feature_index}; KURTOSIS requires nonconstant windows "
                    "containing at least four samples"
                )
            finite_indices = np.flatnonzero(finite)
            best_start = finite_indices[int(np.argmax(scores[finite]))]
            change_indices.append(best_start + effective_window)

        return positions[np.asarray(change_indices)].astype(
            np.float64, copy=False
        )

    change_points = []

    for feature_index in range(values.shape[1]):
        trajectory = values[:, feature_index]
        scores = []
        starts = range(0, len(trajectory) - 2 * effective_window + 1, kl_stride)
        for start in starts:
            left = trajectory[start:start + effective_window]
            right = trajectory[start + effective_window:start + 2 * effective_window]
            left_hist, _ = np.histogram(left, bins=10, density=True)
            right_hist, _ = np.histogram(right, bins=10, density=True)
            score = entropy(left_hist + 1e-10, right_hist + 1e-10)
            scores.append(score)

        change_index = starts[int(np.argmax(np.asarray(scores)))] + effective_window
        change_points.append(float(positions[change_index]))

    return np.asarray(change_points, dtype=np.float64)
