from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.special import digamma, gamma
from sklearn.neighbors import NearestNeighbors


def _settings(config):
    return config["statistics"]


def _entropy(values, settings):
    bins = settings["entropy_bins"]
    lower, upper = settings["entropy_range"]
    counts, edges = np.histogram(values, bins=np.linspace(lower, upper, bins + 1))
    probabilities = counts.astype(float) / max(counts.sum(), 1)
    occupied = probabilities > 0
    return float(-np.sum(probabilities[occupied] * np.log(
        probabilities[occupied] / np.diff(edges)[occupied])))


def _knn_entropy(values, settings):
    values = np.asarray(values, dtype=float)
    if values.ndim == 1:
        values = values[:, None]
    values = values[np.all(np.isfinite(values), axis=1)]
    count, dimension = values.shape
    neighbors = settings["knn_neighbors"]
    epsilon = settings["numeric_epsilon"]
    if count <= neighbors + 1 or dimension == 0:
        return float("nan")
    distances = NearestNeighbors(n_neighbors=neighbors + 1).fit(values).kneighbors(
        values, return_distance=True
    )[0][:, -1]
    volume = np.pi ** (dimension / 2) / gamma(dimension / 2 + 1)
    return float(digamma(count) - digamma(neighbors) + np.log(volume)
                 + dimension * np.mean(np.log(2 * distances + epsilon)))


def _permutation_entropy(values, settings):
    order = settings["permutation_order"]
    patterns = np.asarray([
        np.argsort(values[index:index + order], kind="stable")
        for index in range(len(values) - order + 1)
    ])
    _, counts = np.unique(patterns, axis=0, return_counts=True)
    probabilities = counts / counts.sum()
    return float(-np.sum(probabilities * np.log(probabilities))
                 / np.log(math.factorial(order)))


def _dfa(values, settings):
    profile = np.cumsum(values - np.mean(values))
    scales, fluctuations = [], []
    epsilon = settings["numeric_epsilon"]
    for scale in settings["dfa_scales"]:
        count = len(profile) // scale
        if count < settings["min_dfa_segments"]:
            continue
        time = np.arange(scale)
        rms = []
        for segment in profile[:count * scale].reshape(count, scale):
            coefficients = np.polyfit(time, segment, 1)
            rms.append(np.sqrt(np.mean(
                (segment - np.polyval(coefficients, time)) ** 2)))
        value = np.mean(rms)
        if value > epsilon:
            scales.append(scale)
            fluctuations.append(value)
    if len(scales) < 2:
        return 0.5
    return float(np.polyfit(np.log(scales), np.log(fluctuations), 1)[0])


def window_features(window, trajectory_sd, config):
    settings = _settings(config)
    features = config["features"]
    window = np.asarray(window, dtype=float)
    floor = settings["standard_deviation_floor"]
    epsilon = settings["numeric_epsilon"]
    normalized = (window - window.mean(0)) / np.maximum(window.std(0), floor)
    values = {}
    for lag in settings["lags"]:
        increments = normalized[lag:] - normalized[:-lag]
        values[f"variogram_{lag}"] = float(np.mean(np.var(increments, axis=0)))
        correlations = [
            np.corrcoef(normalized[:-lag, channel], normalized[lag:, channel])[0, 1]
            for channel in range(normalized.shape[1])
            if np.var(normalized[:, channel]) > epsilon
        ]
        values[f"acf_{lag}"] = float(np.nanmean(correlations)) if correlations else 0.0
    values["dfa_alpha"] = float(np.mean([
        _dfa(normalized[:, channel], settings)
        for channel in range(normalized.shape[1])
    ]))
    values["permutation_entropy"] = float(np.mean([
        _permutation_entropy(normalized[:, channel], settings)
        for channel in range(normalized.shape[1])
    ]))
    covariance = np.cov(normalized, rowvar=False)
    if normalized.shape[1] == 1:
        covariance = np.array([[settings["single_channel_covariance"]]])
    eigenvalues = np.maximum(np.linalg.eigvalsh(covariance), 0.0)
    values["covariance_top_fraction"] = float(
        eigenvalues[-1] / max(eigenvalues.sum(), epsilon)
    )
    values["relative_spread"] = float(np.mean(
        window.std(0) / np.maximum(trajectory_sd, floor)
    ))
    values["window_entropy"] = float(np.mean([
        _entropy(normalized[:, channel], settings)
        for channel in range(normalized.shape[1])
    ]))
    subsample = settings["knn_subsample_stride"]
    values["joint_knn_entropy"] = _knn_entropy(normalized[::subsample], settings)
    return {feature: values[feature] for feature in features}


def extract_features(config):
    manifest = pd.read_parquet(config["input"]["manifest"])
    window_size = config["window"]["size"]
    stride = config["window"]["stride"]
    trajectory_key = config["input"]["trajectory_key"]
    floor = _settings(config)["standard_deviation_floor"]
    rows = []
    for item in manifest.itertuples(index=False):
        with np.load(Path(item.path), allow_pickle=True) as data:
            trajectory = np.asarray(data[trajectory_key], dtype=float)
        if trajectory.ndim == 1:
            trajectory = trajectory[:, None]
        trajectory_sd = np.maximum(trajectory.std(axis=0), floor)
        for start in range(0, len(trajectory) - window_size + 1, stride):
            window = trajectory[start:start + window_size]
            rows.append({
                **window_features(window, trajectory_sd, config),
                "system": str(item.system),
                "label": int(item.label),
                "trajectory_id": str(item.trajectory_id),
                "window_start": int(start),
            })
    result = pd.DataFrame(rows, columns=[
        *config["features"], "system", "label", "trajectory_id", "window_start"
    ])
    output = Path(config["output"]["features"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output, index=False)
    return result
