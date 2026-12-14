import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def _clean(frame, features):
    frame = frame.copy()
    frame[features] = frame[features].replace([np.inf, -np.inf], np.nan)
    for system in frame.system.unique():
        mask = frame.system == system
        frame.loc[mask, features] = frame.loc[mask, features].fillna(
            frame.loc[mask, features].median().fillna(0.0)
        )
    return frame


def profiles(frame, config):
    features = config["features"]
    frame = _clean(frame, features)
    rows = []
    for (system, label), group in frame.groupby(["system", "label"]):
        rows.append({"system": system, "label": int(label), **{
            feature: float(group[feature].mean()) for feature in features
        }})
    return pd.DataFrame(rows)


def vectors(profile_table, config):
    features = config["features"]
    boundaries = config["responses"]["boundaries"]
    indexed = profile_table.set_index(["system", "label"])[features]
    scales = profile_table.attrs.get("pooled_scales")
    rows = []
    for boundary, levels in boundaries.items():
        low, high = levels
        for system in sorted(profile_table.system.astype(str).unique()):
            delta = indexed.loc[(system, high)] - indexed.loc[(system, low)]
            if scales is not None:
                delta = delta / np.maximum(
                    scales.loc[system].to_numpy(float),
                    config["statistics"]["numeric_epsilon"],
                )
            rows.append({"system": system, "boundary": boundary, **delta.to_dict()})
    return pd.DataFrame(rows)


def similarity(response_table, config):
    features = config["features"]
    rows = []
    for boundary, group in response_table.groupby("boundary", sort=False):
        values = group.set_index("system")[features]
        systems = sorted(values.index.astype(str))
        matrix = values.loc[systems].to_numpy(float)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        cosine = (matrix @ matrix.T) / np.maximum(norms @ norms.T,
                                                   config["statistics"]["numeric_epsilon"])
        for source_index, source in enumerate(systems):
            for target_index, target in enumerate(systems):
                if source != target:
                    rows.append({"source": source, "target": target,
                                 "boundary": boundary,
                                 "kappa": float(cosine[source_index, target_index])})
    return pd.DataFrame(rows)


def groups(response_table, config):
    features = config["features"]
    cutoff = config["responses"]["cluster_distance_cutoff"]
    epsilon = config["statistics"]["numeric_epsilon"]
    rows = []
    for boundary, group in response_table.groupby("boundary", sort=False):
        systems = sorted(group.system.astype(str))
        matrix = group.set_index("system").loc[systems, features].to_numpy(float)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        units = matrix / np.maximum(norms, epsilon)
        distance = 1.0 - np.clip(units @ units.T, -1.0, 1.0)
        np.fill_diagonal(distance, 0.0)
        labels = fcluster(
            linkage(squareform(distance, checks=False), method="average"),
            t=cutoff, criterion="distance"
        )
        rows.extend({"system": system, "boundary": boundary, "cluster": int(label)}
                    for system, label in zip(systems, labels))
    return pd.DataFrame(rows)


def analyze_responses(frame, config):
    profile_table = profiles(frame, config)
    features = config["features"]
    scales = {}
    clean_frame = _clean(frame, features)
    for system, group in clean_frame.groupby("system"):
        scales[system] = group[features].std(ddof=1).replace(
            0.0, np.nan
        ).fillna(1.0)
    profile_table.attrs["pooled_scales"] = pd.DataFrame.from_dict(
        scales, orient="index"
    )[features]
    response_table = vectors(profile_table, config)
    group_table = groups(response_table, config)
    similarity_table = similarity(response_table, config)
    return group_table, response_table, similarity_table
