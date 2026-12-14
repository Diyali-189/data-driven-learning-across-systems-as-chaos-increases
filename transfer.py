import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler


def _fit_source(frame, source, config):
    features = config["features"]
    settings = config["transfer"]
    train = frame[frame.system == source]
    values = train[features].replace([np.inf, -np.inf], np.nan)
    fill = values.median().fillna(0.0)
    scaler = StandardScaler().fit(values.fillna(fill))
    x = scaler.transform(values.fillna(fill))
    y = train.label.to_numpy(int)
    counts = train.groupby("label").size().reindex([0, 1, 2], fill_value=0)
    sample_weights = np.asarray([
        1.0 / max(int(counts[label]), 1) for label in y
    ])
    sample_weights /= sample_weights.mean()
    penalty = settings["l2_penalty"]
    clip = settings["logit_clip"]
    dimension = len(features)

    def unpack(parameters):
        weight = parameters[:dimension]
        first = parameters[dimension]
        gap = np.log1p(np.exp(parameters[dimension + 1]))
        return weight, first, first + gap

    def objective(parameters):
        weight, first, second = unpack(parameters)
        score = x @ weight
        first_score = np.clip(score - first, -clip, clip)
        second_score = np.clip(score - second, -clip, clip)
        loss = np.logaddexp(0, first_score) - (y > 0) * first_score
        loss += np.logaddexp(0, second_score) - (y > 1) * second_score
        return float(np.average(loss, weights=sample_weights)
                     + penalty * np.dot(weight, weight))

    result = minimize(
        objective,
        np.zeros(dimension + 2),
        method="L-BFGS-B",
        options={"maxiter": settings["optimizer_max_iterations"]},
    )
    weight, _, _ = unpack(result.x)
    return scaler, weight, fill


def transfer_pairs(frame, group_table, config):
    boundaries = config["responses"]["boundaries"]
    systems = sorted(frame.system.astype(str).unique())
    rows = []
    for source in systems:
        scaler, weight, fill = _fit_source(frame, source, config)
        for target in systems:
            if source == target:
                continue
            target_frame = frame[frame.system == target].copy()
            target_frame["score"] = scaler.transform(
                target_frame[config["features"]].fillna(fill)
            ) @ weight
            for boundary, levels in boundaries.items():
                low, high = levels
                subset = target_frame[target_frame.label.isin([low, high])]
                auc = roc_auc_score(
                    (subset.label == high).astype(int), subset.score
                )
                source_group = group_table.query(
                    "boundary == @boundary and system == @source"
                ).cluster.iloc[0]
                target_group = group_table.query(
                    "boundary == @boundary and system == @target"
                ).cluster.iloc[0]
                rows.append({"source": source, "target": target,
                             "boundary": boundary, "auroc": float(auc),
                             "same_group": int(source_group == target_group)})
    return pd.DataFrame(rows)


def evaluate_transfer(pairs, config):
    evaluation = config["evaluation"]
    bootstrap_count = evaluation["bootstrap_count"]
    rng = np.random.default_rng(config["seed"])
    rows = []
    for boundary, part in pairs.groupby("boundary", sort=False):
        target_values = []
        for _, target_part in part.groupby("target"):
            same = target_part[target_part.same_group == 1].auroc
            different = target_part[target_part.same_group == 0].auroc
            if len(same) and len(different):
                target_values.append(float(same.mean() - different.mean()))
        values = np.asarray(target_values)
        draws = np.asarray([
            values[rng.integers(0, len(values), len(values))].mean()
            for _ in range(bootstrap_count)
        ])
        rows.append({
            "boundary": boundary,
            "same_group_advantage": float(values.mean()),
            "bootstrap_low": float(np.quantile(draws, evaluation["lower_quantile"])),
            "bootstrap_high": float(np.quantile(draws, evaluation["upper_quantile"])),
            "n_targets": len(values),
            "all_pairs_auroc": float(part.auroc.mean()),
        })
    return pd.DataFrame(rows)
