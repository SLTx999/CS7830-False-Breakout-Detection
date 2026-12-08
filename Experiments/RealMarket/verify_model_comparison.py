"""Check saved model choices, event alignment, metrics, curves and intervals."""

import argparse
import json
from math import isclose
from pathlib import Path

import numpy as np
import pandas as pd
from build_events import FEATURES, ROOT, file_hash, write_json
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

MODELS = ("logistic", "random_forest", "gradient_boosting")
KEYS = ["event_id", "ticker", "event_date", "outcome_date", "is_false"]


def load(path):
    return json.loads(path.read_text())


def check(condition, field):
    if not condition:
        raise ValueError(f"Model comparison check failed for {field}")


def near(actual, expected, field):
    check(isclose(actual, expected, rel_tol=0, abs_tol=1e-12), field)


def verify(events, baseline, comparison):
    checksums = load(comparison / "output_checksums.json")
    members = {
        "comparison_policy.json",
        "validation_predictions.csv",
        "test_predictions.csv",
        "test_curves.json",
        "results.json",
    }
    check(set(checksums) == members, "comparison member list")
    check(
        {p.name for p in comparison.iterdir()} == members | {"output_checksums.json"},
        "comparison files",
    )
    for member, digest in checksums.items():
        check(file_hash(comparison / member) == digest, member)
    policy = load(comparison / "comparison_policy.json")
    result = load(comparison / "results.json")
    baseline_policy = load(baseline / "frozen_model.json")
    for field, path in (
        ("event_manifest_sha256", events / "event_inputs.json"),
        ("protocol_sha256", ROOT / "ModelComparisonProtocol.md"),
        ("logistic_config_sha256", baseline / "frozen_model.json"),
    ):
        check(policy[field] == file_hash(path), field)
    check(policy["features"] == list(FEATURES), "predictor list")
    check(
        baseline_policy["input_sha256"] == load(events / "event_inputs.json"),
        "original event inputs",
    )
    for name in ("logistic", "budget"):
        check(policy["cutoffs"][name] == baseline_policy["cutoffs"][name], name)
    for name, fit in policy["ensembles"].items():
        selected = max(
            fit["candidates"],
            key=lambda row: (row["average_precision"], -row["params"]["max_depth"]),
        )
        check(selected["params"] == fit["selected"], name)
        near(
            selected["average_precision"],
            result["validation"][name]["average_precision"],
            name,
        )
    budget = policy["validation_rule_alerts"]
    check(budget == baseline_policy["validation_rule_alerts"], "validation budget")
    counts = {}
    for split in ("validation", "test"):
        events_path = events / f"{split}.csv.gz"
        check(
            file_hash(events_path) == baseline_policy["input_sha256"][events_path.name],
            split,
        )
        ledger = pd.read_csv(events_path, usecols=KEYS)
        saved = pd.read_csv(
            comparison / f"{split}_predictions.csv", float_precision="round_trip"
        )
        original = pd.read_csv(
            baseline / f"{split}_predictions.csv", float_precision="round_trip"
        )
        pd.testing.assert_frame_equal(ledger[KEYS], saved[KEYS])
        pd.testing.assert_frame_equal(
            original[KEYS + ["prob_logistic"]], saved[KEYS + ["prob_logistic"]]
        )
        counts[split] = len(saved)
        y = saved["is_false"].to_numpy()
        for name, (column, cutoff) in policy["cutoffs"].items():
            scores = saved[f"prob_{column}"].to_numpy()
            row = result[split][name]
            check(
                np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all(),
                name,
            )
            predicted = scores >= cutoff
            matrix = confusion_matrix(y, predicted, labels=[0, 1])
            tn, fp, fn, tp = matrix.ravel()
            check(row["confusion"] == dict(tn=tn, fp=fp, fn=fn, tp=tp), name)
            check(
                row["alerts"] == tp + fp
                and row["n"] == len(y)
                and row["positive"] == y.sum(),
                name,
            )
            reconstructed = {
                "threshold": cutoff,
                "prevalence": y.mean(),
                "precision": tp / max(tp + fp, 1),
                "recall": tp / (tp + fn),
                "f1": 2 * tp / (2 * tp + fp + fn),
                "average_precision": average_precision_score(y, scores),
                "roc_auc": roc_auc_score(y, scores),
            }
            for key, value in reconstructed.items():
                near(row[key], value, f"{split} {name} {key}")
            if split != "validation":
                continue
            observations = pd.DataFrame({"score": scores, "failure": y})
            groups = observations.groupby("score")["failure"].agg(["count", "sum"])
            cumulative = groups.sort_index(ascending=False).cumsum()
            if name == "budget" or name.endswith("_budget"):
                within_budget = cumulative["count"] <= budget
                expected = cumulative.index[within_budget][-1]
            else:
                f1 = 2 * cumulative["sum"] / (cumulative["count"] + y.sum())
                expected = f1.idxmax()
            near(cutoff, expected, f"{name} validation selection")

    curves = load(comparison / "test_curves.json")
    for name in MODELS:
        precision, recall, _ = precision_recall_curve(y, saved[f"prob_{name}"])
        np.testing.assert_allclose(
            curves[name]["precision"], precision[:-1][::-1], rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            curves[name]["recall"], recall[:-1][::-1], rtol=0, atol=1e-12
        )

    month_index, months = pd.factorize(saved["event_date"].str.slice(0, 7), sort=True)
    for name, interval in result["test_ap_differences_vs_logistic"].items():
        check(
            len(months) == 12
            and months.tolist() == interval["months"]
            and interval["draws"] == 499,
            name,
        )
        candidate = saved[f"prob_{name}"]
        logistic = saved["prob_logistic"]
        rng = np.random.default_rng(interval["seed"])
        gains = []
        for _ in range(interval["draws"]):
            draw = rng.integers(0, len(months), size=len(months))
            weights = np.bincount(draw, minlength=len(months))[month_index]
            candidate_ap = average_precision_score(y, candidate, sample_weight=weights)
            logistic_ap = average_precision_score(y, logistic, sample_weight=weights)
            gains.append(candidate_ap - logistic_ap)
        near(
            interval["difference"],
            average_precision_score(y, candidate)
            - average_precision_score(y, logistic),
            name,
        )
        bounds = np.quantile(gains, [0.025, 0.975])
        for key, bound in zip(("lower", "upper"), bounds, strict=True):
            near(interval[key], bound, f"{name} {key}")
    return {
        "events": counts,
        "models": list(MODELS),
        "score_rows_checked": len(MODELS) * sum(counts.values()),
        "cutoff_metric_records_checked": len(policy["cutoffs"]) * len(counts),
        "paired_month_resamples_checked": sum(
            row["draws"] for row in result["test_ap_differences_vs_logistic"].values()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    receipt = verify(args.events, args.baseline, args.comparison)
    write_json(args.receipt, receipt)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
