"""Fit and evaluate the frozen real-market breakout protocol using local files."""

import argparse
import json
from dataclasses import asdict, dataclass
from operator import itemgetter as _itemgetter
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd
from build_events import FEATURES, HORIZON, PARTITIONS, RAW, ROOT, file_hash, write_json

PENALTIES = (0.01, 0.05, 0.2)
TOLERANCE = 1e-7
ITERATIONS = 5000
DRAWS = 499
SEED = 783120


def read_events(source, split, manifest):
    name = f"{split}.csv.gz"
    path = source / name
    if file_hash(path) != manifest[name]:
        raise ValueError(f"Input checksum differs for {split}")
    frame = pd.read_csv(path, float_precision="round_trip")
    first, last = PARTITIONS[split]
    valid_labels = frame["outcome_close"].lt(frame["resistance"]).astype(int)
    if (
        frame["event_id"].duplicated().any()
        or not frame["event_id"].eq(frame["ticker"] + "/" + frame["event_date"]).all()
        or not np.isfinite(frame[list(FEATURES)].to_numpy(dtype=float)).all()
        or not frame["outcome_date"].gt(frame["event_date"]).all()
        or not frame["is_false"].eq(valid_labels).all()
        or not frame["breakout_close"].gt(frame["resistance"]).all()
        or set(frame["is_false"]) != {0, 1}
    ):
        raise ValueError(f"{split} has an invalid model input or label")
    for column in ("event_date", "outcome_date"):
        years = pd.to_datetime(frame[column], format="%Y-%m-%d").dt.year
        if not years.between(first, last).all():
            raise ValueError(f"{split} crosses its permitted dates")
    return frame


def labels(frame):
    return frame["is_false"].to_numpy(dtype=np.int64)


def fixed_rule(frame):
    return np.where(
        frame["volume_ratio"].lt(1.2) & frame["spy_5d_pct"].le(0), 0.65, 0.35
    )


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -700, 700)))


@dataclass(frozen=True)
class Model:
    features: tuple
    center: list
    scale: list
    weights: list
    intercept: float
    l2: float
    iterations: int

    def scores(self, frame):
        features = frame[list(self.features)].to_numpy(dtype=float)
        standardized = (features - self.center) / self.scale
        logit = standardized @ self.weights + self.intercept
        return sigmoid(logit)


def fit(frame, features, l2):
    x = frame[list(features)].to_numpy(dtype=float)
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    design = np.column_stack((np.ones(len(x)), (x - center) / scale))
    target = labels(frame)
    # The standardized design's trace bounds its maximum logistic curvature.
    step = 1 / (0.25 * design.shape[1] + l2)
    weights = np.zeros(design.shape[1])
    penalty = np.array([0, *(l2 for _ in features)])
    for iteration in range(1, ITERATIONS + 1):
        residual = sigmoid(design @ weights) - target
        gradient = (design.T @ residual) / len(x) + penalty * weights
        if np.max(np.abs(gradient)) <= TOLERANCE:
            return Model(
                features,
                center.tolist(),
                scale.tolist(),
                weights[1:].tolist(),
                float(weights[0]),
                l2,
                iteration,
            )
        weights -= step * gradient
    raise ValueError(f"Logistic regression did not converge at L2={l2}")


class Ranked:
    def __init__(self, y, scores):
        if len(y) != len(scores) or not len(y) or not np.isfinite(scores).all():
            raise ValueError("Ranking requires finite scores and matching labels")
        self.order = np.argsort(-scores, kind="stable")
        self.labels = y[self.order]
        ordered_scores = scores[self.order]
        score_changes = np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1])
        self.ends = np.r_[score_changes, len(y) - 1]
        self.thresholds = ordered_scores[self.ends]

    def totals(self, weights=None):
        ordered_weights = (
            np.ones_like(self.labels) if weights is None else weights[self.order]
        )
        alerts = np.cumsum(ordered_weights)[self.ends]
        hits = np.cumsum(self.labels * ordered_weights)[self.ends]
        return alerts, hits

    def curve(self, weights=None):
        alerts, hits = self.totals(weights)
        positives = hits[-1]
        negatives = alerts[-1] - hits[-1]
        if not positives or not negatives:
            raise ValueError("Ranking requires both classes")
        # A bootstrap draw can give the highest score groups zero weight.
        precision = np.divide(
            hits, alerts, out=np.zeros_like(alerts, dtype=float), where=alerts > 0
        )
        recall = hits / positives
        fpr = (alerts - hits) / negatives
        recall_steps = np.diff(np.r_[0.0, recall])
        ap = float(np.dot(precision, recall_steps))
        auc = float(np.trapezoid(np.r_[0.0, recall], np.r_[0.0, fpr]))
        return ap, auc, recall, precision

    def f1_threshold(self):
        alerts, hits = self.totals()
        f1 = 2 * hits / (alerts + hits[-1])
        return float(self.thresholds[np.argmax(f1)])

    def budget_threshold(self, maximum):
        alerts, _ = self.totals()
        within_budget = np.flatnonzero(alerts <= maximum)
        if not len(within_budget):
            raise ValueError(
                "Validation budget is smaller than the highest score group"
            )
        return float(self.thresholds[within_budget[-1]])


def choose_model(train, validation, features):
    candidates = []
    for penalty in PENALTIES:
        model = fit(train, features, penalty)
        ranked = Ranked(labels(validation), model.scores(validation))
        ap, _, _, _ = ranked.curve()
        candidates.append((ap, penalty, model))
    _, _, selected = max(candidates, key=_itemgetter(0, 1))
    trials = [
        {"l2": penalty, "average_precision": ap, "iterations": model.iterations}
        for ap, penalty, model in candidates
    ]
    return selected, trials


def stats(y, scores, cutoff, ranked):
    predicted = scores >= cutoff
    tp = int(y[predicted].sum())
    fp = int(predicted.sum() - y[predicted].sum())
    positives = int(y.sum())
    tn = len(y) - positives - fp
    fn = positives - tp
    ap, auc, _, _ = ranked.curve()

    def fraction(numerator, denominator):
        return numerator / denominator if denominator else 0.0

    return {
        "n": len(y),
        "positive": positives,
        "prevalence": positives / len(y),
        "average_precision": ap,
        "roc_auc": auc,
        "threshold": cutoff,
        "alerts": tp + fp,
        "precision": fraction(tp, tp + fp),
        "recall": fraction(tp, positives),
        "f1": fraction(2 * tp, 2 * tp + fp + fn),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }


def evaluate(frame, models, policy):
    y = labels(frame)
    scores = {name: model.scores(frame) for name, model in models.items()}
    scores["rule"] = fixed_rule(frame)
    scores["prevalence"] = np.full(len(y), policy["training_prevalence"])
    ranking = {name: Ranked(y, score) for name, score in scores.items()}
    summaries = {
        name: stats(y, scores[column], threshold, ranking[column])
        for name, (column, threshold) in policy["cutoffs"].items()
    }
    predictions = frame[
        ["event_id", "ticker", "event_date", "outcome_date", "is_false"]
    ].copy()
    for name, score in scores.items():
        predictions[f"prob_{name}"] = score
    return summaries, predictions, ranking


def monthly_bootstrap(dates, ranking, candidate="logistic", baseline="rule"):
    months = pd.to_datetime(dates, format="%Y-%m-%d").dt.strftime("%Y-%m")
    month_ids, month_labels = pd.factorize(months, sort=True)
    rng = np.random.default_rng(SEED)
    differences = []
    for _ in range(DRAWS):
        sampled = rng.integers(0, len(month_labels), size=len(month_labels))
        weights = np.bincount(sampled, minlength=len(month_labels))[month_ids]
        candidate_ap = ranking[candidate].curve(weights)[0]
        baseline_ap = ranking[baseline].curve(weights)[0]
        differences.append(candidate_ap - baseline_ap)
    low, high = np.quantile(differences, [0.025, 0.975])
    return {
        "lower": float(low),
        "upper": float(high),
        "months": month_labels.tolist(),
        "draws": DRAWS,
        "seed": SEED,
    }


def error_cases(frame, scored, model, cutoff):
    results = {}
    joined = frame.assign(score=scored["prob_logistic"], rule=scored["prob_rule"])
    false_alerts = joined["score"].ge(cutoff) & joined["is_false"].eq(0)
    misses = joined["score"].lt(cutoff) & joined["is_false"].eq(1)
    error_groups = (
        ("false_positive", false_alerts, False),
        ("false_negative", misses, True),
    )
    for kind, eligible, ascending in error_groups:
        rows = joined.loc[eligible].sort_values(
            ["score", "event_id"], ascending=[ascending, True]
        )
        if rows.empty:
            results[kind] = None
            continue
        row = rows.iloc[0]
        terms = zip(
            model.features, model.weights, model.center, model.scale, strict=True
        )
        contributions = {
            name: float(weight * (row[name] - center) / scale)
            for name, weight, center, scale in terms
        }
        record = row[
            [
                "event_id",
                "ticker",
                "event_date",
                "outcome_date",
                "resistance",
                "breakout_close",
                "outcome_close",
                "is_false",
                "price_source",
                "score",
                "rule",
            ]
        ].to_dict()
        record["contributions"] = contributions
        results[kind] = record
    return results


def price_paths(raw, cases):
    paths = []
    with duckdb.connect() as con:
        for kind, case in cases.items():
            if case is None:
                continue
            frame = con.execute(
                """
                select cast(date as date) as date, adj_close from read_parquet(?)
                where ticker = ?
                  and date between cast(? as date) - interval '14 days'
                               and cast(? as date)
                order by date
                """,
                [
                    str(raw / "prices.parquet"),
                    case["ticker"],
                    case["event_date"],
                    case["outcome_date"],
                ],
            ).fetchdf()
            signal = np.flatnonzero(frame["date"].eq(pd.Timestamp(case["event_date"])))
            if len(signal) != 1 or len(frame) - signal[0] != HORIZON + 1:
                raise ValueError(f"Cannot align the price path for {case['event_id']}")
            frame["session_offset"] = np.arange(len(frame)) - signal[0]
            frame = frame.loc[frame["session_offset"].ge(-5)].copy()
            frame["case"] = kind
            frame["event_id"] = case["event_id"]
            paths.append(frame)
    return pd.concat(paths, ignore_index=True)


def experiment(events, raw, out):
    manifest = json.loads((events / "event_inputs.json").read_text())
    train = read_events(events, "train", manifest)
    validation = read_events(events, "validation", manifest)
    primary, candidates = choose_model(train, validation, FEATURES)
    no_spy_features = tuple(name for name in FEATURES if name != "spy_5d_pct")
    ablated, ablation_candidates = choose_model(train, validation, no_spy_features)
    fits = {"logistic": primary, "no_spy": ablated}
    val_rank = Ranked(labels(validation), primary.scores(validation))
    rule_budget = int((fixed_rule(validation) >= 0.5).sum())
    policy = {
        "protocol_sha256": file_hash(ROOT / "Protocol.md"),
        "input_sha256": manifest,
        "training_prevalence": float(labels(train).mean()),
        "fits": {name: asdict(fit) for name, fit in fits.items()},
        "candidates": {"logistic": candidates, "no_spy": ablation_candidates},
        "validation_rule_alerts": rule_budget,
        "tolerance": TOLERANCE,
        "max_iterations": ITERATIONS,
        "cutoffs": {
            "logistic": ("logistic", val_rank.f1_threshold()),
            "budget": ("logistic", val_rank.budget_threshold(rule_budget)),
            "rule": ("rule", 0.5),
            "prevalence": ("prevalence", 0.5),
            "no_spy": (
                "no_spy",
                Ranked(labels(validation), ablated.scores(validation)).f1_threshold(),
            ),
        },
    }
    write_json(out / "frozen_model.json", policy)
    print(
        "Frozen validation-selected fits and cutoffs. "
        "Opening the independent 2025 event file.",
        flush=True,
    )
    test = read_events(events, "test", manifest)
    val_metrics, val_scores, _ = evaluate(validation, fits, policy)
    test_metrics, test_scores, ranks = evaluate(test, fits, policy)
    cases = error_cases(test, test_scores, primary, policy["cutoffs"]["logistic"][1])
    paths = price_paths(raw, cases)
    paths.to_csv(out / "case_paths.csv", index=False)
    val_scores.to_csv(out / "validation_predictions.csv", index=False)
    test_scores.to_csv(out / "test_predictions.csv", index=False)
    curves = {}
    for name, ranked in ranks.items():
        _, _, recall, precision = ranked.curve()
        curves[name] = {"recall": recall.tolist(), "precision": precision.tolist()}
    write_json(out / "test_curves.json", curves)
    audit_path = events / "data_audit.json"
    if file_hash(audit_path) != manifest["data_audit.json"]:
        raise ValueError("Data audit checksum differs")
    audit = json.loads(audit_path.read_text())
    ap_gain = monthly_bootstrap(test["event_date"], ranks)
    feature_medians = {}
    for name in FEATURES:
        medians = test.groupby("is_false")[name].median()
        feature_medians[name] = {
            str(label): float(value) for label, value in medians.items()
        }
    write_json(
        out / "results.json",
        {
            "validation": val_metrics,
            "test": test_metrics,
            "cases": cases,
            "audit": audit,
            "test_ap_gain_month_bootstrap": ap_gain,
            "test_feature_medians": feature_medians,
        },
    )
    files = sorted(out.iterdir())
    write_json(
        out / "output_checksums.json", {path.name: file_hash(path) for path in files}
    )
    print(f"Compared {len(validation)} validation events and {len(test)} 2025 events.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a new results directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".experiment-", dir=output.parent) as tmp:
        generated = Path(tmp) / "results"
        generated.mkdir()
        experiment(args.events.resolve(), args.raw.resolve(), generated)
        generated.rename(output)


if __name__ == "__main__":
    main()
