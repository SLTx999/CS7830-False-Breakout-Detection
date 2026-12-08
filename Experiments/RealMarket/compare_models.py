"""Freeze and compare logistic regression and two tree ensembles on the same \
study events."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from build_events import FEATURES, ROOT, file_hash, write_json
from run_experiment import (
    Model,
    Ranked,
    evaluate,
    fixed_rule,
    labels,
    monthly_bootstrap,
    read_events,
)
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

SEED = 7830
ENSEMBLES = {
    "random_forest": (
        RandomForestClassifier,
        (3, 6, 10),
        {
            "n_estimators": 200,
            "min_samples_leaf": 40,
            "max_features": "sqrt",
            "bootstrap": True,
            "n_jobs": 1,
        },
    ),
    "gradient_boosting": (
        GradientBoostingClassifier,
        (1, 2, 3),
        {
            "loss": "log_loss",
            "n_estimators": 150,
            "learning_rate": 0.05,
            "min_samples_leaf": 40,
            "subsample": 1.0,
        },
    ),
}


class TreeModel:
    def __init__(self, estimator):
        self.estimator = estimator

    def scores(self, frame):
        return self.estimator.predict_proba(frame[list(FEATURES)])[:, 1]


def select_tree_model(name, train, validation):
    estimator, depths, fixed_params = ENSEMBLES[name]
    train_x = train[list(FEATURES)]
    train_y = labels(train)
    validation_y = labels(validation)
    trials = []
    for depth in depths:
        params = {**fixed_params, "max_depth": depth, "random_state": SEED}
        fitted = estimator(**params).fit(train_x, train_y)
        model = TreeModel(fitted)
        ranked = Ranked(validation_y, model.scores(validation))
        ap, _, _, _ = ranked.curve()
        trials.append((ap, params, model))

    def selection_key(trial):
        ap, params, _ = trial
        return ap, -params["max_depth"]

    _, selected_params, selected_model = max(trials, key=selection_key)
    candidates = [
        {"average_precision": ap, "params": params} for ap, params, _ in trials
    ]
    return selected_model, selected_params, candidates


def compare(events, baseline, output):
    manifest_path = events / "event_inputs.json"
    manifest = json.loads(manifest_path.read_text())
    logistic_path = baseline / "frozen_model.json"
    logistic_policy = json.loads(logistic_path.read_text())
    if logistic_policy["input_sha256"] != manifest:
        raise ValueError(
            "The original logistic model and follow-up must use the same event inputs"
        )
    train = read_events(events, "train", manifest)
    validation = read_events(events, "validation", manifest)

    models = {"logistic": Model(**logistic_policy["fits"]["logistic"])}
    cutoffs = {
        name: logistic_policy["cutoffs"][name] for name in ("logistic", "budget")
    }
    budget = int((fixed_rule(validation) >= 0.5).sum())
    if budget != logistic_policy["validation_rule_alerts"]:
        raise ValueError("Validation alert budget differs from the original study")
    policy = {
        "protocol_sha256": file_hash(ROOT / "ModelComparisonProtocol.md"),
        "event_manifest_sha256": file_hash(manifest_path),
        "logistic_config_sha256": file_hash(logistic_path),
        "training_prevalence": logistic_policy["training_prevalence"],
        "features": list(FEATURES),
        "sklearn_version": sklearn_version,
        "validation_rule_alerts": budget,
        "ensembles": {},
        "cutoffs": cutoffs,
    }
    for name in ENSEMBLES:
        model, params, candidates = select_tree_model(name, train, validation)
        models[name] = model
        policy["ensembles"][name] = {"selected": params, "candidates": candidates}
        ranked = Ranked(labels(validation), model.scores(validation))
        cutoffs[name] = (name, ranked.f1_threshold())
        cutoffs[f"{name}_budget"] = (name, ranked.budget_threshold(budget))
        print(
            f"{name}: selected maximum depth {params['max_depth']} on validation",
            flush=True,
        )

    write_json(output / "comparison_policy.json", policy)
    print(
        "Saved follow-up settings before opening the previously reviewed 2025 holdout.",
        flush=True,
    )
    test = read_events(events, "test", manifest)
    reference_columns = ["prob_rule", "prob_prevalence"]
    validation_metrics, validation_scores, _ = evaluate(validation, models, policy)
    validation_scores.drop(columns=reference_columns).to_csv(
        output / "validation_predictions.csv", index=False
    )
    test_metrics, test_scores, test_ranks = evaluate(test, models, policy)
    test_scores.drop(columns=reference_columns).to_csv(
        output / "test_predictions.csv", index=False
    )
    results = {"validation": validation_metrics, "test": test_metrics}

    curves = {}
    for name in models:
        _, _, recall, precision = test_ranks[name].curve()
        curves[name] = {"recall": recall.tolist(), "precision": precision.tolist()}
    write_json(output / "test_curves.json", curves)
    ap_differences = {}
    for name in ENSEMBLES:
        difference = (
            test_metrics[name]["average_precision"]
            - test_metrics["logistic"]["average_precision"]
        )
        interval = monthly_bootstrap(
            test["event_date"], test_ranks, candidate=name, baseline="logistic"
        )
        ap_differences[name] = {"difference": difference, **interval}
    results["test_ap_differences_vs_logistic"] = ap_differences
    write_json(output / "results.json", results)
    write_json(
        output / "output_checksums.json",
        {path.name: file_hash(path) for path in sorted(output.iterdir())},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".comparison-", dir=output.parent) as tmp:
        generated = Path(tmp) / "comparison"
        generated.mkdir()
        compare(args.events.resolve(), args.baseline.resolve(), generated)
        generated.rename(output)


if __name__ == "__main__":
    main()
