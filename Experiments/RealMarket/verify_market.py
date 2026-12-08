"""Independently verify the real-market event and result ledgers."""

import argparse
import json
from math import exp, isclose
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from build_events import (
    FEATURES,
    PARTITIONS,
    RAW,
    ROOT,
    check_snapshot,
    file_hash,
    write_json,
)
from reference_metrics import metrics as reference_metrics


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cdf(y, score):
    scored = pd.DataFrame({"y": y, "score": score})
    totals = scored.groupby("score")["y"].agg(["sum", "size"])
    groups = totals.sort_index(ascending=False)
    hits = groups["sum"].cumsum()
    recall = (hits / y.sum()).to_numpy(dtype=float)
    precision = (hits / groups["size"].cumsum()).to_numpy(dtype=float)
    return groups, recall, precision


def verify_month_interval(scored, interval):
    dates = scored["event_date"].str[:7]
    blocks = [
        np.flatnonzero(dates.eq(month).to_numpy()) for month in sorted(dates.unique())
    ]
    require(
        sorted(dates.unique()) == interval["months"], "Resampling month set differs"
    )
    rng = np.random.default_rng(interval["seed"])
    gains = []
    for _ in range(interval["draws"]):
        picks = rng.integers(0, len(blocks), size=len(blocks))
        rows = np.concatenate([blocks[index] for index in picks])
        sampled = scored.iloc[rows]
        average_precisions = []
        for field in ("prob_logistic", "prob_rule"):
            _, recall, precision = cdf(
                sampled["is_false"].to_numpy(), sampled[field].to_numpy()
            )
            recall_steps = np.diff(np.r_[0, recall])
            average_precisions.append(float(np.dot(recall_steps, precision)))
        logistic_ap, rule_ap = average_precisions
        gains.append(logistic_ap - rule_ap)
    expected = np.quantile(gains, (0.025, 0.975))
    require(
        np.allclose(
            expected, [interval["lower"], interval["upper"]], rtol=1e-12, atol=1e-12
        ),
        "Month-resampled interval differs",
    )


def verify_ledgers(events, result_dir, policy, report):
    seen = set()
    frames = {}
    scores_checked = 0
    for split, (first, last) in PARTITIONS.items():
        filename = f"{split}.csv.gz"
        require(
            file_hash(events / filename) == policy["input_sha256"][filename],
            f"{split} file digest",
        )
        frame = pd.read_csv(events / filename, float_precision="round_trip")
        frames[split] = frame
        keys = set(frame["event_id"])
        require(
            len(keys) == len(frame) and not (keys & seen),
            f"Nonunique event keys in {split}",
        )
        seen.update(keys)
        for column in ("event_date", "outcome_date"):
            require(
                pd.to_datetime(frame[column]).dt.year.between(first, last).all(),
                f"{split} crosses a split",
            )
        require(
            (frame["resistance"] < frame["breakout_close"]).all(),
            "Breakout condition differs",
        )
        require(
            frame["is_false"]
            .eq((frame["outcome_close"] < frame["resistance"]).astype(int))
            .all(),
            "Outcome ledger disagrees with the label rule",
        )
        member_audit = report["audit"]["by_partition"][split]
        require(
            member_audit["events"] == len(frame)
            and member_audit["positive"] == frame["is_false"].sum(),
            "Audit split totals differ",
        )
        if split == "train":
            continue
        scored = pd.read_csv(
            result_dir / f"{split}_predictions.csv", float_precision="round_trip"
        )
        for name in ("event_id", "ticker", "event_date", "outcome_date", "is_false"):
            require(
                scored[name].equals(frame[name]),
                f"{split} predictions have a mismatched {name}",
            )
        labels = frame["is_false"].to_numpy()
        for model_name, fit in policy["fits"].items():
            features = frame[fit["features"]].to_numpy(dtype=float)
            intercept = fit["intercept"]
            centered = features - fit["center"]
            weighted = centered * fit["weights"] / fit["scale"]
            expected_logit = intercept + weighted.sum(axis=1)
            bounded_logit = np.clip(expected_logit, -700, 700)
            computed = np.array(
                [1 / (1 + exp(-float(logit))) for logit in bounded_logit]
            )
            require(
                np.allclose(
                    scored[f"prob_{model_name}"], computed, rtol=1e-13, atol=1e-15
                ),
                f"{model_name} probabilities cannot be reconstructed",
            )
            scores_checked += len(scored)
        expected_rule = np.where(
            (frame["volume_ratio"] < 1.2) & (frame["spy_5d_pct"] <= 0), 0.65, 0.35
        )
        require(
            np.array_equal(scored["prob_rule"], expected_rule),
            "Fixed rule scores disagree",
        )
        require(
            scored["prob_prevalence"].eq(policy["training_prevalence"]).all(),
            "Constant scores disagree",
        )
        scores_checked += 2 * len(scored)
        for name, (column, cutoff) in policy["cutoffs"].items():
            recorded = report[split][name]
            scores = scored[f"prob_{column}"]
            labels_by_id = dict(zip(frame["event_id"], map(int, labels), strict=True))
            scores_by_id = dict(zip(frame["event_id"], scores, strict=True))
            independent = reference_metrics(labels_by_id, scores_by_id, cutoff)
            for metric in (
                "n",
                "prevalence",
                "average_precision",
                "precision",
                "recall",
                "f1",
                "threshold",
            ):
                require(
                    isclose(independent[metric], recorded[metric], abs_tol=1e-12),
                    f"{split}/{name} {metric} differs",
                )
            require(
                independent["confusion_matrix"] == recorded["confusion"],
                "Confusion table differs",
            )
            rank = scores.rank(method="average")
            pos = int(labels.sum())
            rank_excess = rank[labels == 1].sum() - pos * (pos + 1) / 2
            auc = rank_excess / (pos * (len(labels) - pos))
            require(isclose(auc, recorded["roc_auc"], abs_tol=1e-12), "ROC AUC differs")
        for model_name in policy["fits"]:
            groups, _, _ = cdf(labels, scored[f"prob_{model_name}"])
            if split != "validation":
                continue
            counted = groups["size"].cumsum()
            f1 = 2 * groups["sum"].cumsum() / (counted + labels.sum())
            require(
                float(f1.idxmax()) == policy["cutoffs"][model_name][1],
                f"{model_name} cutoff is not validation F1 optimal",
            )
            if model_name != "logistic":
                continue
            budget = int((expected_rule >= 0.5).sum())
            require(
                budget == policy["validation_rule_alerts"],
                "Validation alert budget differs",
            )
            require(
                float(counted[counted <= budget].index[-1])
                == policy["cutoffs"]["budget"][1],
                "Budget cutoff differs",
            )
        if split != "test":
            continue
        curves = json.loads((result_dir / "test_curves.json").read_text())
        for column in ("logistic", "no_spy", "rule", "prevalence"):
            _, recall, precision = cdf(labels, scored[f"prob_{column}"])
            require(
                np.allclose(curves[column]["recall"], recall)
                and np.allclose(curves[column]["precision"], precision),
                f"Saved {column} curve differs from the test ledger",
            )
        verify_month_interval(scored, report["test_ap_gain_month_bootstrap"])
        for kind, case in report["cases"].items():
            decisions = scored["prob_logistic"] >= policy["cutoffs"]["logistic"][1]
            negative = kind == "false_negative"
            errors = scored[
                (scored["is_false"] == int(negative)) & (decisions != negative)
            ]
            selected = errors.sort_values(
                ["prob_logistic", "event_id"], ascending=[negative, True]
            ).iloc[0]
            raw = frame.loc[frame["event_id"].eq(case["event_id"])].iloc[0]
            require(
                selected["event_id"] == case["event_id"]
                and isclose(selected["prob_logistic"], case["score"], abs_tol=1e-15),
                f"{kind} selection differs",
            )
            for field in (
                "resistance",
                "breakout_close",
                "outcome_close",
                "is_false",
            ):
                require(
                    isclose(raw[field], case[field], abs_tol=1e-12),
                    f"{kind} price or label differs",
                )
            fit = policy["fits"]["logistic"]
            parameters = zip(
                fit["features"],
                fit["center"],
                fit["weights"],
                fit["scale"],
                strict=True,
            )
            effects = {}
            for feature, center, weight, scale in parameters:
                effects[feature] = (raw[feature] - center) * weight / scale
            require(
                all(
                    isclose(effects[k], v, abs_tol=1e-12)
                    for k, v in case["contributions"].items()
                ),
                f"{kind} log-odds contributions differ",
            )
    return frames, scores_checked


def verify_input_windows(raw, frames, cases, case_paths):
    cohort = pd.concat(frames.values(), ignore_index=True)
    split_samples = [frame.sample(n=24, random_state=7830) for frame in frames.values()]
    case_ids = (case["event_id"] for case in cases.values())
    case_sample = cohort[cohort["event_id"].isin(case_ids)]
    samples = pd.concat([*split_samples, case_sample])
    with duckdb.connect() as con:
        records = con.execute(
            """
            select ticker, date, open, high, low, close, adj_close, volume, stock_splits
            from read_parquet(?)
            where date >= date '2015-10-01' and date <= date '2025-12-31'
              and ticker = any(?)
            order by ticker, date
            """,
            [str(raw / "prices.parquet"), sorted(set(samples["ticker"]) | {"SPY"})],
        ).fetchdf()
        membership = con.execute(
            'select ticker,start,"end" from read_parquet(?)',
            [str(raw / "membership_intervals.parquet")],
        ).fetchdf()
    by_ticker = {
        ticker: rows.set_index("date") for ticker, rows in records.groupby("ticker")
    }
    spy = by_ticker["SPY"]
    sessions = spy.index
    for ticker, dates in cohort.groupby("ticker"):
        periods = membership[membership["ticker"].eq(ticker)]
        day = dates["event_date"].astype("datetime64[ns]")
        active = np.zeros(len(day), dtype=bool)
        for interval in periods.itertuples(index=False):
            active |= (day >= interval.start) & (
                day < (pd.Timestamp.max if pd.isna(interval.end) else interval.end)
            )
        require(active.all(), f"Event membership differs for {ticker}")
        signal_indices = sessions.get_indexer(day)
        require(
            (signal_indices >= 21).all()
            and np.array_equal(
                sessions[signal_indices + 5],
                dates["outcome_date"].astype("datetime64[ns]"),
            ),
            f"Five-session outcome date differs for {ticker}",
        )
        require(
            (np.diff(signal_indices) > 5).all(), f"Signal cooldown differs for {ticker}"
        )
    for event in samples.itertuples(index=False):
        offset = sessions.get_loc(pd.Timestamp(event.event_date))
        window = by_ticker[event.ticker].reindex(sessions[offset - 21 : offset + 6])
        require(
            len(window) == 27
            and not window.isna().any().any()
            and window["stock_splits"].eq(0).all(),
            f"Incomplete sampled price window for {event.event_id}",
        )
        close = window["adj_close"].to_numpy()
        factor = close / window["close"].to_numpy()
        high = window["high"].to_numpy() * factor
        low = window["low"].to_numpy() * factor
        opening = window["open"].to_numpy() * factor
        level = max(high[1:21])
        require(
            close[20] <= max(high[0:20])
            and close[21] > level
            and int(close[26] < level) == event.is_false,
            f"Sampled crossover or label differs for {event.event_id}",
        )
        intraday = high[8:22] - low[8:22]
        high_gap = abs(high[8:22] - close[7:21])
        low_gap = abs(low[8:22] - close[7:21])
        true_range = np.maximum(intraday, np.maximum(high_gap, low_gap))
        recomputed_features = (
            100 * (close[21] / level - 1),
            100 * (close[21] / close[1] - 1),
            window["volume"].iloc[21] / window["volume"].iloc[1:21].mean(),
            100 * true_range.mean() / close[21],
            100
            * (spy["adj_close"].iloc[offset] / spy["adj_close"].iloc[offset - 5] - 1),
            100 * (opening[21] / close[20] - 1),
        )
        for field, value in zip(FEATURES, recomputed_features, strict=True):
            require(
                isclose(value, getattr(event, field), rel_tol=1e-12, abs_tol=1e-12),
                f"Sampled feature {field} differs for {event.event_id}",
            )
    for name, case in cases.items():
        path = case_paths[case_paths["case"].eq(name)]
        event_day = sessions.get_loc(pd.Timestamp(case["event_date"]))
        real = by_ticker[case["ticker"]].reindex(
            sessions[event_day - 5 : event_day + 6]
        )
        require(
            np.array_equal(path["session_offset"], np.arange(-5, 6))
            and np.array_equal(pd.to_datetime(path["date"]), real.index)
            and np.allclose(
                path["adj_close"], real["adj_close"], rtol=1e-14, atol=1e-14
            ),
            f"{name} figure prices differ from the market snapshot",
        )
    return len(cohort), len(samples)


def verify(events, results, raw):
    check_snapshot(raw)
    policy = json.loads((results / "frozen_model.json").read_text())
    require(
        policy["protocol_sha256"] == file_hash(ROOT / "Protocol.md"),
        "Protocol does not match the frozen model",
    )
    expected = json.loads((results / "output_checksums.json").read_text())
    for file, digest in expected.items():
        require(
            file_hash(results / file) == digest,
            f"Result file {file} does not match its manifest",
        )
    report = json.loads((results / "results.json").read_text())
    frames, scores = verify_ledgers(events, results, policy, report)
    paths = pd.read_csv(results / "case_paths.csv", float_precision="round_trip")
    total, sampled = verify_input_windows(raw, frames, report["cases"], paths)
    return {
        "events_with_membership_and_horizon_checked": total,
        "raw_price_windows_independently_checked": sampled,
        "probabilities_reconstructed": scores,
        "month_bootstrap_draws_reproduced": report["test_ap_gain_month_bootstrap"][
            "draws"
        ],
        "error_case_figure_paths_verified": len(report["cases"]),
        "result_files_checked": len(expected),
        "result_manifest_sha256": file_hash(results / "output_checksums.json"),
        "event_manifest_sha256": file_hash(events / "event_inputs.json"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    receipt = verify(args.events, args.results, args.raw)
    if args.receipt:
        write_json(args.receipt, receipt)
    print(json.dumps(receipt, indent=2))
