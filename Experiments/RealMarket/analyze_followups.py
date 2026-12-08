"""Compare distance-only ranking and alternate outcome labels on the stored study."""

import argparse
import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from build_events import HORIZON, RAW, check_snapshot, file_hash, write_json
from run_experiment import Ranked, labels, monthly_bootstrap, read_events, stats


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def closes_below_resistance(test, raw):
    check_snapshot(raw)
    prices = str(raw / "prices.parquet")
    start = test["event_date"].min()
    end = test["outcome_date"].max()
    with duckdb.connect() as connection:
        connection.execute("set threads=4")
        bars = connection.execute(
            """
            select ticker, date, close, adj_close, stock_splits
            from read_parquet(?)
            where date between cast(? as date) and cast(? as date)
            order by date, ticker
            """,
            [prices, start, end],
        ).fetchdf()

    sessions = pd.DatetimeIndex(bars.loc[bars["ticker"].eq("SPY"), "date"])
    signal_dates = pd.DatetimeIndex(test["event_date"])
    outcome_dates = pd.DatetimeIndex(test["outcome_date"])
    positions = sessions.get_indexer(signal_dates)
    if (positions < 0).any() or (positions + HORIZON >= len(sessions)).any():
        raise ValueError("A holdout event is missing its complete SPY session window")
    if not (sessions[positions + HORIZON] == outcome_dates).all():
        raise ValueError("A reconstructed window has a different outcome session")

    events = test[["ticker", "resistance"]]
    offsets = np.arange(1, HORIZON + 1)
    repeated_events = events.loc[events.index.repeat(HORIZON)]
    window_positions = positions[:, None] + offsets
    windows = repeated_events.assign(date=sessions[window_positions.ravel()])
    windows = windows.merge(bars, on=["ticker", "date"], how="left", validate="m:1")
    closes = windows[["close", "adj_close"]].to_numpy()
    if (
        not np.isfinite(closes).all()
        or (closes <= 0).any()
        or not windows["stock_splits"].eq(0).all()
    ):
        raise ValueError(
            "An archived holdout window has an invalid price or a stock split"
        )
    # Match the ledger's adjustment order at the resistance boundary.
    adjusted = windows["close"] * (windows["adj_close"] / windows["close"])
    below = adjusted.lt(windows["resistance"]).to_numpy()
    below = below.reshape(len(test), HORIZON)
    if not np.array_equal(below[:, -1], labels(test)):
        raise ValueError("Rebuilt day-five outcomes do not match the archived labels")
    return below


def evaluate(events, comparison, baseline, raw):
    manifest_path = events / "event_inputs.json"
    manifest = read_json(manifest_path)
    checksums = read_json(comparison / "output_checksums.json")
    for name in ("comparison_policy.json", "test_predictions.csv"):
        if file_hash(comparison / name) != checksums[name]:
            raise ValueError(f"Comparison checksum differs for {name}")
    policy = read_json(comparison / "comparison_policy.json")
    if policy["event_manifest_sha256"] != file_hash(manifest_path):
        raise ValueError("The comparison and follow-up must use the same event inputs")

    validation = read_events(events, "validation", manifest)
    validation_y = labels(validation)
    validation_scores = -validation["breakout_pct"].to_numpy()
    validation_rank = Ranked(validation_y, validation_scores)
    cap = policy["validation_rule_alerts"]
    distance_cutoff = validation_rank.budget_threshold(cap)
    boost_column, boost_cutoff = policy["cutoffs"]["gradient_boosting_budget"]

    test = read_events(events, "test", manifest)
    archived = pd.read_csv(
        comparison / "test_predictions.csv", float_precision="round_trip"
    )
    event_columns = ["event_id", "ticker", "event_date", "outcome_date", "is_false"]
    pd.testing.assert_frame_equal(archived[event_columns], test[event_columns])
    test_y = labels(test)
    distance_scores = -test["breakout_pct"].to_numpy()
    boost_scores = archived[f"prob_{boost_column}"].to_numpy()
    ranks = {
        "distance": Ranked(test_y, distance_scores),
        "boosting": Ranked(test_y, boost_scores),
    }
    distance_stats = stats(test_y, distance_scores, distance_cutoff, ranks["distance"])
    boost_stats = stats(test_y, boost_scores, boost_cutoff, ranks["boosting"])
    interval = monthly_bootstrap(
        test["event_date"], ranks, candidate="distance", baseline="boosting"
    )
    interval["difference"] = (
        distance_stats["average_precision"] - boost_stats["average_precision"]
    )

    below = closes_below_resistance(test, raw)
    any_close = below.any(axis=1).astype(int)
    baseline_cases = read_json(baseline / "results.json")["cases"]
    cases = {}
    for case in baseline_cases.values():
        event_id = case["event_id"]
        [row] = np.flatnonzero(test["event_id"].eq(event_id).to_numpy())
        sessions_below = np.flatnonzero(below[row]) + 1
        cases[event_id] = {
            "day_five": int(test_y[row]),
            "any_close": int(any_close[row]),
            "sessions_below_resistance": sessions_below.tolist(),
        }

    return {
        "distance_benchmark": {
            "validation_alert_cap": cap,
            "max_distance_pct": -distance_cutoff,
            "validation": stats(
                validation_y, validation_scores, distance_cutoff, validation_rank
            ),
            "test_distance": distance_stats,
            "test_boosting": boost_stats,
            "test_distance_minus_boosting_ap": interval,
        },
        "outcome_sensitivity": {
            "horizon_sessions": HORIZON,
            "events": len(test),
            "day_five_failures": int(test_y.sum()),
            "any_close_failures": int(any_close.sum()),
            "dipped_then_recovered": int((any_close > test_y).sum()),
            "boosting_tighter_under_any_close": stats(
                any_close, boost_scores, boost_cutoff, Ranked(any_close, boost_scores)
            ),
            "cases": cases,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--comparison", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(
        args.output, evaluate(args.events, args.comparison, args.baseline, args.raw)
    )


if __name__ == "__main__":
    main()
