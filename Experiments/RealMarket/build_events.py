"""Build chronological S&P 500 breakout events from the pinned local market data."""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW = ROOT.parents[1] / "Data" / "MarketInputs"
FEATURES = (
    "breakout_pct",
    "trend_20d_pct",
    "volume_ratio",
    "atr_pct",
    "spy_5d_pct",
    "gap_pct",
)
PRICE_FIELDS = ["open", "high", "low", "close", "adj_close", "volume"]
PARTITIONS = {"train": (2016, 2022), "validation": (2023, 2024), "test": (2025, 2025)}
HORIZON = 5


def file_hash(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def check_snapshot(raw):
    source = json.loads((raw / "Source.json").read_text())
    for name, digest in source["sha256"].items():
        if file_hash(raw / name) != digest:
            raise ValueError(f"Market data digest differs for {name}")
    return source


def read_inputs(raw):
    with duckdb.connect() as con:
        con.execute("set threads=4")
        membership = con.execute(
            """
            select ticker, start, "end" from read_parquet(?)
            where start <= date '2025-12-31'
              and ("end" is null or "end" > date '2016-01-01')
            order by ticker, start
            """,
            [str(raw / "membership_intervals.parquet")],
        ).fetchdf()
        tickers = con.from_df(membership[["ticker"]].drop_duplicates())
        con.register("study_names", tickers)
        bars = con.execute(
            """
            select date, ticker, open, high, low, close, adj_close, volume,
                   stock_splits, source
            from read_parquet(?)
            where date between date '2015-10-01' and date '2025-12-31'
              and (ticker = 'SPY' or ticker in (select ticker from study_names))
            order by ticker, date
            """,
            [str(raw / "prices.parquet")],
        ).fetchdf()
    if membership["ticker"].isna().any():
        raise ValueError("A market or membership key is missing")
    if bars.duplicated(["ticker", "date"]).any():
        raise ValueError("The price snapshot contains duplicate ticker/date keys")
    flags = pd.concat(
        [
            pd.read_csv(raw / name, usecols=["ticker", "date"], parse_dates=["date"])
            for name in ("no_trade_days.csv", "adjustment_anomalies.csv")
        ],
        ignore_index=True,
    ).drop_duplicates()
    flagged_dates = {
        ticker: pd.DatetimeIndex(group["date"])
        for ticker, group in flags.groupby("ticker")
    }
    return membership, bars, flagged_dates


def member_mask(sessions, intervals):
    active = np.zeros(len(sessions), dtype=bool)
    prior_end = None
    for row in intervals.itertuples(index=False):
        end = pd.Timestamp.max if pd.isna(row.end) else row.end
        if end <= row.start or (prior_end is not None and row.start < prior_end):
            raise ValueError(
                f"Invalid or overlapping membership interval for {row.ticker}"
            )
        active |= (sessions >= row.start) & (sessions < end)
        prior_end = end
    return active


def tradable(frame, flags):
    fields = frame[PRICE_FIELDS].to_numpy(dtype=float)
    finite_positive = np.isfinite(fields).all(axis=1) & (fields > 0).all(axis=1)
    high_ok = frame["high"] >= frame[["open", "low", "close"]].max(axis=1) * (1 - 1e-6)
    low_ok = frame["low"] <= frame[["open", "high", "close"]].min(axis=1) * (1 + 1e-6)
    contained = high_ok & low_ok
    usable = (
        finite_positive
        & contained
        & frame["stock_splits"].notna()
        & frame["source"].notna()
    )
    return pd.Series(usable & ~frame.index.isin(flags), index=frame.index)


def symbol_features(frame, usable, market_return):
    factor = (frame["adj_close"] / frame["close"]).where(usable)
    opening = frame["open"] * factor
    high = frame["high"] * factor
    low = frame["low"] * factor
    close = frame["close"] * factor
    prior = close.shift()
    resistance = high.shift().rolling(20).max()
    recent_volume = frame["volume"].where(usable).shift().rolling(20).mean()
    true_range = pd.concat(
        (high - low, (high - prior).abs(), (low - prior).abs()), axis=1
    ).max(axis=1)
    features = pd.DataFrame(
        {
            "breakout_pct": 100 * (close / resistance - 1),
            "trend_20d_pct": 100 * (close / close.shift(20) - 1),
            "volume_ratio": frame["volume"] / recent_volume,
            "atr_pct": 100 * true_range.rolling(14).mean() / close,
            "spy_5d_pct": market_return,
            "gap_pct": 100 * (opening / prior - 1),
        }
    )
    complete_lookback = usable.rolling(22).sum().eq(22)
    split_count = frame["stock_splits"].ne(0).rolling(22).sum()
    lookback_ready = complete_lookback & split_count.eq(0)
    lookback_ready &= np.isfinite(features.to_numpy()).all(axis=1)
    crossed = close.gt(resistance) & prior.le(resistance.shift())
    return features, close, resistance, lookback_ready, crossed


def select_signals(indices, horizon=HORIZON):
    last_signal = -horizon - 1
    for index in indices:
        if index - last_signal > horizon:
            yield index
            last_signal = index


def study(raw, dest):
    source = check_snapshot(raw)
    membership, bars, flags = read_inputs(raw)
    spy = bars.loc[bars["ticker"] == "SPY"].set_index("date")
    sessions = pd.DatetimeIndex(spy.index)
    if sessions.min().year != 2015 or sessions.max() != pd.Timestamp("2025-12-31"):
        raise ValueError("SPY calendar is incomplete for this study")
    if not tradable(spy, flags.get("SPY", ())).all() or any(sessions.dayofweek >= 5):
        raise ValueError(
            "SPY calendar contains an invalid or provider-flagged observation"
        )
    market_return = 100 * (spy["adj_close"] / spy["adj_close"].shift(5) - 1)
    years = sessions.year.to_numpy()
    partitions = {
        name: (years >= start) & (years <= end)
        for name, (start, end) in PARTITIONS.items()
    }
    audits = {name: Counter() for name in PARTITIONS}
    providers = {name: Counter() for name in PARTITIONS}
    index_counts = np.zeros(len(sessions), dtype=int)
    daily_coverage = np.zeros(len(sessions), dtype=int)
    records = defaultdict(list)
    price_groups = bars.groupby("ticker", sort=False)
    retained_tickers = set()
    for ticker, intervals in membership.groupby("ticker", sort=True):
        active = member_mask(sessions, intervals)
        index_counts += active
        for name, mask in partitions.items():
            audits[name]["membership_sessions"] += int((active & mask).sum())
        if ticker not in price_groups.groups:
            continue
        frame = price_groups.get_group(ticker).set_index("date").reindex(sessions)
        usable = tradable(frame, flags.get(ticker, ()))
        daily_coverage += active & usable.to_numpy()
        features, close, resistance, lookback_ready, crossed = symbol_features(
            frame, usable, market_return
        )
        eligible = (
            active & lookback_ready.to_numpy() & crossed.to_numpy() & (years >= 2016)
        )
        candidates = list(select_signals(np.flatnonzero(eligible)))
        valid_outcome_bar = usable & frame["stock_splits"].eq(0)
        future_sessions = [
            valid_outcome_bar.shift(-offset, fill_value=False).to_numpy()
            for offset in range(1, HORIZON + 1)
        ]
        complete_outcomes = np.logical_and.reduce(future_sessions)
        for name, mask in partitions.items():
            count = audits[name]
            member_sessions = active & mask
            count["priced_member_sessions"] += int(
                (member_sessions & frame["source"].notna().to_numpy()).sum()
            )
            count["usable_member_sessions"] += int(
                (member_sessions & usable.to_numpy()).sum()
            )
            count["lookback_ready_member_sessions"] += int(
                (member_sessions & lookback_ready.to_numpy()).sum()
            )
            count["eligible_crossovers"] += int((eligible & mask).sum())
            for index in candidates:
                if not mask[index]:
                    continue
                count["cooldown_retained"] += 1
                outcome_index = index + HORIZON
                if outcome_index >= len(sessions) or not mask[outcome_index]:
                    count["partition_boundary_dropped"] += 1
                    continue
                if not complete_outcomes[index]:
                    count["incomplete_outcome_dropped"] += 1
                    continue
                signal_date = sessions[index].date().isoformat()
                outcome_date = sessions[outcome_index].date().isoformat()
                record = {
                    "event_id": f"{ticker}/{signal_date}",
                    "ticker": ticker,
                    "event_date": signal_date,
                    "outcome_date": outcome_date,
                    "price_source": frame["source"].iloc[index],
                    "resistance": float(resistance.iloc[index]),
                    "breakout_close": float(close.iloc[index]),
                    "outcome_close": float(close.iloc[outcome_index]),
                    "is_false": int(close.iloc[outcome_index] < resistance.iloc[index]),
                    **features.iloc[index].to_dict(),
                }
                records[name].append(record)
                providers[name][record["price_source"]] += 1
                retained_tickers.add(ticker)
    for name, mask in partitions.items():
        ledger = pd.DataFrame(records[name]).sort_values(["event_date", "ticker"])
        if ledger["event_id"].duplicated().any() or set(ledger["is_false"]) != {0, 1}:
            raise ValueError(f"{name} breakout events have invalid coverage or labels")
        ledger.to_csv(
            dest / f"{name}.csv.gz",
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )
        event_count = len(ledger)
        count = audits[name]
        count["cooldown_dropped"] = (
            count["eligible_crossovers"] - count["cooldown_retained"]
        )
        expected_events = (
            count["cooldown_retained"]
            - count["partition_boundary_dropped"]
            - count["incomplete_outcome_dropped"]
        )
        if event_count != expected_events:
            raise ValueError(f"Event disposition failed to reconcile in {name}")
        audits[name] = {
            **count,
            "events": event_count,
            "tickers": int(ledger["ticker"].nunique()),
            "positive": int(ledger["is_false"].sum()),
            "first_event": ledger["event_date"].min(),
            "last_event": ledger["event_date"].max(),
            "last_outcome": ledger["outcome_date"].max(),
            "first_session": str(sessions[mask].min().date()),
            "last_session": str(sessions[mask].max().date()),
            "sessions": int(mask.sum()),
            "min_daily_members": int(index_counts[mask].min()),
            "max_daily_members": int(index_counts[mask].max()),
            "min_daily_usable": int(daily_coverage[mask].min()),
        }
    write_json(
        dest / "data_audit.json",
        {
            "source": source,
            "study_membership_labels": int(membership["ticker"].nunique()),
            "retained_ticker_labels": len(retained_tickers),
            "nontrading_rows_listed": int(sum(len(dates) for dates in flags.values())),
            "prices_loaded": len(bars),
            "by_partition": audits,
            "event_price_sources": providers,
        },
    )
    names = ["train.csv.gz", "validation.csv.gz", "test.csv.gz", "data_audit.json"]
    write_json(
        dest / "event_inputs.json", {name: file_hash(dest / name) for name in names}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error("Choose a new event directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".events-", dir=output.parent) as tmp:
        generated = Path(tmp) / "events"
        generated.mkdir()
        study(args.raw.resolve(), generated)
        generated.rename(output)


if __name__ == "__main__":
    main()
