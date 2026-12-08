"""Match the exported evidence report and figure labels to the saved experiment."""

import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree

from pypdf import PdfReader


def contains(haystack, phrase):
    if phrase not in haystack:
        raise ValueError(f"Export lacks the expected evidence: {phrase}")


def verify(report, figures, results):
    record = json.loads((results / "results.json").read_text())
    model = json.loads((results / "frozen_model.json").read_text())
    pdf = PdfReader(report)
    if len(pdf.pages) != 3:
        raise ValueError(f"Expected three pages, found {len(pdf.pages)}")
    pages = []
    for page in pdf.pages:
        words = page.extract_text().split()
        pages.append(" ".join(words))
    first, second, third = pages
    methods = record["test"]
    logistic = methods["logistic"]
    rule = methods["rule"]
    interval = record["test_ap_gain_month_bootstrap"]
    contains(first, "LOGISTIC BASELINE EVIDENCE")
    contains(first, f"{logistic['n']:,} upside breakouts in 2025")
    contains(first, f"{rule['alerts']:,}-alert and all-event settings")
    contains(first, f"{logistic['average_precision']:.4f} average precision")
    contains(first, f"fixed rule reached {rule['average_precision']:.4f}")
    contains(first, f"{interval['lower']:+.4f} to {interval['upper']:+.4f}")
    contains(first, f"L2 penalty of {model['fits']['logistic']['l2']:g}")
    for name in ("train", "validation", "test"):
        partition = record["audit"]["by_partition"][name]
        contains(
            first,
            f"{partition['events']:,} {partition['positive']:,} "
            f"{partition['positive'] / partition['events']:.1%} "
            f"{partition['tickers']} {partition['last_outcome']}",
        )
    for label, name in (
        ("Logistic F1", "logistic"),
        ("Logistic budget", "budget"),
        ("Fixed rule", "rule"),
        ("Logistic without SPY", "no_spy"),
        ("Constant prevalence", "prevalence"),
    ):
        metrics = methods[name]
        contains(
            second,
            f"{label} {metrics['threshold']:.4f} "
            f"{metrics['average_precision']:.4f} {metrics['roc_auc']:.4f} "
            f"{metrics['precision']:.1%} {metrics['recall']:.1%} "
            f"{metrics['f1']:.3f} {metrics['alerts']:,}",
        )

    def svg_text(stem):
        document = ElementTree.parse(figures / f"{stem}.svg")
        return " ".join(document.getroot().itertext())

    pr = svg_text("01-test-precision-recall")
    contains(pr, f"Logistic regression  AP {logistic['average_precision']:.3f}")
    contains(pr, f"Fixed rule  AP {rule['average_precision']:.3f}")
    contains(pr, f"Prevalence {logistic['prevalence']:.1%}")
    contains(pr, "F1 cutoff")
    contains(pr, "Tighter cutoff")
    confusion = svg_text("02-confusion-at-f1")
    contains(confusion, "Logistic confusion matrix at the F1 cutoff")
    for name, n in logistic["confusion"].items():
        contains(confusion, f"{name.upper()}  {n:,}")
    cases = svg_text("04-error-price-paths")
    contains(cases, "Adjusted close (% from original resistance)")
    false_alert = record["cases"]["false_positive"]["ticker"]
    miss = record["cases"]["false_negative"]["ticker"]
    alert_position = cases.index(f"False alert  {false_alert}")
    miss_position = cases.index(f"Miss  {miss}")
    if alert_position >= miss_position:
        raise ValueError(
            "The false alert should precede the miss in the evidence figure"
        )
    for case in record["cases"].values():
        contains(cases, f"Logistic score {case['score']:.3f}")
        contains(cases, f"{case['ticker']}  {case['event_date']}")
        contains(third, f"{case['ticker']} on {case['event_date']}.")
        contains(
            third,
            f"was {case['outcome_close']:.2f} "
            f"against resistance of {case['resistance']:.2f}",
        )
    distance = svg_text("03-breakout-distance")
    contains(distance, "2025 events grouped by quartiles defined on training data")
    contains(distance, "50%")
    with (figures / "breakout-distance-summary.csv").open(newline="") as summary:
        for row in csv.DictReader(summary):
            rate = int(row["failures"]) / int(row["events"])
            contains(distance, f"{rate:.1%}")
            contains(distance, f"Q{row['training_quartile']}  n={int(row['events']):,}")
    print(
        "Verified the logistic baseline evidence PDF and its four SVGs "
        "against the saved study results."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    verify(args.report, args.figures, args.results)
