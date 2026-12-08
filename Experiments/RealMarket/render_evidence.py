"""Generate the local figures and results evidence sheet from verified market \
outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from build_events import ROOT, file_hash
from figure_style import (
    BARS,
    CASE_ORDER,
    DISTANCE_TICKS,
    GRID,
    INK,
    LOGISTIC,
    MUTED,
    PR_TICKS,
    PREVALENCE_DASH,
    PRICE,
    RESISTANCE_DASH,
    RULE,
    SURFACE,
    WINDOW,
    precision_recall_steps,
)
from reportlab.graphics import renderSVG
from reportlab.graphics.shapes import Circle, Drawing, Line, Rect, String
from reportlab.graphics.shapes import Path as VectorPath
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

PROJECT = ROOT.parents[1]
PANEL = 504


def image(height):
    drawing = Drawing(PANEL, height)
    drawing.add(Rect(0, 0, PANEL, height, strokeColor=GRID, fillColor=SURFACE))
    return drawing


def text(box, x, y, label, size=9, fill=INK, anchor="start", bold=False):
    box.add(
        String(
            x,
            y,
            str(label),
            fontSize=size,
            fillColor=fill,
            textAnchor=anchor,
            fontName="Helvetica-Bold" if bold else "Helvetica",
        )
    )


def add_path(box, points, color, weight, dash=()):
    path = VectorPath(strokeColor=color, strokeWidth=weight, strokeDashArray=list(dash))
    path.moveTo(*points[0])
    for point in points[1:]:
        path.lineTo(*point)
    box.add(path)


def marker(box, x, y, color, square=False, filled=False):
    fill = color if filled else colors.white
    if square:
        left, bottom = x - 2.5, y - 2.5
        shape = Rect(
            left, bottom, 5, 5, fillColor=fill, strokeColor=color, strokeWidth=1
        )
    else:
        shape = Circle(x, y, 2.5, fillColor=fill, strokeColor=color, strokeWidth=1)
    box.add(shape)


def pr_chart(curves, stats):
    box = image(208)
    text(box, 18, 187, "Logistic regression and fixed-rule cutoffs", size=13, bold=True)
    left, bottom = 49, 60
    width, height = 423, 105

    def recall_x(recall):
        return left + recall * width

    def precision_y(precision):
        return bottom + precision * height

    box.add(Rect(left, bottom, width, height, fillColor=colors.white, strokeColor=None))
    right = recall_x(1)
    for tick in PR_TICKS:
        y = precision_y(tick)
        box.add(Line(left, y, right, y, strokeColor=GRID, strokeWidth=0.5))
        x = recall_x(tick)
        tick_label = f"{tick:.0%}"
        text(box, x, bottom - 13, tick_label, fill=MUTED, anchor="middle", size=8)
        text(box, left - 7, y - 3, tick_label, fill=MUTED, anchor="end", size=8)

    prevalence = stats["logistic"]["prevalence"]
    prevalence_y = precision_y(prevalence)
    prevalence_line = [(left, prevalence_y), (right, prevalence_y)]
    add_path(box, prevalence_line, MUTED, 0.7, PREVALENCE_DASH)

    def chart_points(name):
        series = curves[name]
        return [
            (recall_x(recall), precision_y(precision))
            for recall, precision in zip(
                series["recall"], series["precision"], strict=True
            )
        ]

    logistic_points = chart_points("logistic")
    logistic_steps = precision_recall_steps(logistic_points)
    add_path(box, logistic_steps, LOGISTIC, 1.2)
    for x, y in chart_points("rule"):
        marker(box, x, y, RULE, square=True)
    for name, filled in (("logistic", False), ("budget", True)):
        cutoff = stats[name]
        x = recall_x(cutoff["recall"])
        y = precision_y(cutoff["precision"])
        marker(box, x, y, LOGISTIC, filled=filled)

    text(box, left, 172, "Precision", size=8, bold=True)
    text(box, recall_x(0.5), 32, "Recall", anchor="middle", size=8, bold=True)
    add_path(box, [(49, 20), (63, 20)], LOGISTIC, 1.1)
    text(
        box,
        69,
        17,
        f"Logistic regression  AP {stats['logistic']['average_precision']:.3f}",
        size=8,
    )
    marker(box, 240, 20, RULE, square=True)
    text(
        box, 250, 17, f"Fixed rule  AP {stats['rule']['average_precision']:.3f}", size=8
    )
    add_path(box, [(364, 20), (378, 20)], MUTED, 0.7, PREVALENCE_DASH)
    text(box, 384, 17, f"Prevalence {prevalence:.1%}", size=8)
    marker(box, 55, 8, LOGISTIC)
    text(box, 69, 5, "F1 cutoff", size=8)
    marker(box, 240, 8, LOGISTIC, filled=True)
    text(box, 250, 5, "Tighter cutoff", size=8)
    return box


def confusion_chart(stats):
    box = image(136)
    text(box, 18, 115, "Logistic confusion matrix at the F1 cutoff", size=13, bold=True)
    counts = stats["confusion"]
    text(box, 217, 92, "Predicted non-failure", anchor="middle", size=8, fill=MUTED)
    text(box, 375, 92, "Predicted failure", anchor="middle", size=8, fill=MUTED)
    rows = (("Actual non-failure", ("tn", "fp")), ("Actual failure", ("fn", "tp")))
    for row_index, (label, cells) in enumerate(rows):
        y = 54 - 34 * row_index
        text(box, 139, y + 10, label, anchor="end", size=8, fill=MUTED)
        for column_index, key in enumerate(cells):
            x = 147 + 158 * column_index
            fill = colors.white if row_index == column_index else WINDOW
            box.add(Rect(x, y, 140, 29, fillColor=fill, strokeColor=GRID))
            text(
                box,
                x + 70,
                y + 9,
                f"{key.upper()}  {counts[key]:,}",
                size=11,
                anchor="middle",
                bold=True,
            )
    return box


def breakout_distribution(events):
    train = pd.read_csv(events / "train.csv.gz", usecols=["breakout_pct"])
    test = pd.read_csv(events / "test.csv.gz", usecols=["breakout_pct", "is_false"])
    boundaries = np.quantile(train["breakout_pct"], [0.25, 0.5, 0.75])
    quartile_index = np.searchsorted(boundaries, test["breakout_pct"], side="right")
    quartiles = test.assign(training_quartile=quartile_index + 1)
    outcomes = quartiles.groupby("training_quartile")["is_false"]
    summary = outcomes.agg(events="size", failures="sum")
    summary["failure_rate"] = summary["failures"] / summary["events"]
    return summary, boundaries


def breakout_chart(summary):
    box = image(160)
    text(box, 18, 137, "Failure rate by breakout distance", size=13, bold=True)
    text(
        box,
        18,
        122,
        "2025 events grouped by quartiles defined on training data",
        size=8,
        fill=MUTED,
    )
    left, bottom = 58, 36
    height = 70
    limit = DISTANCE_TICKS[-1]
    box.add(Rect(left, bottom, 415, height, fillColor=colors.white, strokeColor=None))
    for tick in DISTANCE_TICKS:
        y = bottom + tick * height / limit
        box.add(Line(left, y, 473, y, strokeColor=GRID, strokeWidth=0.5))
        text(box, left - 7, y - 3, f"{tick:.0%}", anchor="end", size=7.5, fill=MUTED)
    for index, (quartile, row) in enumerate(summary.iterrows()):
        x = left + 28 + index * 103
        rate = row["failure_rate"]
        bar_height = height * rate / limit
        box.add(Rect(x, bottom, 56, bar_height, fillColor=BARS, strokeColor=None))
        center = x + 28
        text(
            box,
            center,
            bottom + bar_height + 5,
            f"{rate:.1%}",
            anchor="middle",
            size=8,
            bold=True,
        )
        text(
            box,
            center,
            21,
            f"Q{quartile}  n={int(row['events']):,}",
            anchor="middle",
            size=8,
            fill=MUTED,
        )
    return box


def case_chart(paths, cases):
    box = image(189)
    text(box, 18, 169, "Two 2025 classification errors", size=13, bold=True)
    text(
        box, 18, 155, "Adjusted close (% from original resistance)", size=8, fill=MUTED
    )
    case_series = {}
    for kind, _ in CASE_ORDER:
        case = cases[kind]
        group = paths[paths["case"] == kind]
        offsets = group["session_offset"]
        distance = 100 * (group["adj_close"] / case["resistance"] - 1)
        case_series[kind] = (offsets, distance)
    low = min(min(distance) for _, distance in case_series.values())
    floor = int(5 * np.floor(low / 5))
    high = max(max(distance) for _, distance in case_series.values())
    ceiling = int(5 * np.ceil(high / 5))
    bottom = 44
    width, height = 188, 74

    def distance_y(value):
        return bottom + height * (value - floor) / (ceiling - floor)

    first_tick = -(-floor // 10) * 10
    for index, (kind, name) in enumerate(CASE_ORDER):
        case = cases[kind]
        offsets, distance = case_series[kind]
        left = 44 + 244 * index
        text(
            box,
            left - 3,
            132,
            f"{name}  {case['ticker']}  {case['event_date']}",
            size=9,
            bold=True,
        )
        box.add(
            Rect(left, bottom, width, height, fillColor=colors.white, strokeColor=None)
        )
        signal_x = left + width / 2
        window = Rect(
            signal_x, bottom, width / 2, height, fillColor=WINDOW, strokeColor=None
        )
        box.add(window)
        right = left + width
        for value in range(first_tick, ceiling + 1, 10):
            y = distance_y(value)
            if value == 0:
                resistance_line = [(left, y), (right, y)]
                add_path(box, resistance_line, MUTED, 0.85, RESISTANCE_DASH)
            else:
                box.add(Line(left, y, right, y, strokeColor=GRID, strokeWidth=0.5))
            text(
                box, left - 6, y - 2, f"{value:.0f}%", anchor="end", size=7, fill=MUTED
            )
        for offset, label in ((-5, "-5"), (0, "0"), (5, "+5")):
            x = left + width * (offset + 5) / 10
            if offset == 0:
                box.add(Line(x, bottom, x, bottom + height, strokeColor=GRID))
            text(box, x, 29, label, anchor="middle", size=8, fill=MUTED)
        points = [
            (left + width * (offset + 5) / 10, distance_y(value))
            for offset, value in zip(offsets, distance, strict=True)
        ]
        add_path(box, points, PRICE, 1.4)
        for offset, (x, y) in zip(offsets, points, strict=True):
            if offset not in (0, 5):
                continue
            marker(box, x, y, PRICE, filled=offset == 5)
        text(
            box,
            signal_x,
            13,
            f"Logistic score {case['score']:.3f}",
            anchor="middle",
            size=8,
            fill=MUTED,
        )
    return box


def make_report(target, result, model, checks, figures, quartiles, boundaries):
    accent = colors.HexColor("#146B68")
    heading = ParagraphStyle(
        "heading",
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        spaceBefore=10,
        spaceAfter=4,
        textColor=accent,
    )
    title = ParagraphStyle(
        "title",
        fontName="Times-Bold",
        fontSize=28,
        leading=30,
        spaceAfter=11,
        textColor=INK,
    )
    body = ParagraphStyle(
        "body",
        fontName="Times-Roman",
        fontSize=11.2,
        leading=14.2,
        spaceAfter=7,
        textColor=INK,
    )
    caption = ParagraphStyle(
        "caption",
        fontName="Helvetica",
        fontSize=8.5,
        leading=11,
        spaceBefore=3,
        spaceAfter=6,
        textColor=MUTED,
    )
    cell = ParagraphStyle(
        "cell", fontName="Helvetica", fontSize=8.5, leading=10.5, textColor=INK
    )
    colhead = ParagraphStyle(
        "colhead",
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.white,
    )
    story = []
    test = result["test"]
    primary = test["logistic"]
    rule = test["rule"]
    budget = test["budget"]
    ablation = test["no_spy"]
    interval = result["test_ap_gain_month_bootstrap"]
    partitions = result["audit"]["by_partition"]

    def add_paragraph(value, style=body):
        story.append(Paragraph(value, style))

    def add_table(headers, rows, widths):
        cells = [[Paragraph(header, colhead) for header in headers]]
        for row in rows:
            cells.append([Paragraph(str(value), cell) for value in row])
        table = Table(cells, colWidths=widths, repeatRows=1, hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), accent),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SURFACE]),
                    ("LINEBELOW", (0, -1), (-1, -1), 0.5, GRID),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.extend((table, Spacer(1, 6)))

    add_paragraph("False breakouts among S&amp;P 500 constituents", title)
    add_paragraph(
        "<b>Logistic baseline and fixed rule.</b> On "
        f"{primary['n']:,} upside breakouts in 2025, the logistic model reached "
        f"{primary['average_precision']:.4f} average precision and the fixed rule "
        f"reached {rule['average_precision']:.4f}. The 95% month-resampling interval "
        f"for the difference ran from {interval['lower']:+.4f} to "
        f"{interval['upper']:+.4f}. The point estimate favors the model. "
        "The interval includes zero."
    )
    add_paragraph("Study design", heading)
    add_paragraph(
        "The unit is a constituent-day breakout. An adjusted close crossed the "
        "highest adjusted high of the previous 20 exchange sessions from below or at "
        "resistance. Breakouts enter the sample after their five-session cooldown and "
        "only while the ticker belongs to the index. A failure is a close below the "
        "original resistance exactly five exchange sessions later. Events crossing a "
        "partition boundary or with incomplete price windows were excluded."
    )
    partition_rows = []
    for label, name in (
        ("Training 2016-22", "train"),
        ("Validation 2023-24", "validation"),
        ("Holdout 2025", "test"),
    ):
        partition = partitions[name]
        partition_rows.append(
            (
                label,
                f"{partition['events']:,}",
                f"{partition['positive']:,}",
                f"{partition['positive'] / partition['events']:.1%}",
                partition["tickers"],
                partition["last_outcome"],
            )
        )
    add_table(
        (
            "Partition",
            "Events",
            "Failures",
            "Failure rate",
            "Ticker labels",
            "Last outcome",
        ),
        partition_rows,
        (127, 64, 65, 76, 87, 85),
    )
    add_paragraph("Model and baseline", heading)
    penalty = model["fits"]["logistic"]["l2"]
    add_paragraph(
        "The six close-time predictors are breakout distance, 20-session trend, "
        "relative volume, ATR as a share of price, SPY five-session return, and the "
        "opening gap. Logistic standardization used training events. Validation "
        f"selected an L2 penalty of {penalty:g} and the decision cutoffs. The rule "
        "assigns 0.65 when relative volume is below 1.2 and SPY's five-session return "
        "is at most zero, and 0.35 otherwise."
    )
    story.append(figures["01-test-precision-recall"])
    add_paragraph(
        "Figure 1. Open and filled circles mark the logistic F1 and tighter cutoffs "
        "chosen on validation. Squares show the fixed rule's 484-alert and all-event "
        "settings. The dotted line is holdout prevalence.",
        caption,
    )
    story.append(PageBreak())

    add_paragraph("Ranking and alert workload", title)
    policy_rows = []
    for label, name in (
        ("Logistic F1", "logistic"),
        ("Logistic budget", "budget"),
        ("Fixed rule", "rule"),
        ("Logistic without SPY", "no_spy"),
        ("Constant prevalence", "prevalence"),
    ):
        metrics = test[name]
        policy_rows.append(
            (
                label,
                f"{metrics['threshold']:.4f}",
                f"{metrics['average_precision']:.4f}",
                f"{metrics['roc_auc']:.4f}",
                f"{metrics['precision']:.1%}",
                f"{metrics['recall']:.1%}",
                f"{metrics['f1']:.3f}",
                f"{metrics['alerts']:,}",
            )
        )
    add_table(
        ("Policy", "Cutoff", "AP", "ROC AUC", "Precision", "Recall", "F1", "Alerts"),
        policy_rows,
        (125, 51, 53, 56, 61, 55, 49, 54),
    )
    primary_counts = primary["confusion"]
    budget_counts = budget["confusion"]
    rule_counts = rule["confusion"]
    add_paragraph(
        f"The F1 policy flagged {primary['alerts']:,} of {primary['n']:,} events. "
        f"It found {primary_counts['tp']:,} failures and produced "
        f"{primary_counts['fp']:,} false alerts. The budget cutoff matched "
        f"{model['validation_rule_alerts']:,} rule alerts on validation. In 2025, the "
        f"budget policy found {budget_counts['tp']} failures with "
        f"{budget_counts['fp']} false alerts. The rule found {rule_counts['tp']} with "
        f"{rule_counts['fp']} false alerts. The cutoff was held fixed, so the test "
        "workloads differ."
    )
    story.append(figures["02-confusion-at-f1"])
    add_paragraph(
        "Figure 2. Logistic confusion counts on the 2025 holdout at the "
        "validation-selected F1 cutoff.",
        caption,
    )
    add_paragraph(
        f"The no-SPY ablation had 2025 AP of {ablation['average_precision']:.4f}. "
        "This run supplies little evidence that the SPY return improved ranking."
    )
    story.append(figures["03-breakout-distance"])
    boundary_labels = ", ".join(f"{distance:.3f}%" for distance in boundaries)
    add_paragraph(
        f"Figure 3. Training distances split the bins at {boundary_labels}. "
        "The 2025 failure rates are descriptive.",
        caption,
    )
    story.append(PageBreak())

    add_paragraph("Errors, data quality, and limits", title)
    story.append(figures["04-error-price-paths"])
    add_paragraph(
        "Figure 4. The shaded window starts at the signal close (session 0). Filled "
        "circles mark day five, and the dashed line is original resistance.",
        caption,
    )
    for kind, label in (
        ("false_positive", "False positive"),
        ("false_negative", "False negative"),
    ):
        case = result["cases"][kind]
        add_paragraph(
            f"<b>{label} · {case['ticker']} on {case['event_date']}.</b> The model "
            f"scored this event {case['score']:.3f} and the rule scored it "
            f"{case['rule']:.2f}. The adjusted close on {case['outcome_date']} was "
            f"{case['outcome_close']:.2f} against resistance of "
            f"{case['resistance']:.2f}."
        )
    add_paragraph("Data quality and verification", heading)
    universe = sum(row["membership_sessions"] for row in partitions.values())
    usable = sum(row["usable_member_sessions"] for row in partitions.values())
    boundary = sum(row["partition_boundary_dropped"] for row in partitions.values())
    incomplete = sum(row["incomplete_outcome_dropped"] for row in partitions.values())
    events_checked = checks["events_with_membership_and_horizon_checked"]
    windows_checked = checks["raw_price_windows_independently_checked"]
    add_paragraph(
        f"{usable:,} of {universe:,} constituent-session pairs had usable bars under "
        f"the study's checks. After cooldown, {boundary} signals crossed a partition "
        f"boundary and {incomplete} had incomplete outcome windows. All retained "
        "event-day bars are tagged Yahoo in the compiled release. Verification covered "
        f"all {events_checked:,} events for membership and horizon and rederived "
        f"{windows_checked} feature windows."
    )
    add_paragraph("Interpretation", heading)
    add_paragraph(
        "The outcome measures the day-five close relative to resistance. A price can "
        "break below resistance during the five sessions and recover by day five. "
        "Outcome censoring and the provider's reconstructed membership can affect "
        "which observations enter the sample. The AP interval uses 499 resamples of "
        "the 12 holdout months. This analysis supplies evidence about conditional "
        "ranking and review workload."
    )
    add_paragraph("Sources and reproduction", heading)
    add_paragraph(
        "Market bars, membership intervals, and nontrading flags came from "
        "Johnbrick123/sp500-data, the public Market dataset release updated "
        "2026-12-05. See Data/MarketInputs/Source.json for pinned checksums. "
        "Experiments/RealMarket contains the protocol, code, results, recorded cases, "
        "and verification receipt.",
        caption,
    )

    def decorate_page(canvas, doc):
        width, height = letter
        canvas.setFillColor(accent)
        canvas.rect(0, height - 6, width, 6, fill=1, stroke=0)
        canvas.setFont("Helvetica-Bold", 8)
        canvas.drawString(48, height - 28, "LOGISTIC BASELINE EVIDENCE")
        canvas.setFillColor(MUTED)
        canvas.setFont("Helvetica", 8)
        canvas.drawRightString(width - 48, height - 28, "CS-7830  /  DECEMBER 7, 2026")
        canvas.setStrokeColor(GRID)
        canvas.line(48, 38, width - 48, 38)
        canvas.drawString(48, 25, "S&P 500 CONSTITUENT-DAY STUDY  /  2016-2025")
        canvas.drawRightString(width - 48, 25, str(doc.page))

    doc = SimpleDocTemplate(
        str(target),
        pagesize=letter,
        leftMargin=48,
        rightMargin=48,
        topMargin=49,
        bottomMargin=49,
        title="Logistic baseline evidence",
        author="CS-7830 local research evidence",
        invariant=True,
    )
    doc.build(story, onFirstPage=decorate_page, onLaterPages=decorate_page)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--verification", type=Path, required=True)
    parser.add_argument(
        "--figures", type=Path, default=PROJECT / "Figures" / "RealMarket"
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT / "Report" / "RealMarket" / "RealMarket-Results-Evidence.pdf",
    )
    args = parser.parse_args()
    checks = json.loads(args.verification.read_text())
    event_manifest = args.events / "event_inputs.json"
    result_manifest = args.results / "output_checksums.json"
    if checks["event_manifest_sha256"] != file_hash(event_manifest) or checks[
        "result_manifest_sha256"
    ] != file_hash(result_manifest):
        raise ValueError("Verification receipt does not match the requested evidence")
    for manifest in (result_manifest, event_manifest):
        checksums = json.loads(manifest.read_text())
        for name, expected in checksums.items():
            if file_hash(manifest.parent / name) != expected:
                raise ValueError(f"Verified reporting input changed: {name}")
    result = json.loads((args.results / "results.json").read_text())
    model = json.loads((args.results / "frozen_model.json").read_text())
    curves = json.loads((args.results / "test_curves.json").read_text())
    paths = pd.read_csv(args.results / "case_paths.csv", float_precision="round_trip")
    quartiles, cut_points = breakout_distribution(args.events)
    figures = {
        "01-test-precision-recall": pr_chart(curves, result["test"]),
        "02-confusion-at-f1": confusion_chart(result["test"]["logistic"]),
        "03-breakout-distance": breakout_chart(quartiles),
        "04-error-price-paths": case_chart(paths, result["cases"]),
    }
    args.figures.mkdir(parents=True, exist_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    for name, drawing in figures.items():
        target = args.figures / f"{name}.svg"
        renderSVG.drawToFile(drawing, str(target))
    quartiles.to_csv(args.figures / "breakout-distance-summary.csv")
    make_report(args.report, result, model, checks, figures, quartiles, cut_points)


if __name__ == "__main__":
    main()
