"""Render the paper figures from the verified experiment outputs."""

import argparse
import csv
import json
from pathlib import Path

import pypdfium2 as pdfium
from figure_style import (
    BARS,
    BOOSTING,
    BOOSTING_DASH,
    CASE_ORDER,
    DISTANCE_TICKS,
    FOREST,
    FOREST_DASH,
    GRID,
    INK,
    LOGISTIC,
    MUTED,
    PR_TICKS,
    PREVALENCE_DASH,
    PRICE,
    RESISTANCE_DASH,
    RULE,
    WINDOW,
    precision_recall_steps,
)
from reportlab.lib import colors
from reportlab.pdfgen import canvas

WIDTH = 249


def line(page, x1, y1, x2, y2, color, weight=0.65):
    page.setStrokeColor(color)
    page.setLineWidth(weight)
    page.setDash([])
    page.line(x1, y1, x2, y2)
    page.setDash([])


def label(page, x, y, value, size=8, color=INK, align="left", bold=False):
    page.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    page.setFillColor(color)
    if align == "center":
        page.drawCentredString(x, y, value)
    elif align == "right":
        page.drawRightString(x, y, value)
    else:
        page.drawString(x, y, value)


def polyline(page, points, color, weight=1.15, dash=()):
    path = page.beginPath()
    first, *remaining = points
    path.moveTo(*first)
    for point in remaining:
        path.lineTo(*point)
    page.setStrokeColor(color)
    page.setLineWidth(weight)
    page.setDash(list(dash))
    page.drawPath(path)
    page.setDash([])


def begin(directory, name, height):
    target = directory / f"{name}.pdf"
    return canvas.Canvas(str(target), pagesize=(WIDTH, height), invariant=1)


def finish(page, directory, name):
    page.showPage()
    page.save()
    with pdfium.PdfDocument(directory / f"{name}.pdf") as document:
        pdf_page = document[0]
        bitmap = pdf_page.render(scale=4)
        image = bitmap.to_pil().convert("RGB")
        image.save(directory / f"{name}.png")
        pdf_page.close()


def pipeline(directory):
    name = "paper-00-study-pipeline"
    page = begin(directory, name, 88)
    box_width, box_height = 108, 33
    panels = (
        (
            5,
            50,
            "Market inputs",
            "Adjusted prices, volume, SPY",
            "Historical index membership",
        ),
        (
            136,
            50,
            "Breakout events",
            "Features at signal close",
            "Outcome after five sessions",
        ),
        (
            136,
            5,
            "Chronological splits",
            "2016–22 train / 2023–24 validate",
            "2025 holdout",
        ),
        (
            5,
            5,
            "Fit, freeze and score",
            "Fit on train, tune on validation",
            "Freeze settings before scoring",
        ),
    )
    for left, bottom, title, detail, context in panels:
        page.setStrokeColor(MUTED)
        page.setLineWidth(0.6)
        page.rect(left, bottom, box_width, box_height, stroke=1, fill=0)
        center = left + box_width / 2
        label(page, center, bottom + 24, title, bold=True, align="center")
        label(page, center, bottom + 14, detail, size=7, align="center")
        label(page, center, bottom + 5, context, size=7, align="center")

    arrows = (
        ((117, 66.5), (132, 66.5), (128, 69), (128, 64)),
        ((190, 48), (190, 40), (187.5, 43.5), (192.5, 43.5)),
        ((132, 21.5), (117, 21.5), (121, 24), (121, 19)),
    )
    for start, end, head_left, head_right in arrows:
        line(page, *start, *end, MUTED, 0.6)
        polyline(page, [head_left, end, head_right], MUTED, 0.6)
    finish(page, directory, name)


def marker(page, x, y, color, square=False, filled=False):
    page.setFillColor(color if filled else colors.white)
    page.setStrokeColor(color)
    page.setLineWidth(0.9)
    if square:
        page.rect(x - 1.6, y - 1.6, 3.2, 3.2, fill=1, stroke=1)
        return
    page.circle(x, y, 1.65, fill=1, stroke=1)


def pr_axes(page, x, y, precision_label=147):
    label(page, x(0), precision_label, "Precision", size=8, bold=True)
    for tick in PR_TICKS:
        line(page, x(0), y(tick), x(1), y(tick), GRID, weight=0.5)
        tick_label = f"{tick:.0%}"
        label(page, x(0) - 5, y(tick) - 2.4, tick_label, size=7.4, align="right")
        label(page, x(tick), y(0) - 10, tick_label, size=7.4, align="center")
    label(page, x(0.5), 6, "Recall", align="center", bold=True)


def pr_points(series, x, y):
    return [
        (x(recall), y(precision))
        for recall, precision in zip(series["recall"], series["precision"], strict=True)
    ]


def precision_recall(directory, curves, metrics):
    name = "paper-01-precision-recall"
    page = begin(directory, name, 169)
    left, bottom = 34, 27
    width, height = 202, 99

    def recall_x(recall):
        return left + width * recall

    def precision_y(precision):
        return bottom + height * precision

    pr_axes(page, recall_x, precision_y, precision_label=130)
    prevalence = metrics["logistic"]["prevalence"]
    prevalence_y = precision_y(prevalence)
    prevalence_line = [(recall_x(0), prevalence_y), (recall_x(1), prevalence_y)]
    polyline(page, prevalence_line, MUTED, 0.6, PREVALENCE_DASH)
    logistic_points = pr_points(curves["logistic"], recall_x, precision_y)
    logistic_steps = precision_recall_steps(logistic_points)
    polyline(page, logistic_steps, LOGISTIC, 0.85)

    for x, y in pr_points(curves["rule"], recall_x, precision_y):
        marker(page, x, y, RULE, square=True)
    for key, filled in (("logistic", False), ("budget", True)):
        cutoff = metrics[key]
        x = recall_x(cutoff["recall"])
        y = precision_y(cutoff["precision"])
        marker(page, x, y, LOGISTIC, filled=filled)

    line(page, 8, 159, 22, 159, LOGISTIC, weight=0.95)
    label(page, 26, 157, "Logistic regression", size=7.2)
    marker(page, 137, 159, RULE, square=True)
    label(page, 148, 157, "Fixed rule", size=7.2)
    marker(page, 15, 148, LOGISTIC)
    label(page, 26, 146, "F1 cutoff", size=7.2)
    marker(page, 137, 148, LOGISTIC, filled=True)
    label(page, 148, 146, "Tighter cutoff", size=7.2)
    polyline(page, [(130, 137), (144, 137)], MUTED, 0.65, PREVALENCE_DASH)
    label(page, 148, 135, f"Failure prevalence {prevalence:.1%}", size=7.2)
    finish(page, directory, name)


def distance(directory, bins):
    name = "paper-02-breakout-distance"
    page = begin(directory, name, 106)
    left, right = 29, 237
    bottom, height = 23, 65
    limit = DISTANCE_TICKS[-1]
    label(page, left, 98, "2025 failure rate", size=8, bold=True)
    for tick in DISTANCE_TICKS:
        y = bottom + height * tick / limit
        label(page, left - 5, y - 2.5, f"{tick:.0%}", align="right", size=7.4)
        line(page, left, y, right, y, GRID, weight=0.5)
    spacing = (right - left) / 4
    for index, quartile in enumerate(bins):
        x = left + spacing * (index + 0.5)
        rate = float(quartile["failure_rate"])
        bar_height = height * rate / limit
        page.setFillColor(BARS)
        page.rect(x - 13, bottom, 26, bar_height, fill=1, stroke=0)
        label(
            page,
            x,
            bottom + bar_height + 3,
            f"{rate:.1%}",
            align="center",
            size=7.2,
            bold=True,
        )
        label(page, x, 12, f"Q{index + 1}", align="center", bold=True)
        label(
            page,
            x,
            2,
            f"n={int(quartile['events']):,}",
            align="center",
            size=7,
            color=MUTED,
        )
    finish(page, directory, name)


def error_paths(directory, paths, cases):
    name = "paper-03-error-paths"
    page = begin(directory, name, 138)
    left, bottom = 23, 25
    chart_width, height = 94, 73
    label(page, left - 3, 128, "Adjusted close (USD)", bold=True)
    for index, (kind, summary) in enumerate(CASE_ORDER):
        panel_left = left + index * 119
        case = cases[kind]
        case_rows = [row for row in paths if row["case"] == kind]
        prices = [
            (int(row["session_offset"]), float(row["adj_close"])) for row in case_rows
        ]
        resistance = case["resistance"]
        bounds = [resistance]
        bounds.extend(price for _, price in prices)
        low = min(bounds)
        high = max(bounds)
        spread = high - low
        low -= spread * 0.09
        high += spread * 0.1

        def session_x(offset):
            return panel_left + (offset + 5) * chart_width / 10

        def price_y(price):
            return bottom + height * (price - low) / (high - low)

        label(page, panel_left - 3, 115, f"{case['ticker']} / {summary}", bold=True)
        score_label = f"Score {case['score']:.3f}"
        label(page, panel_left - 3, 104, score_label, color=MUTED, size=7.2)
        page.setFillColor(WINDOW)
        signal_x = session_x(0)
        page.rect(signal_x, bottom, chart_width / 2, height, fill=1, stroke=0)
        step = 5 if spread > 10 else 2
        right = session_x(5)
        for tick in range(int(low) + 1, int(high) + 1):
            if tick % step:
                continue
            y = price_y(tick)
            line(page, panel_left, y, right, y, GRID, weight=0.5)
            label(page, panel_left - 4, y - 2, str(tick), size=7, align="right")
        resistance_y = price_y(resistance)
        resistance_line = [(panel_left, resistance_y), (right, resistance_y)]
        polyline(page, resistance_line, MUTED, 0.8, RESISTANCE_DASH)
        line(page, signal_x, bottom, signal_x, bottom + height, GRID, 0.8)
        points = [(session_x(offset), price_y(price)) for offset, price in prices]
        polyline(page, points, PRICE, 1.15)
        for (offset, _), (x, y) in zip(prices, points, strict=True):
            if offset not in (0, 5):
                continue
            marker(page, x, y, PRICE, filled=offset == 5)
        for tick in (-5, 0, 5):
            tick_label = f"{tick:+d}" if tick else "0"
            label(page, session_x(tick), 14, tick_label, align="center")
    label(page, 39, 3, "Session from signal")
    polyline(page, [(135, 5.5), (151, 5.5)], MUTED, 0.8, RESISTANCE_DASH)
    label(page, 155, 3, "Original resistance")
    finish(page, directory, name)


def model_comparison(directory, curves, metrics):
    name = "paper-04-model-comparison"
    page = begin(directory, name, 178)
    left, bottom = 34, 27
    width, height = 202, 115

    def recall_x(recall):
        return left + width * recall

    def precision_y(precision):
        return bottom + height * precision

    pr_axes(page, recall_x, precision_y)
    prevalence = metrics["logistic"]["prevalence"]
    prevalence_y = precision_y(prevalence)
    prevalence_line = [(left, prevalence_y), (recall_x(1), prevalence_y)]
    polyline(page, prevalence_line, MUTED, 0.6, PREVALENCE_DASH)
    legend = (
        ("logistic", "Logistic regression", LOGISTIC, (), 8, 169),
        ("random_forest", "Random forest", FOREST, FOREST_DASH, 130, 169),
        ("gradient_boosting", "Gradient boosting", BOOSTING, BOOSTING_DASH, 8, 158),
    )
    for key, title, color, dash, legend_x, legend_y in legend:
        points = pr_points(curves[key], recall_x, precision_y)
        steps = precision_recall_steps(points)
        polyline(page, steps, color, 0.85, dash)
        swatch_y = legend_y + 2
        swatch = [(legend_x, swatch_y), (legend_x + 14, swatch_y)]
        polyline(page, swatch, color, 0.95, dash)
        ap = metrics[key]["average_precision"]
        label(page, legend_x + 18, legend_y, f"{title} (AP {ap:.4f})", size=7.2)
    polyline(page, [(130, 160), (144, 160)], MUTED, 0.65, PREVALENCE_DASH)
    label(page, 148, 158, f"Failure prevalence {prevalence:.1%}", size=7.2)
    finish(page, directory, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figures", type=Path, required=True)
    parser.add_argument("--comparison", type=Path)
    args = parser.parse_args()
    metrics = json.loads((args.results / "results.json").read_text())
    curves = json.loads((args.results / "test_curves.json").read_text())
    with (args.figures / "breakout-distance-summary.csv").open(newline="") as file:
        bins = list(csv.DictReader(file))
    with (args.results / "case_paths.csv").open(newline="") as file:
        paths = list(csv.DictReader(file))
    pipeline(args.figures)
    precision_recall(args.figures, curves, metrics["test"])
    distance(args.figures, bins)
    error_paths(args.figures, paths, metrics["cases"])
    if not args.comparison:
        return
    comparison_curves = json.loads((args.comparison / "test_curves.json").read_text())
    comparison_results = json.loads((args.comparison / "results.json").read_text())
    model_comparison(args.figures, comparison_curves, comparison_results["test"])


if __name__ == "__main__":
    main()
