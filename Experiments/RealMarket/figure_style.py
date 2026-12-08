"""Visual conventions shared by the paper and baseline evidence figures."""

from reportlab.lib.colors import HexColor

INK = HexColor("#233140")
MUTED = HexColor("#5E6672")
GRID = HexColor("#DBE2E8")
SURFACE = HexColor("#F4F7F8")
WINDOW = HexColor("#EEF3F6")
BARS = HexColor("#2A5E7B")
PRICE = HexColor("#31495C")

LOGISTIC = HexColor("#0072B2")
FOREST = HexColor("#6F4E9C")
BOOSTING = HexColor("#007A5E")
RULE = HexColor("#B5531E")
FOREST_DASH = (3, 2)
BOOSTING_DASH = (6, 2, 1, 2)
PREVALENCE_DASH = (1, 2)
RESISTANCE_DASH = (4, 3)

PR_TICKS = (0, 0.25, 0.5, 0.75, 1)
DISTANCE_TICKS = (0, 0.1, 0.2, 0.3, 0.4, 0.5)
CASE_ORDER = (("false_positive", "False alert"), ("false_negative", "Miss"))


def precision_recall_steps(points):
    """Join points in ascending recall with threshold steps and no added endpoints."""
    steps = [points[0]]
    for recall, precision in points[1:]:
        prior_recall, _ = steps[-1]
        steps.append((prior_recall, precision))
        steps.append((recall, precision))
    return steps
