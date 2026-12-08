# Real-market false-breakout run

This local study applies the tested workflow to historical S&P 500 constituents from 2016 through 2025. It uses one real breakout event per row and preserves the original chronological train, validation, and holdout design.

| Artifact | Contents |
| --- | --- |
| [Logistic Baseline Evidence PDF](../../Report/RealMarket/RealMarket-Results-Evidence.pdf) | Baseline logistic, fixed-rule, and ablation evidence with error cases and checks |
| [Figures](../../Figures/RealMarket) | Holdout precision–recall, confusion matrix, real price paths, and exploratory breakout-size comparison |
| [Three-model results](ModelComparison/results.json) | Logistic regression, random forest, and gradient boosting on identical validation and test events |
| [Follow-up results](FollowUpResults.json) | Distance-only ranking, validation alert cap, paired AP interval, and five-session outcome sensitivity |
| [Model comparison protocol](ModelComparisonProtocol.md) | Candidate settings, validation selection, alert cutoffs, and retrospective evaluation |
| [Comparison verification](ModelComparisonVerification.json) | Independent checks of event alignment, scores, precision–recall curves, metric totals, and 998 paired month resamples |
| [Frozen protocol](Protocol.md) | Membership, signal, label, split, and model decisions |
| [Market source receipt](../../Data/MarketInputs/Source.json) | Public release URL, release timestamp, and matching SHAs for all five local inputs |
| [Event data audit](../../Data/RealMarketEvents/data_audit.json) | Per-split membership, price availability, signal disposition, date bounds, and provider tags |
| [Frozen model](Results/frozen_model.json) | Training scales and fitted coefficients, validation candidates, and selected cutoffs |
| [Model results](Results/results.json) | Validation and test metrics, month-resampling interval, and exact error cases |
| [Verification receipt](Verification.json) | 42,431 membership and horizon checks, 51,668 reconstructed scores, 74 raw-window checks, and 499 independently reproduced resamples |
| [Reference metrics](reference_metrics.py) | Independent binary scoring used by `verify_market.py` |

## Source and scope

The [Market dataset release](https://github.com/Johnbrick123/sp500-data/releases/tag/data) compiles daily traded prices, historical membership intervals, and nontrading-day flags. The analyzed release was updated on 2026-12-05 UTC. The original proposal anticipated downloading from Yahoo Finance directly. This study uses the public compilation and its reconstructed point-in-time membership. Every retained event-day bar carries the source tag `yahoo`. The snapshot's wider price universe includes other sources. SPY observations provide the session dates and market context. The bundled price file contains all 1,605,723 rows read by the study. The package and upstream receipts identify the exact included and original files.

The studied ticker labels represent provider identifiers, including historical constituents. Open, high, and low are scaled by the supplied adjusted-close-to-close ratio. The study excludes stock splits and nontrading or incomplete price windows according to the protocol. Membership is required at the breakout date. An outcome is the day-five close relative to the original resistance, so midwindow dips and recoveries can occur. Data-source limits, the event definition, and any sample changes matter when comparing these results with other studies.

## Main results

| Model | 2025 AP | ROC AUC | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Logistic regression | 0.4262 | 0.6090 | 0.4060 | 0.9057 | 0.5607 |
| Random forest | 0.4418 | 0.6170 | 0.3986 | 0.9291 | 0.5578 |
| Gradient boosting | 0.4477 | 0.6238 | 0.4045 | 0.9184 | 0.5617 |

Cutoff metrics use each model’s validation F1 cutoff. Paired 95% month-resampling intervals for the AP differences against logistic regression are −0.0040 to +0.0340 for random forest and −0.0041 to +0.0554 for gradient boosting. The 2025 logistic results had been reviewed before the tree-model comparison, so the gains are retrospective.

- The 2025 holdout has **4,108** events and **1,495** failures. Logistic average precision was **0.4262** versus **0.3765** for the rule. The 95% month-resampling interval for the gain was **-0.0019 to +0.0828**. This distinction between the point gain and its uncertainty is material.
- The F1 cutoff found **1,354** failures and also produced **1,981** false alerts. The budget cutoff found **239** failures with **325** false alerts. The rule found **218** with **266** false alerts. The budget cutoff targeted the validation workload, and the fixed test workloads differed.
- Omitting SPY changed holdout AP by about **+0.0016**. Use the no-SPY ablation and the failure-rate comparison across training-defined breakout-size quartiles to discuss what the features added. The largest-distance quartile had a 2025 failure rate of about **22%**, compared with **47%** in the smallest-distance quartile.
- Review the distinction between the fitted model's score and the observed price path. The evidence includes the highest-scoring false positive, **PLTR on April 15, 2025**, and lowest-scoring false negative, **LW on April 3, 2025**, with their exact values in the results JSON.

The evidence PDF provides detailed verification of the logistic baseline and ablation. The model comparison JSON carries both tree ensembles and the paired intervals. The [class-template paper](../../Report/CS7830-Final-Report.pdf) reports the methods, results, and interpretation.

## Follow-up checks

[analyze_followups.py](analyze_followups.py) ranks smaller breakout distances as higher risk. It selects a cutoff on 2023–2024 at the existing 826-alert validation cap, preserves score ties, and compares the distance ranking with the saved boosting scores on the same 2025 events. The AP difference uses the same 499 paired resamples of months as the model comparison. The observed distance-only AP was 0.4529 versus 0.4477 for boosting. At the tighter cutoffs, distance raised 336 alerts (164 true, 172 false) and boosting raised 424 (197 true, 227 false).

The alternate label checks each of the next five closes on the SPY calendar against the original resistance. The script matches the rebuilt day-five labels to the event ledger before counting any earlier closes below resistance. The count rises from 1,495 to 2,366 failures on the same 4,108 events. With the original boosting scores and cutoff held fixed, 308 of the same 424 alerts meet the alternate definition. These checks reuse the reviewed holdout.

To run only these checks on the archived inputs, use the replay's Python environment and run the following from this directory. Pick a destination outside the bundled results.

```sh
python -B analyze_followups.py --events ../../Data/RealMarketEvents \
  --baseline Results --comparison ModelComparison --output ../FollowUpReplay.json
```

## Figure index

| Paper | Baseline evidence | What to look for |
| --- | --- | --- |
| [1. Event construction and evaluation](../../Figures/RealMarket/paper-00-study-pipeline.pdf) | | Four boxes for market inputs, breakout features and labels, chronological splits, and fitting, freezing, and scoring |
| [2. Three-model ranking](../../Figures/RealMarket/paper-04-model-comparison.pdf) | | Validation-selected models on the same 2025 events, with AP in the legend |
| [3. Operating points](../../Figures/RealMarket/paper-01-precision-recall.pdf) | [1. Logistic and fixed-rule cutoffs](../../Figures/RealMarket/01-test-precision-recall.svg) | An open circle for logistic F1, a filled circle for tighter logistic, and squares for the rule’s 484-alert and all-event settings |
| | [2. Logistic confusion matrix](../../Figures/RealMarket/02-confusion-at-f1.svg) | Actual and predicted counts at the validation-selected logistic F1 cutoff |
| [4. Breakout-distance quartiles](../../Figures/RealMarket/paper-02-breakout-distance.pdf) | [3. Breakout-distance quartiles](../../Figures/RealMarket/03-breakout-distance.svg) | 2025 failure rates on the same training-defined bins and a common 0–50% scale |
| [5. Adjusted closes in USD](../../Figures/RealMarket/paper-03-error-paths.pdf) | [4. Closes relative to resistance](../../Figures/RealMarket/04-error-price-paths.svg) | PLTR then LW, with open markers at the signal close, filled markers at day five, and a dashed resistance line |

[Shared figure settings](figure_style.py) define colors, line patterns, axis ticks, and case order. The [paper renderer](render_paper_figures.py) exports PDF/PNG pairs, and the [evidence renderer](render_evidence.py) writes the SVGs and baseline PDF. Precision–recall curves use the saved thresholds with a common step convention. Average precision comes from the saved metrics. The dotted prevalence line marks the 36.4% 2025 failure rate. The case panels use dollars in the paper and a common percent-from-resistance scale in the evidence PDF.

## Reproduce

From the extracted bundle root, run `bash replay.sh`. From this directory, run `bash ../../replay.sh`. The script manages its own Python 3.12 environment and writes each replay to a new output folder. See the [bundle README](../../README.md#reproduce) for macOS setup and the Python override.

The pipeline fits on 2016–2022 and selects settings using 2023–2024. Each run writes its model policy and thresholds before opening the 2025 event file. Compare a replay of this bundle against the included event ledgers, model results, verification receipt, and evidence figures.
