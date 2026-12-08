# CS-7830 Final Project | Pilot Bundle

**Machine Learning-Based Detection of False Breakouts in Equity Markets**  
Sean Terando, project 20

The [class-template PDF](Report/CS7830-Final-Report.pdf) is the final project paper. This archive includes the code, figures, results, and data required to reproduce the study.

| Folder | Contents |
| --- | --- |
| [Report](Report) | Class-template paper in PDF and Word, plus a separate technical evidence PDF for the logistic baseline |
| [Experiments/RealMarket](Experiments/RealMarket) | Event construction, model fitting, figure generation, independent checks, pinned requirements, frozen configuration, and scored results |
| [Figures/RealMarket](Figures/RealMarket) | Paper figures as PNG and PDF, larger evidence charts as SVG, and the data behind the distance-quartile chart |
| [Data/MarketInputs](Data/MarketInputs) | The complete study subset of daily bars and the original membership intervals, flags, provider renames, and source receipts |
| [Data/RealMarketEvents](Data/RealMarketEvents) | Gzipped event tables for training, validation, and testing, with row counts, exclusion audits, and checksums |

The [figure index](Experiments/RealMarket/README.md#figure-index) maps each paper and evidence figure to its exported file. Paper Figure 2 compares the three classifiers. Paper Figure 3 and baseline evidence Figure 1 show the same logistic cutoffs and the fixed rule’s two nonempty settings. The separate [Logistic Baseline Evidence PDF](Report/RealMarket/RealMarket-Results-Evidence.pdf) documents those checks and the ablation.

## Data scope

The price file contains 1,605,723 rows from the December 5, 2026, [market data release](https://github.com/Johnbrick123/sp500-data/releases/tag/data). It preserves the OHLC, adjusted close, volume, split, and source fields for every row the study reads, covering SPY and eligible historical ticker labels from October 1, 2015, through December 31, 2025. Late 2015 provides feature warmup. The original source receipt records the upstream files. The package receipt records the checksums of the files included here.

## Reproduce

From the project folder, run:

```sh
bash replay.sh
```

The script creates a local Python 3.12 environment in `.venv-replay` and uses it directly on every run. Each run saves its events, results, verification receipts, figures, and technical evidence PDF under a new folder in `replays/`. Installing dependencies on the first run uses your configured package index. The experiment itself runs offline on the included data.

If Python 3.12 is missing on macOS with Homebrew, run `brew install python@3.12` once, then run the replay command again. If Python 3.12 is already installed in a custom location, use that interpreter when setting up the replay environment:

```sh
REPLAY_PYTHON="/path/to/python3.12" bash replay.sh
```

The verification checks the historical membership and outcome dates for 42,431 events, reconstructs 51,668 probabilities and rule scores, independently checks 74 raw price windows, and reproduces 499 month resamples. The replay also writes [FollowUpResults.json](Experiments/RealMarket/FollowUpResults.json) for the distance-only benchmark and the alternate failure label. Both checks reuse the 2025 events. The evidence verifier checks the separate evidence PDF and SVGs. The class-template paper compares logistic regression, random forest, and gradient boosting and includes five print figures. The three classifiers use the same predictors, labels, splits, and metrics. The tree settings and cutoffs were selected on validation. Their comparison reuses the previously reviewed 2025 holdout. A second verifier checks 38,751 saved scores, 12 sets of cutoff metrics, and 998 paired month resamples. The separate evidence PDF documents the logistic, rule, and SPY-ablation analysis.

To check the packaged file digests, run `shasum -a 256 -c SHA256SUMS.txt` from the bundle root.
