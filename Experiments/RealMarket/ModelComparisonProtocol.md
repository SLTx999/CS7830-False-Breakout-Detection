# Follow-up comparison of tree ensembles

Recorded December 7, 2026, before these model runs. The 2025 results for logistic regression had already been reviewed. The follow-up completes the classification comparison described in the proposal reply. It is a retrospective comparison on the existing holdout.

Use the existing hashed event files and their six event-close predictors. Preserve the 2016–2022 training, 2023–2024 validation, and 2025 holdout splits. Use exactly the original false-breakout label. Reuse the frozen six-feature logistic regression from the baseline analysis, including both of its validation-selected cutoffs.

Fit three candidates per ensemble on training only:

- Random forest, 200 trees, maximum depths 3, 6, and 10, minimum leaf size 40, square-root feature sampling, and bootstrap sampling.
- Gradient boosting with log loss, 150 trees, learning rate 0.05, maximum depths 1, 2, and 3, minimum leaf size 40, and full subsampling.

Use scikit-learn 1.8.0, random state 7830, and one worker for the random forest. Pass the original numeric features to both tree methods. Select the highest validation average precision within each family. Exact ties favor the shallower setting. Freeze each selected setting and its validation F1 cutoff before reading the 2025 event file. The F1 cutoff uses the highest threshold on exact ties. Also freeze the cutoff giving the highest validation alert count at or below the fixed rule's 826 validation alerts, keeping tied scores together. These thresholds target a similar review workload on validation. Test workloads may differ.

Score all three learned models on identical events and report grouped-tie average precision, ROC AUC, precision, recall, F1, the cutoff, alert counts, and confusion matrices. Use the same paired month-resampling procedure as the initial analysis to describe each ensemble's 2025 average-precision difference from logistic regression. The intervals are exploratory and conditional on these fits and this observed year. Preserve the original logistic regression study, its fixed-rule comparison and SPY ablation as the original analysis.
