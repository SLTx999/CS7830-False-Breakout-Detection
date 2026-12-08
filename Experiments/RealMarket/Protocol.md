# Real-market false-breakout protocol

Frozen before model fitting on December 7, 2026.

## Question and source

Can six measurements available at an upside breakout close distinguish subsequent false breakouts from breakouts that stay above the previous high? The analysis covers daily bars from January 2016 through December 2025. The source is a pinned public compilation of historical S&P 500 membership, daily traded bars, and SPY, with a late-2015 window for feature warmup. It uses several vendors, including Yahoo Finance, and differs from the Yahoo Finance-only download proposed initially.

Use the constituent membership interval in effect on the event date. Use SPY dates as the session calendar. Apply each bar's adjusted-close-to-close factor to the open, high, low, and close. Use supplied volume without adjustment. Exclude provider-flagged non-trading days, flagged price-adjustment anomalies, ineligible bars, and stock splits within the feature or label window. Provider symbol labels and point-in-time membership are retained, including labels for acquired or delisted names.

## Events and outcomes

An upside breakout is a close above the highest adjusted high of the previous 20 sessions, after the immediately prior close was at or below its own previous-20-session high. Keep at most one eligible signal for a ticker in a rolling five-session cooldown after a declared signal. Apply that cooldown before looking at the outcome. The observation and prediction time is the event close.

The binary outcome is positive when the adjusted close exactly five exchange sessions later is below the original resistance level. Equality does not count as failure. Other sessions between the event and label must have a traded bar. A missing or ambiguous price window is excluded and counted. Membership is required at the signal date. Incomplete outcome windows can exclude some securities near suspensions or delisting.

## Predictors

1. Breakout distance as a percentage of prior resistance.
2. 20-session adjusted close return.
3. Event-day volume divided by the mean volume of the prior 20 sessions.
4. Fourteen-session mean true range as a percentage of the event close.
5. SPY five-session adjusted close return.
6. Event-day adjusted open relative to the immediately prior adjusted close.

Dates and ticker labels are join and audit keys. They do not enter the model.

## Training and test

- Training dates are 2016–2022, validation dates are 2023–2024, and test dates are 2025. Exclude an event when its five-session outcome date falls in a later partition or beyond 2025.
- Use the fixed volume and SPY rule. Assign 0.65 when the volume ratio is below 1.2 and the SPY return is at most zero, and 0.35 otherwise. Use a 0.5 rule cutoff. Use training prevalence as a constant-score ranking reference.
- Fit logistic regression with an unpenalized intercept, training-only feature standardization, and L2 penalties 0.01, 0.05, and 0.2. Select the penalty by validation average precision with stronger regularization on exact ties. Select its cutoff by validation F1 with the higher cutoff on exact ties. Also freeze a stricter model cutoff that produces the largest validation alert count at or below the fixed rule alert count, without breaking score ties.
- Repeat model selection using the same process with the SPY feature omitted as the predefined ablation. Record parameters and cutoffs before scoring any 2025 labels. The full model remains the primary comparison.
- Report grouped-tie average precision, positive prevalence, ROC AUC, F1, precision, recall, and confusion counts. Summarize false-alert workload separately. Report a conditional 95% percentile range for the AP gain over the fixed rule by resampling whole test months with replacement 499 times using seed 783120.
- Choose the highest-scoring false positive and lowest-scoring false negative at the full model's validation F1 cutoff. Show the price path and reported scores with the exact event ID.

This is a retrospective event classification experiment. It does not measure portfolio returns or establish how the thresholds would perform under future market conditions.
