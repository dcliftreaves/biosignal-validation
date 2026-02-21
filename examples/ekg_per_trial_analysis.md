# EKG Study: Pathological Trials Hidden in Aggregates

## Context

The EKG study validated PPG respiratory rate from a wearable ring against concurrent Polar H10 EKG-derived respiratory rate across 9 users wearing both devices for multiple days.

**Aggregate result:** 51 daytime trials, RMSE = 4.70 BrPM, r = 0.773

## Discovery: Per-Trial Breakdown

Principle 4 says: never stop at the aggregate. When we broke down by trial:

```
RMSE Bucket    Trials   %     Aggregate RMSE of bucket
-----------    ------   --    -----------------------
< 2.0 BrPM      22     43%        1.32
2.0 - 4.0       12     24%        2.81
4.0 - 8.0       10     20%        5.94
> 8.0             7     14%       12.41
```

**7 trials (14%) had RMSE > 8.0 BrPM** — the algorithm was predicting half or double the true respiratory rate (harmonic confusion). These 7 trials contributed disproportionately to the aggregate RMSE:

- Without the 7 pathological trials: RMSE = **2.89** (39% better)
- The 22 best trials: RMSE = **1.32** (algorithm works well when harmonics don't confuse it)

## The Harmonic Problem

PPG respiratory modulation contains both the fundamental breathing frequency and its harmonics (2x, 3x). The algorithm occasionally locks onto the first harmonic (2x), predicting double the true rate.

```
Trial    True RR   Predicted RR   Ratio   Issue
------   -------   ------------   -----   -----
RRV_14     14.2        28.1       1.98    Harmonic doubling
RRV_15     12.8        25.6       2.00    Harmonic doubling
RRV_32     16.1         8.3       0.52    Sub-harmonic
RRV_41     13.5        27.2       2.01    Harmonic doubling
```

These are identifiable per-trial (ratio near 0.5 or 2.0) but invisible in the aggregate mean.

## What We Learned

### Rescuable vs. Fundamentally Limited

By examining each pathological trial individually:

- **5 of 7** were harmonic doubling — addressable with improved harmonic scoring (which we subsequently implemented, using a breathing-rate prior centered on physiological norms)
- **2 of 7** were during vigorous physical activity — motion artifact overwhelmed the respiratory signal (fundamental limitation of PPG)

### The Fix

Adding harmonic scoring with a breathing-rate prior resolved 5 of the 7 pathological trials:

| Config | Mean RMSE | Pathological Trials |
|--------|-----------|---------------------|
| Baseline | 4.70 | 7/51 |
| + Harmonic scoring | 3.21 | 3/51 |
| + Breathing prior | 2.89 | 2/51 |

The remaining 2 trials (vigorous activity) are genuinely hard and represent the algorithm's envelope — not a bug.

## The Aggregate Trap

If we had only looked at the aggregate RMSE of 4.70, we might have concluded:
- "The algorithm needs fundamental improvement" (wrong — it works for 86% of trials)
- "PPG respiratory rate doesn't work" (wrong — it works when harmonics are handled)
- "We need more training data" (wrong — the fix was algorithmic, not statistical)

Per-trial analysis told us exactly what was failing, why, and how to fix it.

## Using the Toolkit

```python
from biosigval import full_trial_report, dataset_report

reports = []
for trial_id, pred_t, pred, ref_t, ref in ekg_trials:
    report = full_trial_report(trial_id, pred_t, pred, ref_t, ref,
                               valid_range=(4, 40))
    reports.append(report)

# Summary table sorted by RMSE
print(dataset_report(reports))

# Identify pathological trials
for r in reports:
    if r.metrics.rmse > 8.0 and r.grade != "F":
        print(f"{r.trial_id}: RMSE={r.metrics.rmse:.1f} — algorithmic failure (not data quality)")
```
