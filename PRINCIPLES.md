# The Four Principles of Biosignal Validation

These principles emerged from validating a PPG-based respiratory rate algorithm against EKG, capnography, and polysomnography references across five datasets (>150 trials). Every principle addresses a failure mode we encountered — and initially misattributed to the algorithm.

---

## Principle 1: Always Question Ground Truth

**Your reference device is a sensor too. It has failure modes. Audit it before trusting it.**

### The Problem

Validation assumes the reference is truth. In practice, reference signals suffer from:
- **Sensor sticking** — flat values for minutes (common with nasal cannula CO2)
- **Dropouts** — NaN/zero runs that survive interpolation silently
- **Physiological implausibility** — values outside normal range indicate artifact, not biology
- **Sample density** — sparse references get interpolated into false precision

### What to Check

For every reference trial, compute:

| Check | How | Red Flag |
|-------|-----|----------|
| Valid % | `non-NaN, non-zero, in-range / total` | < 80% |
| Flat % | `consecutive identical values / total` | > 20% |
| Jump % | `abs(diff) > threshold / total` | > 5% |
| Distribution | Histogram vs. physiological range | Bimodal or extreme mean |
| Gap analysis | Max gap duration, gap count | Max gap > 2 min |

### Worked Example: NIGHTCAP CO2 Reference

We had 10 overnight capnography trials. Aggregate RMSE was 5.90 BrPM — disappointing. Before blaming the algorithm, we audited the reference:

```
Trial   Valid%   Flat%   Mean BrPM   Unique Subjects
------  ------   -----   ---------   ---------------
NIGHT_1   92%     8%      15.2        Subject A
NIGHT_2   87%    12%      14.8        Subject A
NIGHT_3   41%    73%      24.1        Subject B    <-- suspect
NIGHT_4   38%    71%      23.7        Subject B    <-- suspect
NIGHT_5   95%     3%      13.1        Subject C
NIGHT_6   41%    68%      22.9        Subject B    <-- suspect
NIGHT_7   43%    65%      21.4        Subject D
NIGHT_8   96%     2%      14.5        Subject C
NIGHT_9   89%     9%      15.0        Subject A
NIGHT_10  94%     4%      13.8        Subject C
```

**Findings:**
- Only **4 unique subjects** across 10 trials (not 10 independent measurements)
- Trials 3, 4, 6 had **65-73% flat CO2** — the nasal cannula was dislodged
- Those same trials showed mean breathing rates of 21-24 BrPM during sleep (normal: 12-20)
- After excluding suspect trials, RMSE on the best trial dropped to **1.43 BrPM**

**The algorithm wasn't failing. The reference was broken.**

### Toolkit

```python
from biosigval import assess, flag_suspect

quality = assess(ref_timestamps, ref_values, valid_range=(4, 40), jump_threshold=5.0)
print(quality.valid_pct, quality.pct_flat, quality.mean)
print(flag_suspect(quality))  # ["sensor_stuck", "implausible_mean"]
```

---

## Principle 2: Question Temporal Alignment

**Devices have independent clocks. A 30-second offset silently inflates your RMSE by 2-5x.**

### The Problem

Two devices recording simultaneously will have:
- **Clock offset** — different time-zero references (epoch vs. relative vs. NTP-synced)
- **Clock drift** — crystals age differently; 1 ppm = 3.6 s/hour
- **Edge effects** — algorithms need warmup; references have startup transients
- **Resampling artifacts** — interpolating to a common grid introduces phase shifts

### What to Check

| Check | How | Red Flag |
|-------|-----|----------|
| Offset sweep | Slide prediction +-120s, find min RMSE | Best offset > 10s from zero |
| Edge analysis | RMSE for first 5 min, middle, last 5 min | Edge RMSE > 2x interior |
| Lag curve shape | Plot RMSE vs. offset | No clear minimum = signals uncorrelated |

### Worked Example: CSMA Sleep Lab

We validated against polysomnography (NPSG) respiratory rate. Initial RMSE: 4.24 BrPM at zero offset.

Running an offset sweep revealed:

```
Offset (s)   RMSE (BrPM)
----------   -----------
  -60          3.91
  -30          1.79    <-- minimum
  -27          1.76    <-- true optimum
    0          4.24    <-- where we were
  +30          5.12
  +60          5.89
```

The ring's clock was **27 seconds behind** the NPSG. After correcting:
- RMSE dropped from 4.24 to 1.79 (58% reduction)
- The offset varied per-trial from -70s to +36s (median -27s)

Additionally, trimming the first 2 minutes (algorithm warmup) and last 1 minute (end-of-recording artifacts) improved interior RMSE by another 15%.

**More than half our "error" was clock mismatch, not algorithmic.**

### Toolkit

```python
from biosigval import check_alignment

result = check_alignment(pred_t, pred, ref_t, ref, max_lag=120, step=1)
print(f"Best offset: {result.best_offset_s}s  (RMSE: {result.best_rmse:.2f})")
print(f"Zero-offset RMSE: {result.zero_offset_rmse:.2f}")
print(f"Improvement: {result.improvement_pct:.1f}%")
print(f"Edge analysis: warmup={result.edge_analysis['warmup_rmse']:.2f}, "
      f"interior={result.edge_analysis['interior_rmse']:.2f}")
```

---

## Principle 3: Check Data Availability

**Metrics are only meaningful where both signals co-exist. Gaps and dropouts silently corrupt results.**

### The Problem

Real-world recordings have:
- **Sensor removal** — bathroom breaks, repositioning, electrode changes
- **Bluetooth dropouts** — seconds to minutes of missing data
- **Variable sampling** — one device at 1 Hz, another at 0.1 Hz
- **Mismatched domains** — prediction runs 8 hours, reference only covers 6

### What to Check

| Check | How | Red Flag |
|-------|-----|----------|
| Overlap | Intersection of time domains | < 80% of shorter signal |
| Gap count | Segments where dt > threshold | > 5 gaps per hour |
| Gap duration | Longest gap in each signal | > 2 min without flagging |
| Co-existence | % of epochs where both signals have valid data within tolerance | < 70% |
| Density ratio | Samples per minute: pred vs. ref | > 10x mismatch |

### Worked Example: NIGHTCAP Availability

Two of our overnight trials looked fine in aggregate but had severe availability issues:

```
Trial    Pred Duration   Ref Duration   Overlap   Ref Valid%   Co-exist%
------   -------------   ------------   -------   ----------   ---------
NIGHT_5  8.2 hr          7.9 hr         96%       95%          91%    <-- good
NIGHT_6  7.8 hr          8.1 hr         96%       41%          39%    <-- unusable
NIGHT_7  8.5 hr          7.6 hr         89%       43%          38%    <-- unusable
```

NIGHT_6 and NIGHT_7 had reference signals present for 8 hours but **valid for only 41-43%** of that time. The CO2 sensor was recording zeros/NaN for the majority of the night. Including these trials pulled the aggregate RMSE up by 2+ BrPM.

### Toolkit

```python
from biosigval import check_availability

avail = check_availability(pred_t, pred, ref_t, ref, gap_threshold=60)
print(f"Overlap: {avail.overlap_pct:.1f}%  Co-exist: {avail.coexist_pct:.1f}%")
print(f"Pred gaps: {avail.pred_gap_count}  Ref gaps: {avail.ref_gap_count}")
```

---

## Principle 4: Do This Per-Trial, Per-Study

**Aggregate metrics hide pathological trials. Every trial gets its own report card.**

### The Problem

A dataset of 12 trials with aggregate RMSE = 2.5 could contain:
- 9 excellent trials (RMSE < 1.5) + 3 pathological trials (RMSE > 6.0)
- Or 12 mediocre trials (RMSE ~ 2.5 each)

These tell completely different stories about your algorithm, but the aggregate hides the difference. Worse, the pathological trials often have identifiable causes (bad reference, misalignment, low availability) that would be clear per-trial but invisible in the mean.

### What to Do

1. **Compute metrics per-trial** — never skip to aggregate
2. **Sort by RMSE** — examine the worst trials first
3. **Cross-reference** — check if bad trials also flagged by Principles 1-3
4. **Categorize** — each trial is one of:
   - **Good** (RMSE < target) — validates the algorithm
   - **Explainable** (bad reference/alignment/availability) — validates the validation
   - **Algorithmic failure** (clean data, high error) — actionable feedback
5. **Report both** — aggregate with and without pathological trials

### Worked Example: CSMA Per-Trial

Aggregate RMSE across 12 sleep lab trials: 1.86 BrPM. Looks fine. But per-trial:

```
Trial      n     RMSE    Ref Valid%   Note
--------   ---   ------  ----------   ----
CSMA_110   312   0.99    98%          Excellent
CSMA_116   287   1.23    95%          Excellent
CSMA_118   265   1.31    96%          Good
CSMA_120   298   1.45    94%          Good
CSMA_125   245   1.67    91%          Acceptable
CSMA_128   276   1.78    93%          Acceptable
CSMA_130   234   1.92    89%          Acceptable
CSMA_132   198   2.34    85%          Moderate — shorter recording
CSMA_134   187   2.81    82%          Moderate — some gaps
CSMA_112    89   5.43    67%          Suspect — low n, low availability
CSMA_136    72   6.12    58%          Pathological — insufficient data
CSMA_114    45   7.89    34%          Pathological — reference mostly invalid
```

**Key insight:** 3 of 12 trials (25%) had n < 120 and reference validity < 70%. These weren't algorithm failures — they were data quality failures. After applying Principles 1-3 to exclude them, RMSE dropped to 1.49 at 61% availability.

Also in the EKG study: aggregate RMSE = 4.70 across 51 daytime trials. But 7 trials had RMSE > 8.0 due to harmonic confusion (algorithm predicted half or double the true rate). These were identifiable per-trial and could be specifically targeted for algorithmic improvement.

### Toolkit

```python
from biosigval import full_trial_report, dataset_report

reports = []
for trial_id, pred_t, pred, ref_t, ref in trials:
    report = full_trial_report(trial_id, pred_t, pred, ref_t, ref,
                               valid_range=(4, 40))
    reports.append(report)

print(dataset_report(reports))
# Prints summary table sorted by RMSE with grades and warnings
```

---

## Summary Checklist

Before reporting any validation result, confirm:

- [ ] Reference signal audited per-trial (valid %, flat %, plausible range)
- [ ] Clock offset swept and corrected per-trial
- [ ] Edge effects (warmup/cooldown) trimmed or reported
- [ ] Data availability quantified; co-existence % reported
- [ ] Metrics reported per-trial, not just aggregate
- [ ] Pathological trials identified and categorized (bad data vs. algorithm failure)
- [ ] Aggregate reported with and without exclusions, with justification

**If you skip these steps, you are validating your validation pipeline, not your algorithm.**
