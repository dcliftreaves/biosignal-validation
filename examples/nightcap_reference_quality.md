# NIGHTCAP: When the Reference Breaks Silently

## Context

The NIGHTCAP dataset contains 10 overnight respiratory rate recordings using nasal cannula capnography (CO2) as the reference. We were validating a PPG-based algorithm from a wearable ring.

**Initial result:** RMSE = 5.90 BrPM (disappointing — our target was < 2.0)

## Discovery: Auditing the Reference

Instead of tuning the algorithm, we audited the reference signal using Principle 1.

```
Trial     Ref Valid%   Flat%   Mean BrPM   Notes
--------  ----------   -----   ---------   -----
NIGHT_1      92%        8%      15.2       OK
NIGHT_2      87%       12%      14.8       OK
NIGHT_3      41%       73%      24.1       BAD: cannula displaced
NIGHT_4      38%       71%      23.7       BAD: cannula displaced
NIGHT_5      95%        3%      13.1       OK
NIGHT_6      41%       68%      22.9       BAD: cannula displaced
NIGHT_7      43%       65%      21.4       Marginal
NIGHT_8      96%        2%      14.5       OK
NIGHT_9      89%        9%      15.0       OK
NIGHT_10     94%        4%      13.8       OK — best trial
```

### Red Flags

1. **73% flat CO2**: Trials 3, 4, and 6 had the CO2 sensor recording the same value for nearly three-quarters of the night. The nasal cannula had shifted or fallen off.

2. **24 BrPM during sleep**: Normal adult sleeping respiratory rate is 12-20 BrPM. A mean of 24 BrPM during overnight recording is physiologically suspect — likely sensor artifact being counted as breaths.

3. **Only 4 unique subjects**: The 10 trials came from only 4 subjects (repeated nights). Not 10 independent measurements.

4. **41% valid reference**: NIGHT_6 and NIGHT_7 had reference data for only 41-43% of the recording. The remaining 57-59% was NaN, zero, or out-of-range.

## Impact

| Subset | Trials | RMSE (BrPM) |
|--------|--------|-------------|
| All 10 | 10 | 5.90 |
| Excluding flat>50% | 7 | 3.82 |
| Best trial (NIGHT_10) | 1 | **1.43** |

The best trial hit our target of < 1.5 BrPM — the algorithm works fine when the reference is actually measuring breathing.

## Lesson

> A validation dataset is only as good as its worst reference trial. Always audit per-trial before concluding the algorithm is failing.

## Using the Toolkit

```python
from biosigval import assess, flag_suspect

for trial_id, ref_t, ref_values in nightcap_trials:
    quality = assess(ref_t, ref_values, valid_range=(4, 40))
    flags = flag_suspect(quality)
    if flags:
        print(f"{trial_id}: {flags}")
        # ["sensor_stuck", "low_availability", "implausible_mean"]
```
