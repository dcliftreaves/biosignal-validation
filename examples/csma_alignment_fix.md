# CSMA: The 27-Second Clock Offset

## Context

The CSMA dataset contains 12 sleep lab (polysomnography) recordings with clinical-grade respiratory rate reference. We were validating a PPG wearable ring algorithm against the NPSG respiratory signal.

**Initial result:** RMSE = 4.24 BrPM at zero clock offset

## Discovery: Clock Offset Sweep

We swept prediction timestamps by -120s to +120s relative to the reference and computed RMSE at each offset (Principle 2).

```
Offset (s)   RMSE (BrPM)
----------   -----------
  -60          3.91
  -30          1.79
  -27          1.76    <-- true optimum
    0          4.24    <-- where we started
  +30          5.12
  +60          5.89
```

The ring's real-time clock was **27 seconds behind** the NPSG system. This is completely normal — consumer devices use crystal oscillators that drift 1-20 ppm, and they sync to different NTP servers (or don't sync at all during recording).

### Per-Trial Variation

The offset wasn't constant across trials:

```
Trial      Best Offset (s)
--------   ---------------
CSMA_110     -31
CSMA_112     -18
CSMA_114     -70
CSMA_116     -24
CSMA_118     -28
CSMA_120     -25
CSMA_125     -30
CSMA_128     -22
CSMA_130     +36
CSMA_132     -34
CSMA_134     -27
CSMA_136     -19
```

Median: -27s. But CSMA_130 was +36s — possibly the ring was restarted between sessions.

## Edge Effects

After correcting the clock offset, we found additional improvement by trimming edges (warmup/cooldown):

```
Segment       RMSE (BrPM)
---------     -----------
Full trial      1.79
Warmup (0-2min) 3.41
Interior        1.52
Cooldown (last 1min) 2.87
```

The algorithm needs ~2 minutes to converge after starting (particle filter warmup). Including this period inflated RMSE by 18%.

## Combined Impact

| Fix Applied | RMSE (BrPM) | Reduction |
|-------------|-------------|-----------|
| None (zero offset) | 4.24 | — |
| Clock offset (-27s) | 1.79 | 58% |
| + Edge trimming | 1.52 | 64% |
| + Confidence gating (q>=0.6) | 1.49 | 65% |

**Two-thirds of our "error" was measurement infrastructure, not algorithm.**

## The Alignment Bug

We also discovered a bug in our original alignment code. The ppg-rebased method was shifting predictions by the warm-up period (subtracting the algorithm's internal buffer time from timestamps). This was double-counting: applying the warm-up shift AND sweeping for clock offset. Direct alignment — using prediction timestamps as-is — was correct for 8 of 12 trials.

## Using the Toolkit

```python
from biosigval import check_alignment

result = check_alignment(pred_t, pred, ref_t, ref, max_lag=120, step=1)
print(f"Best offset: {result.best_offset_s:.0f}s")
print(f"RMSE: {result.zero_offset_rmse:.2f} -> {result.best_rmse:.2f}")
print(f"Warmup RMSE: {result.edge_analysis['warmup_rmse']:.2f}")
print(f"Interior RMSE: {result.edge_analysis['interior_rmse']:.2f}")
```
