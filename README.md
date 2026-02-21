# biosignal-validation

A toolkit for validating biosignal algorithms against reference devices.

Born from months of respiratory-rate validation (PPG ring vs. EKG chest strap vs. sleep-lab capnography), this repo codifies the hard-won lessons into reusable checks. The core insight: **most validation failures are not algorithm failures — they are failures of the validation itself.**

## The Four Principles

See [PRINCIPLES.md](PRINCIPLES.md) for the full guide with worked examples.

1. **Always Question Ground Truth** — Your reference is a sensor too. Audit it.
2. **Question Temporal Alignment** — Independent clocks drift. Edge effects hide in aggregates.
3. **Check Data Availability** — Gaps, dropouts, and density mismatches silently corrupt metrics.
4. **Do This Per-Trial** — Aggregate metrics hide pathological trials that distort conclusions.

## Quick Start

```bash
pip install -e .
```

```python
import numpy as np
from biosigval import Metrics, assess, check_alignment, check_availability, full_trial_report

pred_t = np.arange(0, 3600, 30)       # 30s epochs over 1 hour
pred   = 14 + np.random.randn(len(pred_t)) * 1.5
ref_t  = np.arange(0, 3600, 10)       # 10s reference
ref    = 14 + np.random.randn(len(ref_t)) * 1.0

# Individual checks
m = Metrics.compute(pred[:len(ref_t)], ref)           # standard metrics
q = assess(ref_t, ref, valid_range=(4, 40))            # reference quality
a = check_alignment(pred_t, pred, ref_t, ref)          # clock offset sweep
v = check_availability(pred_t, pred, ref_t, ref)       # overlap & gaps

# Full report card
report = full_trial_report("trial_01", pred_t, pred, ref_t, ref,
                           valid_range=(4, 40))
print(report.grade, report.warnings)
```

## Package Structure

| Module | Purpose |
|--------|---------|
| `metrics` | RMSE, MAE, Pearson r, Bland-Altman, per-trial and dataset results |
| `ground_truth` | Reference signal quality: flat %, jumps, gaps, out-of-range |
| `alignment` | Clock-offset sweep, edge trimming, common-grid interpolation |
| `availability` | Signal overlap, gap detection, co-existence analysis |
| `confidence` | Quality gating and threshold optimization |
| `reporting` | Per-trial report cards with grades and warnings |

## Examples

Real validation stories from the EKG project:

- [NIGHTCAP Reference Quality](examples/nightcap_reference_quality.md) — 73% flat CO2, only 4 unique subjects
- [CSMA Alignment Fix](examples/csma_alignment_fix.md) — -27s clock offset hiding in aggregates
- [EKG Per-Trial Analysis](examples/ekg_per_trial_analysis.md) — pathological trials masked by means

## License

MIT
