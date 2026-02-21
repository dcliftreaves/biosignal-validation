"""biosigval — Biosignal validation toolkit."""

__version__ = "0.1.0"

from .metrics import Metrics, TrialResult, DatasetResult
from .ground_truth import assess, flag_suspect, ReferenceQuality
from .alignment import check_alignment, align_to_common_grid, valid_interp_mask
from .availability import check_availability, Availability
from .confidence import composite_score, find_threshold
from .reporting import full_trial_report, dataset_report, TrialReport
