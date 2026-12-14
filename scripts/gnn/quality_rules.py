"""Causal, data-independent PM2.5 quality rules.

The rules are fixed a priori (no parameter is fitted on any data), and
each flag at time t uses only observations at or before t, so applying
them to inputs cannot leak future information:

1. Physical range: PM2.5 < 0 or > 1000 ug/m3 is invalid.
2. Stuck sensor: a value identical to each of the previous five hourly
   values (a trailing run of >= 6 identical readings) is invalid.
   Gaps (NaN) break a run.
"""

import numpy as np

PM_MIN = 0.0
PM_MAX = 1000.0
STUCK_RUN_HOURS = 6


def range_flags(pm):
    with np.errstate(invalid="ignore"):
        return np.isfinite(pm) & ((pm < PM_MIN) | (pm > PM_MAX))


def stuck_flags(pm, run_hours=STUCK_RUN_HOURS):
    """pm: array (T, N). Flags t when pm[t-run+1 .. t] are all equal."""
    pm = np.asarray(pm, dtype=np.float64)
    flags = np.zeros(pm.shape, dtype=bool)
    if pm.shape[0] < run_hours:
        return flags
    same_as_previous = np.zeros(pm.shape, dtype=bool)
    same_as_previous[1:] = (
        np.isfinite(pm[1:]) & np.isfinite(pm[:-1]) & (pm[1:] == pm[:-1])
    )
    # run length of consecutive "same as previous" ending at t
    run = np.zeros(pm.shape, dtype=np.int32)
    for t in range(1, pm.shape[0]):
        run[t] = np.where(same_as_previous[t], run[t - 1] + 1, 0)
    flags = run >= (run_hours - 1)
    return flags


def apply_quality_rules(pm):
    """Return (clean_pm, range_mask, stuck_mask)."""
    r = range_flags(pm)
    s = stuck_flags(pm)
    clean = np.array(pm, dtype=np.float32, copy=True)
    clean[r | s] = np.nan
    return clean, r, s
