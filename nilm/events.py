"""Steady-state edge detector.

A sample is *steady* when every value in a centred window around it lies within a
tolerance band max(tol_abs, tol_rel * P). Runs of steady samples are steady segments;
the samples between two consecutive segments are a transition. When the level after a
transition differs from the level before it by at least `min_step`, that is an event.

Levels are means of the last / first `edge` samples of the neighbouring steady segments,
so transition samples (inrush spikes, ramps) never enter dP. No event is reported across
missing data or across transitions longer than `max_transition` samples.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class DetectorParams:
    window: int = 3          # samples in the steadiness window (odd)
    tol_abs: float = 10.0    # W
    tol_rel: float = 0.015   # fraction of the current power
    min_step: float = 30.0   # W, smallest |dP| reported
    max_transition: int = 30 # samples
    edge: int = 5            # samples averaged on each side
    min_segment: int = 3     # steady runs shorter than this are treated as transition


def detect_events(p: np.ndarray, params: DetectorParams = DetectorParams()) -> pd.DataFrame:
    """Return events with columns: start (first transition sample), end (first steady sample
    after it), p_before, p_after, dP. Positions are integer indices into `p`."""
    p = np.asarray(p, dtype=np.float64)
    s = pd.Series(p)
    w = params.window
    rng = (s.rolling(w, center=True).max() - s.rolling(w, center=True).min()).to_numpy()
    tol = np.maximum(params.tol_abs, params.tol_rel * np.abs(np.nan_to_num(p)))
    steady = rng <= tol  # NaN -> False, so windows touching missing data are never steady

    d = np.diff(np.r_[0, steady.astype(np.int8), 0])
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)  # ends exclusive
    keep = (ends - starts) >= params.min_segment  # very short plateaus (inrush peaks) are transition
    starts, ends = starts[keep], ends[keep]
    if len(starts) < 2:
        return pd.DataFrame(columns=["start", "end", "p_before", "p_after", "dP"])

    cs = np.r_[0.0, np.cumsum(np.nan_to_num(p))]
    k = np.minimum(params.edge, ends - starts)
    last_mean = (cs[ends] - cs[ends - k]) / k
    first_mean = (cs[starts + k] - cs[starts]) / k

    cnan = np.r_[0, np.cumsum(np.isnan(p))]
    t_start, t_end = ends[:-1], starts[1:]
    no_gap = (cnan[t_end] - cnan[t_start]) == 0
    dP = first_mean[1:] - last_mean[:-1]
    ok = no_gap & ((t_end - t_start) <= params.max_transition) & (np.abs(dP) >= params.min_step)
    return pd.DataFrame({
        "start": t_start[ok], "end": t_end[ok],
        "p_before": last_mean[:-1][ok], "p_after": first_mean[1:][ok], "dP": dP[ok],
    }).reset_index(drop=True)
