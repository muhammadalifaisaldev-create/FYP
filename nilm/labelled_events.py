"""Evaluate the detector + a ΔP/ΔQ signature classifier on a labelled event list.

Input is an event list (one row per switching step), not a time series:

    time_seconds,delta_P_W,delta_Q_VAR,event_label,number_of_events
    635,-1400,-280,Bathroom_GFI_OFF;Dishwasher_OFF,2

Steps:
1. ``rebuild_series``: turn the event list into a 1 Hz aggregate P and Q
   series (baseline + cumulative sum of the steps, optional Gaussian noise).
2. ``nilm.detector.detect_pq``: run the step-change detector on P and read ΔQ
   from the same pre/post steady windows on Q.
3. ``nilm.classifier.SignatureClassifier``: nearest signature on (ΔP, ΔQ).
4. ``match_events`` / ``score``: match detections to labelled rows in time and
   count TP/FP/FN per appliance, each appliance in a row counting once.

``detect_pq``, ``SignatureClassifier`` and ``split_label`` are re-exported
here for older imports.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .classifier import SignatureClassifier, split_label  # noqa: F401
from .detector import detect_pq  # noqa: F401


# --------------------------------------------------------------------------- input
def load_labelled_events(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["labels"] = df.event_label.str.split(";")
    bad = df.labels.str.len() != df.number_of_events
    if bad.any():
        raise ValueError(f"number_of_events disagrees with event_label in rows {list(df.index[bad])}")
    return df


def rebuild_series(ev: pd.DataFrame, base_p: float = 100.0, base_q: float = 20.0,
                   pad_s: int = 60, noise_p: float = 0.0, noise_q: float = 0.0,
                   seed: int = 0) -> pd.DataFrame:
    """1 Hz series: value at second t includes every step with time_seconds <= t."""
    t = np.arange(0, int(ev.time_seconds.max()) + pad_s + 1)
    dp = np.zeros(len(t))
    dq = np.zeros(len(t))
    np.add.at(dp, ev.time_seconds.to_numpy(int), ev.delta_P_W.to_numpy(float))
    np.add.at(dq, ev.time_seconds.to_numpy(int), ev.delta_Q_VAR.to_numpy(float))
    rng = np.random.default_rng(seed)
    p = base_p + np.cumsum(dp) + rng.normal(0, noise_p, len(t)) * (noise_p > 0)
    q = base_q + np.cumsum(dq) + rng.normal(0, noise_q, len(t)) * (noise_q > 0)
    return pd.DataFrame({"t": t, "total_P_W": p, "total_Q_VAR": q})


# --------------------------------------------------------------------------- scoring
def match_events(det: pd.DataFrame, labelled: pd.DataFrame, tol_s: int = 2) -> list[list[int]]:
    """For each detection, the labelled rows it covers.

    A detection covers every not-yet-used row whose time lies between the
    start of its transition and the first sample of its post-step steady
    window, widened by ``tol_s`` seconds. For an isolated step that is just
    ``t ± tol_s``; when two steps are closer than the detector window (so the
    detector reports one step for both) the span includes both. Each row is
    used at most once; detections are processed in time order.
    """
    used = np.zeros(len(labelled), bool)
    lt = labelled.time_seconds.to_numpy()
    t0 = det.t.to_numpy() - det.idx.to_numpy()         # index -> seconds offset
    out = []
    for off, s, e in zip(t0, det.trans_start.to_numpy(), det.post_start.to_numpy()):
        lo, hi = off + s - tol_s, off + e + tol_s
        idx = np.flatnonzero((~used) & (lt >= lo) & (lt <= hi))
        used[idx] = True
        out.append(list(idx))
    return out


def score(true_sets: list[list[str]], pred_sets: list[list[str]]) -> pd.DataFrame:
    """Per-appliance TP/FP/FN. Labels are appliance_STATE; a prediction counts
    as TP only if appliance and ON/OFF state both match."""
    from collections import Counter
    tp, fp, fn = Counter(), Counter(), Counter()
    for t, p in zip(true_sets, pred_sets):
        tc, pc = Counter(t), Counter(p)
        for lbl in set(tc) | set(pc):
            app = split_label(lbl)[0]
            m = min(tc[lbl], pc[lbl])
            tp[app] += m
            fp[app] += pc[lbl] - m
            fn[app] += tc[lbl] - m
    apps = sorted(set(tp) | set(fp) | set(fn))
    df = pd.DataFrame({"appliance": apps,
                       "tp": [tp[a] for a in apps], "fp": [fp[a] for a in apps],
                       "fn": [fn[a] for a in apps]})
    df["support"] = df.tp + df.fn
    df["precision"] = df.tp / (df.tp + df.fp).replace(0, np.nan)
    df["recall"] = df.tp / df.support.replace(0, np.nan)
    df["f1"] = 2 * df.precision * df.recall / (df.precision + df.recall)
    return df


def summary_row(df: pd.DataFrame, name: str) -> pd.Series:
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    p, r = tp / (tp + fp), tp / (tp + fn)
    return pd.Series({"appliance": name, "tp": tp, "fp": fp, "fn": fn, "support": tp + fn,
                      "precision": p, "recall": r, "f1": 2 * p * r / (p + r)})
