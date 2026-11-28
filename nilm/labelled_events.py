"""Evaluate the detector + a ΔP/ΔQ signature classifier on a labelled event list.

Input is an event list (one row per switching step), not a time series:

    time_seconds,delta_P_W,delta_Q_VAR,event_label,number_of_events
    635,-1400,-280,Bathroom_GFI_OFF;Dishwasher_OFF,2

Steps:
1. ``rebuild_series``: turn the event list into a 1 Hz aggregate P and Q
   series (baseline + cumulative sum of the steps, optional Gaussian noise).
2. ``detect_pq``: run the existing step-change detector on P and read ΔQ
   from the same pre/post steady windows on Q.
3. ``SignatureClassifier``: nearest signature on (ΔP, ΔQ). Candidates are one
   appliance switching ON or OFF, or two appliances switching in the same
   detected step (both ON, both OFF, or one of each), so merged events can be
   explained. Signatures are learned from the labelled single-appliance rows.
4. ``match_and_score``: match detections to labelled rows in time and count
   TP/FP/FN per appliance, each appliance in a row counting once.
"""
from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np
import pandas as pd

from .events import DetectorParams, detect_events


# --------------------------------------------------------------------------- input
def load_labelled_events(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["labels"] = df.event_label.str.split(";")
    bad = df.labels.str.len() != df.number_of_events
    if bad.any():
        raise ValueError(f"number_of_events disagrees with event_label in rows {list(df.index[bad])}")
    return df


def split_label(lbl: str) -> tuple[str, str]:
    app, state = lbl.rsplit("_", 1)
    return app, state.upper()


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


# --------------------------------------------------------------------------- detection
def detect_pq(series: pd.DataFrame, prm: DetectorParams) -> pd.DataFrame:
    p = series.total_P_W.to_numpy(float)
    q = series.total_Q_VAR.to_numpy(float)
    ev = detect_events(p, prm, timestamps=series.t.to_numpy())
    if len(ev) == 0:
        return ev.assign(delta_q=[])
    ev["delta_q"] = [np.median(q[ps:pe + 1]) - np.median(q[as_:ae + 1])
                     for as_, ae, ps, pe in zip(ev.pre_start, ev.pre_end, ev.post_start, ev.post_end)]
    return ev


# --------------------------------------------------------------------------- classifier
class SignatureClassifier:
    """Nearest (ΔP, ΔQ) signature, with one- and two-appliance candidates."""

    def __init__(self, pair_penalty: float = 1.0, p_scale=(30.0, 0.05), q_scale=(10.0, 0.10),
                 use_q: bool = True):
        self.pair_penalty = pair_penalty
        self.use_q = use_q
        self.p_scale = p_scale
        self.q_scale = q_scale

    def fit(self, labelled: pd.DataFrame) -> "SignatureClassifier":
        single = labelled[labelled.number_of_events == 1]
        rows = []
        for lbl, dp, dq in zip(single.event_label, single.delta_P_W, single.delta_Q_VAR):
            app, state = split_label(lbl)
            sgn = 1 if state == "ON" else -1
            rows.append((app, sgn * dp, sgn * dq))       # magnitude as an ON step
        sig = pd.DataFrame(rows, columns=["appliance", "p", "q"]).groupby("appliance").mean()
        self.signatures = sig
        # candidate = tuple of (appliance, +1/-1); total step = sum of sign * signature
        units = [(a, s) for a in sig.index for s in (1, -1)]
        cands = [((u,), u[1] * sig.loc[u[0]].to_numpy()) for u in units]
        for u, v in combinations_with_replacement(units, 2):
            if u[0] == v[0]:
                continue                                  # same appliance twice in one step
            cands.append(((u, v), u[1] * sig.loc[u[0]].to_numpy() + v[1] * sig.loc[v[0]].to_numpy()))
        self.cand_sets = [c[0] for c in cands]
        self.cand_pq = np.array([c[1] for c in cands])
        self.cand_n = np.array([len(c[0]) for c in cands])
        return self

    def predict_one(self, dp: float, dq: float) -> tuple[list[str], float]:
        sp = max(self.p_scale[0], self.p_scale[1] * abs(dp))
        sq = max(self.q_scale[0], self.q_scale[1] * abs(dq))
        d = np.hypot((self.cand_pq[:, 0] - dp) / sp,
                     (self.cand_pq[:, 1] - dq) / sq * float(self.use_q))
        d = d + self.pair_penalty * (self.cand_n - 1)
        k = int(np.argmin(d))
        labels = [f"{a}_{'ON' if s > 0 else 'OFF'}" for a, s in self.cand_sets[k]]
        return sorted(labels), float(d[k])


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
