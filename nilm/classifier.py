"""Appliance classifiers: map a detected event to the appliance that caused it.

The detector (``nilm.detector``) finds step events and ``nilm.features`` turns
each one into a feature row; everything that *labels* an event lives here:

* ``make_rf`` / ``candidate_models``: the Random Forest used by the pipeline
  and saved in the model bundle, plus the comparison models (RF on
  steady-state features only, kNN, majority baseline).
* ``predict_with_confidence``: apply a fitted model to a feature table and
  return labels and class probabilities, with low-confidence events set to
  ``unknown``.
* ``SignatureClassifier``: nearest (ΔP, ΔQ) signature, with one- and
  two-appliance candidates, for labelled event lists.
"""
from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import ALL_FEATURES, STEADY_FEATURES

UNKNOWN = "unknown"
MAIN_MODEL = "RF steady+transient"


# --------------------------------------------------------------------------- random forest
def make_rf(seed: int = 0, n_estimators: int = 300) -> RandomForestClassifier:
    """The main event classifier: RF with balanced class weights."""
    return RandomForestClassifier(n_estimators=n_estimators, class_weight="balanced",
                                  random_state=seed, n_jobs=-1)


def candidate_models(seed: int = 0) -> dict:
    """Models compared in the per-house experiment: name -> (estimator, feature columns).
    ``MAIN_MODEL`` is the one reported and saved."""
    return {
        MAIN_MODEL: (make_rf(seed), ALL_FEATURES),
        "RF steady-state only": (make_rf(seed), STEADY_FEATURES),
        "kNN (k=5) steady-state": (make_pipeline(StandardScaler(), KNeighborsClassifier(5)), STEADY_FEATURES),
        "Majority class": (DummyClassifier(strategy="most_frequent"), STEADY_FEATURES),
    }


def predict_with_confidence(model, X: pd.DataFrame, min_confidence: float = 0.0):
    """Return (labels, confidence) for every row of ``X``.

    ``confidence`` is the probability of the chosen class; rows below
    ``min_confidence`` are labelled ``UNKNOWN``."""
    proba = model.predict_proba(X)
    best = proba.argmax(axis=1)
    conf = proba[np.arange(len(best)), best]
    labels = np.asarray(model.classes_, dtype=object)[best]
    labels[conf < min_confidence] = UNKNOWN
    return labels, conf


# --------------------------------------------------------------------------- ΔP/ΔQ signatures
def split_label(lbl: str) -> tuple[str, str]:
    """``"Dishwasher_OFF"`` -> ``("Dishwasher", "OFF")``."""
    app, state = lbl.rsplit("_", 1)
    return app, state.upper()


class SignatureClassifier:
    """Nearest (ΔP, ΔQ) signature, with one- and two-appliance candidates.

    Candidates are one appliance switching ON or OFF, or two appliances
    switching in the same detected step (both ON, both OFF, or one of each),
    so merged events can be explained. Signatures are learned from the
    labelled single-appliance rows of a labelled event list
    (see ``nilm.labelled_events.load_labelled_events``).
    """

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
