import numpy as np
import pandas as pd

from nilm.classifier import (MAIN_MODEL, UNKNOWN, candidate_models, make_rf, predict_with_confidence,
                             split_label)
from nilm.features import ALL_FEATURES


def _toy():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(60, len(ALL_FEATURES))), columns=ALL_FEATURES)
    X["delta_p"] = np.r_[np.full(30, 150.0), np.full(30, 1500.0)] + rng.normal(0, 5, 60)
    y = np.r_[["fridge"] * 30, ["kettle"] * 30]
    return X, y


def test_predict_with_confidence_labels_and_unknown():
    X, y = _toy()
    rf = make_rf(n_estimators=20).fit(X, y)
    lab, conf = predict_with_confidence(rf, X)
    assert (lab == y).mean() > 0.95
    assert ((conf >= 0) & (conf <= 1)).all()
    lab2, _ = predict_with_confidence(rf, X, min_confidence=1.01)
    assert (lab2 == UNKNOWN).all()


def test_candidate_models_fit():
    X, y = _toy()
    models = candidate_models()
    assert MAIN_MODEL in models
    for m, cols in models.values():
        m.fit(X[cols], y)
        assert len(m.predict(X[cols])) == len(X)


def test_split_label():
    assert split_label("Bathroom_GFI_on") == ("Bathroom_GFI", "ON")


def test_old_import_paths_still_work():
    from nilm import detector, events, labelled_events, classifier
    assert events.detect_events is detector.detect_events
    assert labelled_events.detect_pq is detector.detect_pq
    assert labelled_events.SignatureClassifier is classifier.SignatureClassifier
