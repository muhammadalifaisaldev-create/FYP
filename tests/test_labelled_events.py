import pandas as pd

from nilm.events import DetectorParams
from nilm.labelled_events import (SignatureClassifier, detect_pq, match_events,
                                  rebuild_series, score)


def _events():
    return pd.DataFrame({
        "time_seconds": [100, 200, 300, 400, 500, 600, 700, 701],
        "delta_P_W": [650, 150, -650, -150, 300, -300, 500, -800],
        "delta_Q_VAR": [180, 90, -180, -90, 30, -30, 120, -210],
        "event_label": ["Washer_ON", "Fridge_ON", "Washer_OFF", "Fridge_OFF",
                        "Lamp_ON", "Lamp_OFF", "Washer_ON;Fridge_ON", "Washer_OFF;Fridge_OFF;Lamp_OFF"],
        "number_of_events": [1, 1, 1, 1, 1, 1, 2, 3],
    }).assign(labels=lambda d: d.event_label.str.split(";"))


def test_rebuild_series_cumsum():
    s = rebuild_series(_events().iloc[:4], base_p=100, base_q=20)
    assert s.total_P_W[s.t == 150].item() == 750
    assert s.total_Q_VAR[s.t == 250].item() == 20 + 180 + 90
    assert s.total_P_W.iloc[-1] == 100


def test_detect_and_classify_with_q_and_merged_step():
    ev = _events().iloc[:7]
    s = rebuild_series(ev)
    det = detect_pq(s, DetectorParams(window=5, tol_rel=0.01))
    assert len(det) == 7
    clf = SignatureClassifier().fit(ev)
    assert clf.predict_one(150, 90)[0] == ["Fridge_ON"]
    assert clf.predict_one(-300, -30)[0] == ["Lamp_OFF"]
    assert clf.predict_one(800, 270)[0] == ["Fridge_ON", "Washer_ON"]   # merged step
    cover = match_events(det, ev)
    assert [len(c) for c in cover] == [1] * 7


def test_score_counts_each_label():
    df = score([["A_ON", "B_ON"], ["A_OFF"]], [["A_ON"], ["B_OFF"]]).set_index("appliance")
    assert df.loc["A"].tolist()[:3] == [1, 0, 1]
    assert df.loc["B"].tolist()[:3] == [0, 1, 1]
