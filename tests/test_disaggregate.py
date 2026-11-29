import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nilm.disaggregate import disaggregate_events  # noqa: E402
from nilm.events import detect_events  # noqa: E402


def events(rows):
    return pd.DataFrame(rows, columns=["timestamp", "delta_power_w"])


def cycles(start, level, n, on_s=100, gap_s=300):
    """n ON/OFF cycles of one load."""
    out = []
    for k in range(n):
        t = start + k * (on_s + gap_s)
        out += [(t, level), (t + on_s, -level)]
    return out


def power_at(res, channel, t):
    tr = res.traces
    return float(tr.loc[tr["timestamp"] <= t, channel].iloc[-1])


def test_two_loads_become_two_appliance_channels():
    ev = events(cycles(0, 200.0, 4) + cycles(50, 1500.0, 3, on_s=30))
    res = disaggregate_events(ev)
    assert res.counts["appliance_channels"] == 2
    assert res.counts["unidentified_channels"] == 0
    ch = res.channels.set_index("nominal_power_w")
    assert ch.loc[1500.0, "channel"] == "Appliance 1"  # ordered by energy: 1500 W x 90 s > 200 W x 400 s
    big, small = ch.loc[1500.0, "channel"], ch.loc[200.0, "channel"]
    assert power_at(res, small, 10) == 200 and power_at(res, small, 150) == 0
    assert power_at(res, big, 60) == 1500 and power_at(res, big, 100) == 0
    assert ch.loc[200.0, "energy_kwh"] == pytest.approx(200 * 400 / 3.6e6, abs=1e-3)


def test_unmatched_off_is_kept_as_unidentified_load():
    """An OFF step with no matching ON must not disappear: it gets an unidentified channel."""
    ev = events(cycles(0, 200.0, 4) + [(5000, -900.0)])
    res = disaggregate_events(ev)
    row = res.events[res.events["timestamp"] == 5000].iloc[0]
    assert row["action"] == "unmatched_off"
    assert row["unidentified"]
    assert row["channel"] == "Unidentified appliance 1"
    assert res.counts["unidentified_channels"] == 1
    assert res.counts["events_assigned_to_unidentified_channels"] == 1
    assert "Unidentified appliance 1" in res.traces.columns      # column present in the output CSV
    assert len(res.events) == len(ev)                            # no event dropped


def test_rare_load_is_unidentified_but_keeps_its_power():
    """A load seen fewer than min_cycles times is unidentified, but its power trace is kept."""
    ev = events(cycles(0, 200.0, 4) + [(2000, 700.0), (2060, -700.0)])
    res = disaggregate_events(ev, min_cycles=3)
    uid = res.channels[res.channels["type"] == "unidentified"]
    assert list(uid["nominal_power_w"]) == [700.0]
    assert power_at(res, "Unidentified appliance 1", 2030) == 700


def test_unidentified_events_join_or_create_channels_by_size():
    ev = events(cycles(0, 200.0, 4) + [(5000, -900.0), (6000, -950.0), (7000, -3000.0)])
    res = disaggregate_events(ev)
    u = res.events[res.events["unidentified"]].set_index("timestamp")["channel"]
    assert u[5000] == u[6000]          # 900 W and 950 W: within tolerance -> same channel
    assert u[7000] != u[5000]          # 3000 W: new channel
    assert res.counts["unidentified_channels"] == 2


@pytest.mark.parametrize("later_events", [True, False])
def test_missed_off_times_out(later_events):
    """An ON that never switches OFF lasts max_on_s, also when it is the last event in the file."""
    ev = cycles(0, 200.0, 4) + [(10_000, 2000.0)]           # ON that never switches OFF
    if later_events:
        ev += cycles(12_000, 200.0, 1)
    res = disaggregate_events(events(ev), max_on_s=600)
    ch = res.channels.set_index("nominal_power_w").loc[2000.0, "channel"]
    assert power_at(res, ch, 10_500) == 2000
    assert power_at(res, ch, 10_700) == 0
    assert res.counts["on_periods_closed_by_timeout"] == (1 if later_events else 0)


def test_repeat_on_reuses_channel_instead_of_duplicating():
    ev = events([(0, 200.0), (500, 205.0), (600, -200.0)] + cycles(1000, 200.0, 3))
    res = disaggregate_events(ev)
    assert res.counts["detected_load_channels"] == 1
    assert res.counts["on_periods_closed_by_repeat_on"] == 1


def test_reads_csv_and_rejects_bad_columns(tmp_path):
    p = tmp_path / "ev.csv"
    events(cycles(0, 300.0, 3)).to_csv(p, index=False)
    res = disaggregate_events(p)
    assert res.counts["input_events"] == 6
    assert list(res.traces.columns) == ["timestamp", "Appliance 1", "total_estimated_w"]
    pd.DataFrame({"time": [0], "dP": [1.0]}).to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError, match="missing columns"):
        disaggregate_events(tmp_path / "bad.csv")


@pytest.mark.parametrize("seed", [0, 1])
def test_detector_finds_steps_and_ignores_inrush_spike(seed):
    rng = np.random.default_rng(seed)
    p = np.full(3000, 100.0)
    p[500:1500] += 200
    p[1000:2000] += 2000
    p[1000:1003] += 1500          # 3-sample inrush peak must not become its own level
    p += rng.normal(0, 2, len(p))
    ev = detect_events(p)
    assert list(ev["start"]) == [499, 999, 1499, 1999]
    assert np.allclose(ev["dP"], [200, 2000, -200, -2000], atol=10)
