"""Event-based load disaggregation.

`disaggregate_events(input_csv)` reads a CSV of whole-house power events (time + power
change) and splits them into load channels. No appliance names are inferred: a load
channel is a group of ON/OFF steps of similar size that behave like one load.

Algorithm (one chronological pass, then labelling):

1. ON event (dP > 0): join the closest *switched-off* channel whose nominal power is within
   tolerance of dP, and switch it ON at level dP. If the only matching channel is still ON,
   its OFF was missed: end that ON period now and reuse the channel. If nothing matches,
   create a new channel.
2. OFF event (dP < 0): switch OFF the closest *switched-on* channel whose current level is
   within tolerance of |dP|. If none matches, the event is an "unmatched OFF".
3. Missed OFFs: a channel left ON longer than `max_on_s` (default 1 h) is switched off at
   that time.
4. Labelling: channels with at least `min_cycles` complete ON->OFF cycles are
   "Appliance k"; the rest are "Unidentified appliance k". Unmatched OFF events join the
   closest unidentified channel within tolerance, or start a new unidentified channel.
   They add no power to the trace (the matching ON was never seen) but are kept and listed.

Tolerance for "matches a channel of power P": |power - P| <= max(abs_tol, rel_tol * P).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["timestamp", "delta_power_w"]


@dataclass
class DisaggregationResult:
    traces: pd.DataFrame    # one row per change point; power of each channel (W) from that time on
    events: pd.DataFrame    # input events + assigned channel + action
    channels: pd.DataFrame  # one row per channel: label, type, nominal power, cycles, energy
    counts: dict            # appliance / unidentified channel and event counts


def _matches(power: float, nominal: float, rel_tol: float, abs_tol: float) -> bool:
    return abs(power - nominal) <= max(abs_tol, rel_tol * nominal)


def disaggregate_events(input_csv, rel_tol: float = 0.25, abs_tol: float = 30.0,
                        min_cycles: int = 3, max_on_s: int = 3600) -> DisaggregationResult:
    """Split whole-house power events into appliance and unidentified load channels.

    input_csv : path to a CSV (or a DataFrame) with at least the columns
                `timestamp` (unix seconds) and `delta_power_w` (W, + = ON, - = OFF).
    rel_tol, abs_tol : an event matches a channel of power P if |power - P| <= max(abs_tol, rel_tol*P).
    min_cycles : complete ON->OFF cycles a channel needs to count as an appliance channel.
    max_on_s : a channel still ON after this many seconds is switched off (missed OFF).
    """
    ev = input_csv.copy() if isinstance(input_csv, pd.DataFrame) else pd.read_csv(Path(input_csv))
    missing = [c for c in REQUIRED_COLUMNS if c not in ev.columns]
    if missing:
        raise ValueError(f"input is missing columns {missing}; found {list(ev.columns)}")
    ev = ev.sort_values("timestamp", kind="stable").reset_index(drop=True)

    # ---- 1-3: one chronological pass ------------------------------------------------
    channels = []                 # dicts: nominal, n_on, on_level, t_on, cycles
    intervals = []                # (channel index, t_on, t_off, level, closed_by)
    ev_channel = np.full(len(ev), -1)
    ev_action = np.empty(len(ev), dtype=object)

    def close(i, t_off, how):
        ch = channels[i]
        intervals.append((i, ch["t_on"], int(t_off), ch["on_level"], how))
        if how == "off":
            ch["cycles"] += 1
        ch["on_level"] = None

    for k, (t, dp) in enumerate(zip(ev["timestamp"].to_numpy(), ev["delta_power_w"].to_numpy(float))):
        for i, ch in enumerate(channels):          # 3. missed OFFs: time out long ON periods
            if ch["on_level"] is not None and t - ch["t_on"] > max_on_s:
                close(i, ch["t_on"] + max_on_s, "timeout")
        if dp > 0:
            match = [i for i, ch in enumerate(channels) if _matches(dp, ch["nominal"], rel_tol, abs_tol)]
            off_now = [i for i in match if channels[i]["on_level"] is None]
            # prefer a channel that is OFF; if the only match is still ON, its OFF was missed:
            # close it now and reuse the channel rather than creating a duplicate
            cands = off_now or match
            if cands:
                i = min(cands, key=lambda i: abs(dp - channels[i]["nominal"]) / channels[i]["nominal"])
                ch = channels[i]
                if ch["on_level"] is not None:
                    close(i, t, "missed_off")
                ch["nominal"] = (ch["nominal"] * ch["n_on"] + dp) / (ch["n_on"] + 1)  # running mean
                ch["n_on"] += 1
            else:
                i = len(channels)
                channels.append({"nominal": dp, "n_on": 1, "cycles": 0, "n_unmatched_off": 0,
                                 "on_level": None})
                ch = channels[i]
            ch["on_level"], ch["t_on"] = dp, t
            ev_channel[k], ev_action[k] = i, "on"
        else:
            mag = -dp
            cands = [i for i, ch in enumerate(channels)
                     if ch["on_level"] is not None and _matches(mag, ch["on_level"], rel_tol, abs_tol)]
            if cands:
                i = min(cands, key=lambda i: abs(mag - channels[i]["on_level"]))
                close(i, t, "off")
                ev_channel[k], ev_action[k] = i, "off"
            else:
                ev_action[k] = "unmatched_off"
    for i, ch in enumerate(channels):   # still ON after the last event: same rule as a missed OFF
        if ch["on_level"] is not None:
            close(i, ch["t_on"] + max_on_s, "end_of_data")

    # ---- 4: unmatched OFF events go to unidentified channels --------------------------
    for k in np.flatnonzero(ev_action == "unmatched_off"):
        mag = -float(ev.at[k, "delta_power_w"])
        cands = [i for i, ch in enumerate(channels)
                 if ch["cycles"] < min_cycles and _matches(mag, ch["nominal"], rel_tol, abs_tol)]
        if cands:
            i = min(cands, key=lambda i: abs(mag - channels[i]["nominal"]) / channels[i]["nominal"])
        else:
            i = len(channels)
            channels.append({"nominal": mag, "n_on": 0, "cycles": 0, "n_unmatched_off": 0,
                             "on_level": None})
        channels[i]["n_unmatched_off"] += 1
        ev_channel[k] = i

    # ---- labelling: appliance channels first, each group ordered by energy ---------------
    energy = np.zeros(len(channels))
    for i, t_on, t_off, lvl, _ in intervals:
        energy[i] += lvl * (t_off - t_on) / 3.6e6  # kWh
    is_app = np.array([ch["cycles"] >= min_cycles for ch in channels], dtype=bool)
    n_events = np.bincount(ev_channel[ev_channel >= 0], minlength=len(channels))
    order_app = sorted(np.flatnonzero(is_app), key=lambda i: (-energy[i], -n_events[i]))
    order_uid = sorted(np.flatnonzero(~is_app), key=lambda i: (-energy[i], -n_events[i]))
    label = {}
    for n, i in enumerate(order_app, 1):
        label[i] = f"Appliance {n}"
    for n, i in enumerate(order_uid, 1):
        label[i] = f"Unidentified appliance {n}"

    chan_df = pd.DataFrame([{
        "channel": label[i], "type": "appliance" if is_app[i] else "unidentified",
        "nominal_power_w": round(channels[i]["nominal"], 1), "on_events": channels[i]["n_on"],
        "complete_cycles": channels[i]["cycles"], "unmatched_off_events": channels[i]["n_unmatched_off"],
        "energy_kwh": round(energy[i], 3),
    } for i in order_app + order_uid])

    events_out = ev.copy()
    events_out["channel"] = [label[i] if i >= 0 else "" for i in ev_channel]
    events_out["action"] = ev_action
    events_out["unidentified"] = [i >= 0 and not is_app[i] for i in ev_channel]

    # ---- traces: piecewise-constant power per channel at every change point ---------------
    cols = list(chan_df["channel"])
    times = np.unique(np.r_[ev["timestamp"].to_numpy(),
                            [iv[1] for iv in intervals], [iv[2] for iv in intervals]]).astype(np.int64)
    delta = np.zeros((len(times), len(cols)))
    col_of = {i: cols.index(label[i]) for i in label}
    for i, t_on, t_off, lvl, _ in intervals:
        delta[np.searchsorted(times, t_on), col_of[i]] += lvl
        delta[np.searchsorted(times, t_off), col_of[i]] -= lvl
    power = np.clip(np.cumsum(delta, axis=0), 0, None)
    power[np.abs(power) < 1e-6] = 0.0
    traces = pd.DataFrame(power, columns=cols)
    traces.insert(0, "timestamp", times)
    traces["total_estimated_w"] = power.sum(axis=1)

    counts = {
        "input_events": int(len(ev)),
        "detected_load_channels": int(len(channels)),
        "appliance_channels": int(is_app.sum()),
        "unidentified_channels": int((~is_app).sum()),
        "events_assigned_to_appliance_channels": int(sum(1 for i in ev_channel if i >= 0 and is_app[i])),
        "events_assigned_to_unidentified_channels": int(events_out["unidentified"].sum()),
        "unmatched_off_events": int((ev_action == "unmatched_off").sum()),
        "on_periods_closed_by_off_event": int(sum(1 for iv in intervals if iv[4] == "off")),
        "on_periods_closed_by_timeout": int(sum(1 for iv in intervals if iv[4] == "timeout")),
        "on_periods_closed_by_repeat_on": int(sum(1 for iv in intervals if iv[4] == "missed_off")),
    }
    return DisaggregationResult(traces=traces, events=events_out, channels=chan_df, counts=counts)
