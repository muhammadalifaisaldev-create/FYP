"""Figures for the disaggregation result (matplotlib, light theme, reference categorical palette)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]  # appliance slots 1-6
OTHER, UNIDENT, MAINS = "#bdbdbd", "#6a4ce2", "#191919"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
N_NAMED = len(SERIES)


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _at(traces: pd.DataFrame, cols, grid: np.ndarray) -> np.ndarray:
    """Value of piecewise-constant traces (rows = change points) at each time in `grid`."""
    if not len(cols):
        return np.zeros(len(grid))
    pos = np.searchsorted(traces["timestamp"].to_numpy(), grid, side="right") - 1
    vals = traces[list(cols)].sum(axis=1).to_numpy()
    return np.where(pos >= 0, vals[np.clip(pos, 0, None)], 0.0)


def plot_window(traces, events, channels, mains: pd.Series, t0: int, t1: int, path: Path):
    """A: measured aggregate with the estimated channels stacked beneath it.
    B: unidentified channels' power and their events in the same window."""
    grid = np.arange(t0, t1 + 1)
    x = pd.to_datetime(grid, unit="s")
    app = list(channels.loc[channels["type"] == "appliance", "channel"])
    uid = list(channels.loc[channels["type"] == "unidentified", "channel"])
    layers = [(c, [c], SERIES[n], None) for n, c in enumerate(app[:N_NAMED])]
    if len(app) > N_NAMED:
        layers.append((f"Other appliance channels ({len(app) - N_NAMED})", app[N_NAMED:], OTHER, None))
    layers.append((f"Unidentified channels ({len(uid)})", uid, UNIDENT, "////"))

    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 7.2), dpi=150, sharex=True,
                               gridspec_kw={"height_ratios": [2.2, 1]})
    _style(a)
    base = np.zeros(len(grid))
    for name, cols, color, hatch in layers:
        top = base + _at(traces, cols, grid)
        a.fill_between(x, base, top, step="post", color=color, alpha=0.9 if hatch is None else 0.35,
                       hatch=hatch, edgecolor=color if hatch else "white", linewidth=0.3, label=name)
        base = top
    a.plot(x, mains.reindex(grid).to_numpy(), color=MAINS, lw=0.8, label="Whole-house power (measured)")
    a.set_ylabel("Power (W)", color=INK2)
    a.set_title("A. Whole-house power and estimated load channels (stacked)", loc="left", color=INK, fontsize=10)
    a.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left", ncol=3)
    a.set_ylim(0, max(np.nanmax(mains.reindex(grid).to_numpy()), base.max()) * 1.35)

    _style(b)
    b.fill_between(x, 0, _at(traces, uid, grid), step="post", color=UNIDENT, alpha=0.35, hatch="////",
                   edgecolor=UNIDENT, linewidth=0.3, label="Unidentified channels: estimated power")
    w = events[(events["timestamp"] >= t0) & (events["timestamp"] <= t1) & events["unidentified"]]
    for kind, marker, lab in [("on", "^", "Unidentified ON event"), ("unmatched_off", "v", "Unmatched OFF event")]:
        e = w[w["action"] == kind]
        b.scatter(pd.to_datetime(e["timestamp"], unit="s"), e["delta_power_w"].abs(), marker=marker, s=40,
                  color=UNIDENT, edgecolor="white", linewidth=0.8, zorder=3, label=f"{lab} (|dP|)")
        last = {}  # label each channel at most once per 15 minutes to avoid overlapping text
        for _, r in e.iterrows():
            if r["timestamp"] - last.get(r["channel"], -10**12) < 900:
                continue
            last[r["channel"]] = r["timestamp"]
            b.annotate(r["channel"].replace("Unidentified appliance ", "U"),
                       (pd.to_datetime(r["timestamp"], unit="s"), abs(r["delta_power_w"])),
                       xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK2)
    b.set_ylabel("Power (W)", color=INK2)
    b.set_title(f"B. Unidentified loads in this window ({len(w)} events; label U<k> = Unidentified appliance k)",
                loc="left", color=INK, fontsize=10)
    b.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper left", ncol=3)
    b.set_ylim(0, max(100, w["delta_power_w"].abs().max() if len(w) else 0) * 1.4)
    b.set_xlabel(f"Time (UTC), {x[0]:%Y-%m-%d %H:%M} to {x[-1]:%Y-%m-%d %H:%M}", color=INK2)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_unidentified_events(events, counts, path: Path):
    """Every event assigned to an unidentified channel over the whole recording."""
    u = events[events["unidentified"]]
    fig, ax = plt.subplots(figsize=(11, 3.8), dpi=150)
    _style(ax)
    for kind, marker, lab in [("on", "^", "Unidentified ON event"), ("unmatched_off", "v", "Unmatched OFF event")]:
        e = u[u["action"] == kind]
        ax.scatter(pd.to_datetime(e["timestamp"], unit="s"), e["delta_power_w"].abs(), marker=marker, s=14,
                   color=UNIDENT, alpha=0.7, linewidth=0, label=f"{lab} ({len(e)})")
    ax.set_yscale("log")
    ax.set_ylabel("|power change| (W, log)", color=INK2)
    ax.set_title(f"Events assigned to unidentified loads: {counts['events_assigned_to_unidentified_channels']} "
                 f"events in {counts['unidentified_channels']} unidentified channels", loc="left", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="upper right")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def plot_channels(channels, counts, path: Path):
    """One bar per detected load channel: events assigned to it, labelled with its nominal power."""
    c = channels.iloc[::-1]
    n_ev = c["on_events"] + c["complete_cycles"] + c["unmatched_off_events"]
    is_app = (c["type"] == "appliance").to_numpy()
    fig, ax = plt.subplots(figsize=(9, 0.28 * len(c) + 1.6), dpi=150)
    _style(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(c))
    ax.barh(y[is_app], n_ev[is_app], 0.7, color=SERIES[0], label="Appliance channel (>= min complete cycles)")
    ax.barh(y[~is_app], n_ev[~is_app], 0.7, color=UNIDENT, alpha=0.35, hatch="////", edgecolor=UNIDENT,
            linewidth=0.3, label="Unidentified channel")
    ax.set_yticks(y, [f"{ch}  (~{p:,.0f} W)" for ch, p in zip(c["channel"], c["nominal_power_w"])],
                  fontsize=8, color=INK)
    ax.set_xlabel("Events assigned to the channel", color=INK2)
    ax.set_title(f"{counts['detected_load_channels']} load channels detected: {counts['appliance_channels']} "
                 f"appliance, {counts['unidentified_channels']} unidentified", loc="left", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, facecolor="white")
    plt.close(fig)
