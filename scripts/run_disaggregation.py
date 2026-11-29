"""Run event-based disaggregation on an event CSV, print the load counts, save CSVs + figures.

    python scripts/run_disaggregation.py
    python scripts/run_disaggregation.py --input data/redd_house1_events.csv --plot-start "2011-05-03 08:00" --plot-hours 6

The measured whole-house power for figure A is read from the REDD mains files in data/redd/
when they exist; otherwise the aggregate steady levels in the event CSV are drawn instead.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nilm.data import DATA_DIR, load_mains  # noqa: E402
from nilm.disaggregate import disaggregate_events  # noqa: E402
from nilm.plots import plot_channels, plot_unidentified_events, plot_window  # noqa: E402


def show(p: Path) -> str:
    """Path relative to the project root when inside it, otherwise absolute."""
    try:
        return str(p.resolve().relative_to(ROOT))
    except ValueError:
        return str(p.resolve())


def aggregate_for_plot(events: pd.DataFrame) -> tuple[pd.Series, str]:
    if (DATA_DIR / "house_1" / "channel_1.dat").exists():
        return load_mains(1), "REDD house 1 mains (data/redd/house_1)"
    # fallback: steady aggregate levels from the event CSV, held between events
    s = pd.Series(events["power_after_w"].to_numpy(), index=events["timestamp"].to_numpy())
    grid = np.arange(int(s.index.min()), int(s.index.max()) + 1)
    return s[~s.index.duplicated()].reindex(grid).ffill(), "power_after_w column of the event CSV"


def busiest_window(events: pd.DataFrame, mains: pd.Series, hours: int) -> int:
    """Start of the window with the most events among windows with complete mains data."""
    t = events["timestamp"].to_numpy()
    w = hours * 3600
    best, best_n = int(t[0]), -1
    for start in range(int(t[0]) // 3600 * 3600, int(t[-1]) - w, 1800):
        n = int(np.searchsorted(t, start + w) - np.searchsorted(t, start))
        if n > best_n and mains.reindex(np.arange(start, start + w)).notna().all():
            best, best_n = start, n
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/redd_house1_events.csv", help="event CSV (relative to project root)")
    ap.add_argument("--output-dir", default="results/disaggregation")
    ap.add_argument("--plot-start", default=None, help='UTC start of figure A, e.g. "2011-05-03 08:00" (default: busiest window)')
    ap.add_argument("--plot-hours", type=int, default=6)
    args = ap.parse_args()

    inp, out = ROOT / args.input, ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if not inp.exists():
        sys.exit(f"input not found: {inp}\nbuild it with: python scripts/make_event_csv.py")

    res = disaggregate_events(inp)
    n_rows = len(pd.read_csv(inp))
    print(f"Input: {show(inp)}  ({n_rows} events read)\n")

    c = res.counts
    print("LOAD CHANNEL COUNT")
    print(f"  detected load channels            : {c['detected_load_channels']}")
    print(f"    appliance channels              : {c['appliance_channels']}")
    print(f"    unidentified channels           : {c['unidentified_channels']}")
    print(f"  events assigned to appliance ch.  : {c['events_assigned_to_appliance_channels']}")
    print(f"  events assigned to unidentified   : {c['events_assigned_to_unidentified_channels']}"
          f"  (of which unmatched OFF: {c['unmatched_off_events']})")
    print(f"  ON periods ended by OFF / timeout / repeat ON: {c['on_periods_closed_by_off_event']} / "
          f"{c['on_periods_closed_by_timeout']} / {c['on_periods_closed_by_repeat_on']}\n")
    print(res.channels.to_string(index=False), "\n")

    mains, mains_src = aggregate_for_plot(res.events)
    est_kwh, mains_kwh = res.channels["energy_kwh"].sum(), mains.sum() / 3.6e6
    traces = res.traces.copy()
    traces.insert(1, "datetime_utc", pd.to_datetime(traces["timestamp"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S"))
    traces.round(1).to_csv(out / "disaggregated_power.csv", index=False)
    res.events.to_csv(out / "events_assigned.csv", index=False)
    res.channels.to_csv(out / "load_channels.csv", index=False)

    t0 = (int(pd.Timestamp(args.plot_start).timestamp()) if args.plot_start
          else busiest_window(res.events, mains, args.plot_hours))
    t1 = t0 + args.plot_hours * 3600
    plot_window(res.traces, res.events, res.channels, mains, t0, t1, out / "disaggregation_window.png")
    plot_unidentified_events(res.events, c, out / "unidentified_events.png")
    plot_channels(res.channels, c, out / "load_channels.png")

    summary = {"input": args.input, "input_events_read": n_rows, "counts": c,
               "estimated_energy_kwh": round(float(est_kwh), 1), "measured_mains_energy_kwh": round(float(mains_kwh), 1),
               "aggregate_source_for_plot": mains_src,
               "plot_window_utc": [str(pd.to_datetime(t0, unit="s")), str(pd.to_datetime(t1, unit="s"))]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Estimated channel energy {est_kwh:.1f} kWh vs measured whole-house energy {mains_kwh:.1f} kWh "
          f"({100 * est_kwh / mains_kwh:.0f} %; the rest is always-on base load and loads without clear steps)")
    print(f"Figure A window: {summary['plot_window_utc'][0]} to {summary['plot_window_utc'][1]} UTC")
    print(f"\nSaved to {show(out)}:")
    for f in sorted(out.iterdir()):
        print("  ", f.name)


if __name__ == "__main__":
    main()
