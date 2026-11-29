"""Build the input event CSV from REDD house 1 whole-house (mains) power.

    python scripts/make_event_csv.py            # writes data/redd_house1_events.csv

Downloads the two mains channels (~55 MB) on first run, detects ON/OFF power steps with
nilm/events.py and writes one row per event.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from nilm.data import download_mains, load_mains  # noqa: E402
from nilm.events import detect_events  # noqa: E402

OUT = ROOT / "data" / "redd_house1_events.csv"


def main():
    download_mains(1)
    mains = load_mains(1)
    ev = detect_events(mains.to_numpy())
    ts = mains.index.to_numpy()[ev["start"].to_numpy()]
    out = pd.DataFrame({
        "timestamp": ts,
        "datetime_utc": pd.to_datetime(ts, unit="s").strftime("%Y-%m-%d %H:%M:%S"),
        "delta_power_w": ev["dP"].round(1),
        "power_before_w": ev["p_before"].round(1),
        "power_after_w": ev["p_after"].round(1),
    })
    out.to_csv(OUT, index=False)
    print(f"wrote {len(out)} events to {OUT.relative_to(ROOT)} "
          f"({out['datetime_utc'].iloc[0]} to {out['datetime_utc'].iloc[-1]} UTC)")


if __name__ == "__main__":
    main()
