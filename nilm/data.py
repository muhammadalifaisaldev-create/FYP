"""REDD low_freq house data: download and whole-house (mains) loading.

The official REDD server is often unreachable, so files come from a public GitHub
mirror of the unmodified `low_freq` folder. Each channel file has lines "<unix_ts> <watts>";
mains are sampled about once per second.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

MIRROR = "https://raw.githubusercontent.com/wuhanstudio/redd-lowfreq/master"
DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "redd"


def mains_channels(house_dir: Path) -> list[int]:
    lines = (Path(house_dir) / "labels.dat").read_text().split("\n")
    return [int(l.split()[0]) for l in lines if l.strip() and l.split()[1] == "mains"]


def download_mains(house: int = 1, dest: Path = DATA_DIR, mirror: str = MIRROR) -> Path:
    """Download labels.dat and the mains channels of one house (skips files already present)."""
    hd = Path(dest) / f"house_{house}"
    hd.mkdir(parents=True, exist_ok=True)
    if not (hd / "labels.dat").exists():
        urllib.request.urlretrieve(f"{mirror}/house_{house}/labels.dat", hd / "labels.dat")
    for ch in mains_channels(hd):
        f = hd / f"channel_{ch}.dat"
        if not f.exists() or f.stat().st_size == 0:
            print("downloading", f)
            urllib.request.urlretrieve(f"{mirror}/house_{house}/channel_{ch}.dat", f)
    return hd


def load_mains(house: int = 1, dest: Path = DATA_DIR) -> pd.Series:
    """Whole-house power (W) on a 1-second grid = sum of the two mains legs.

    Index = unix seconds. Gaps of <= 2 s are forward-filled; longer gaps stay NaN.
    """
    hd = Path(dest) / f"house_{house}"
    legs = [pd.read_csv(hd / f"channel_{ch}.dat", sep=" ", header=None, names=["ts", "p"],
                        dtype={"ts": np.int64, "p": np.float64}) for ch in mains_channels(hd)]
    t0, t1 = int(legs[0]["ts"].iloc[0]), int(legs[0]["ts"].iloc[-1])
    idx = pd.RangeIndex(t0, t1 + 1, name="timestamp")
    total = None
    for leg in legs:
        s = leg.drop_duplicates("ts").set_index("ts")["p"].reindex(idx).ffill(limit=2)
        total = s if total is None else total + s  # NaN where either leg is missing
    return total.rename("mains_w")
