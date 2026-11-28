"""Plot the rebuilt P/Q series with labelled and detected events (after eval_labelled_events.py)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

d = Path(sys.argv[1] if len(sys.argv) > 1 else "results/synthetic_labelled")
s = pd.read_csv(d / "series_noisy.csv")
e = pd.read_csv(d / "events.csv")
e = e[e.run == "end_to_end_noisy"]
fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
a1.plot(s.t, s.total_P_W, lw=0.8, color="#2b6cb0")
a2.plot(s.t, s.total_Q_VAR, lw=0.8, color="#c05621")
for _, r in e.iterrows():
    c = "#2f855a" if r.correct else "#c53030"
    for ax in (a1, a2):
        ax.axvline(r.t, color=c, lw=0.6, alpha=0.6)
    if ";" in str(r.true):
        a1.annotate(r.predicted.replace(";", "\n"), (r.t, s.total_P_W.max()), fontsize=7,
                    va="top", ha="left", color=c)
a1.set_ylabel("total P (W)")
a2.set_ylabel("total Q (VAR)")
a2.set_xlabel("time (s)")
a1.set_title("Rebuilt aggregate (noisy run); lines = detected steps, green = appliance(s) correct; "
             "merged steps annotated")
fig.tight_layout()
fig.savefig(d / "series_events.png", dpi=120)
print("wrote", d / "series_events.png")
