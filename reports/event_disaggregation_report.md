# Event-based load disaggregation – final implementation

*2026-11-29 · branch `NILM-sr` · REDD house 1*

## 1. Project overview

The function `disaggregate_events` takes a CSV of whole-house power **events**, meaning moments when the total power steps up or down. It splits those events into separate **load channels** and returns an estimated power trace for each one over time.

The function does **not** identify appliance names. A load channel is simply a group of ON/OFF steps of similar size that behave like one load, labelled `Appliance 1`, `Appliance 2`, … Events that cannot be confidently attributed to a regular load go to `Unidentified appliance 1`, `Unidentified appliance 2`, … These channels are estimates based on electrical steps only. Nothing has checked that any of them corresponds to one physical appliance.

## 2. Input data

| | |
|---|---|
| File name | `redd_house1_events.csv` |
| Path (from project root) | `data/redd_house1_events.csv` |
| Dataset | REDD (low_freq), house 1, whole-house mains = sum of both mains legs (channels 1 and 2) |
| Rows | 3 221 events, 2011-04-18 13:39:40 to 2011-05-24 18:26:37 UTC (1 573 ON, 1 648 OFF) |
| Time resolution | Events sit on the 1-second grid of the mains data. They are irregularly spaced: 5 s minimum gap, 82 s median. |

| Column | Type | Meaning | Used by the function? |
|---|---|---|---|
| `timestamp` | int | Unix time (s, UTC) of the first sample of the power change | **yes (required)** |
| `datetime_utc` | text | Same instant, human-readable | no |
| `delta_power_w` | float | Power change in W: positive = something switched ON, negative = OFF | **yes (required)** |
| `power_before_w` | float | Steady whole-house power just before the event (W) | no (plot fallback only) |
| `power_after_w` | float | Steady whole-house power just after the event (W) | no (plot fallback only) |

**Why this file and not an older one.** The earlier event files (`results/01_event_disaggregation/events_train.csv` and `events_test.csv`) had the columns `t, dP, appliance, action, ts`. They were unsuitable for three reasons:
* `appliance` and `action` were outputs of the earlier name-identification method, so using them as input would be circular.
* The data was split across two files with a 10-minute hole between them.
* `t` was a row index within each split.

The minimum change was to write one file for the whole recording using the **same step detector**. Its `timestamp` and `delta_power_w` hold exactly what `ts` and `dP` held. The steady power before and after each event was added, and the old label columns were dropped.

**How the file is made** (`scripts/make_event_csv.py`, detector in `nilm/events.py`). The whole-house power is placed on a 1-second grid; gaps of 2 s or less are filled, and longer gaps are left empty.
1. A sample is *steady* when the 3 samples around it stay within max(10 W, 1.5 % of the power).
2. Steady runs shorter than 3 samples, such as inrush peaks, count as part of the transition.
3. Two neighbouring steady runs whose levels differ by at least 30 W give an event. Each level is the mean of the 5 steady samples next to the transition.
4. No event is reported across missing data or across a transition longer than 30 s.

## 3. Disaggregation algorithm

```python
from nilm.disaggregate import disaggregate_events
result = disaggregate_events(input_csv, rel_tol=0.25, abs_tol=30.0, min_cycles=3, max_on_s=3600)
```

| Parameter | Default | Meaning |
|---|---|---|
| `input_csv` | – | Path to the event CSV (a pandas DataFrame with the same columns also works) |
| `rel_tol`, `abs_tol` | 0.25, 30 W | A power `x` *matches* a channel of power `P` when \|x − P\| ≤ max(`abs_tol`, `rel_tol`·P) |
| `min_cycles` | 3 | Complete ON→OFF cycles a channel needs to count as an `Appliance` channel |
| `max_on_s` | 3600 s | A channel still ON after this long is switched off (its OFF event was missed) |

It returns a `DisaggregationResult` with four parts: `traces`, `events`, `channels` and `counts` (see section 4).

**Step by step.** Events are processed one at a time in time order. Each channel remembers its *nominal power* (the running mean of its ON steps) and whether it is currently ON, and if so, at what level.

1. **ON event (dP > 0).**
   * Find the channels whose nominal power matches dP. Among those that are currently OFF, take the closest and switch it ON at level dP.
   * If the only matching channel is already ON, assume its OFF event was missed. End that ON period at this moment and reuse the channel (counted as *repeat ON*). This prevents one load such as the fridge being split into several duplicate channels.
   * If no channel matches, create a new channel with nominal power dP.
2. **OFF event (dP < 0).** Among channels that are currently ON, take the one whose ON level is closest to |dP| within tolerance, and switch it OFF. That completes one ON→OFF cycle. If none matches, the event is an **unmatched OFF**.
3. **Missed OFF.** Before each event, any channel that has been ON for more than `max_on_s` is switched off at t_on + `max_on_s` (counted as *timeout*). A channel still ON after the last event gets the same treatment.
4. **Appliance vs unidentified.** After the pass:
   * A channel with at least `min_cycles` complete cycles is an **appliance channel**.
   * Any other channel is an **unidentified channel**: it was seen too rarely to trust.
5. **Unidentified events are never dropped.** Each unmatched OFF event joins the unidentified channel whose nominal power matches its |dP| most closely. If none matches, it **starts a new unidentified channel** with nominal power |dP|. This is how the algorithm decides between an existing unidentified channel and a new one. An unmatched OFF adds no power to any trace, because its ON was never seen, but it is listed with its channel in `events_assigned.csv` and in the figures.
6. **Naming.** Appliance channels are numbered by estimated energy, largest first (`Appliance 1`, `Appliance 2`, …). Unidentified channels are numbered the same way, with ties broken by number of events.

**What the counts mean.**
* *Detected load channels* = appliance channels + unidentified channels. This counts **channels**, i.e. distinct step sizes behaving as one load. It is **not** a count of physical appliances:
  * One multi-stage appliance (e.g. a dryer's heater and motor) can produce several channels.
  * Two identical appliances that never run at the same time share one channel.
* *Unidentified channels* = channels with fewer than `min_cycles` complete cycles, including those created only from unmatched OFF events.
* *Events assigned to unidentified loads* = ON events in unidentified channels + unmatched OFF events.

**Assumptions and limitations**
* Loads are assumed to switch ON and OFF in single steps of roughly constant size. Loads with continuously varying power, or with many small steps, are poorly represented.
* Steps are matched on size only. Different loads of similar size (for example two ~1.5 kW loads) share a channel.
* The 25 % tolerance was chosen because the most frequent ~215 W load switches ON at about 216 W but OFF at about 176 W: its power decays while it runs. With 15 %, most of its OFFs went unmatched.
* `max_on_s` = 1 h is an assumption. With 4 h, estimated channel energy (236 kWh) exceeded the measured whole-house energy (168 kWh), which is impossible. With 2 h it equalled it (169 kWh), which also cannot be right because the house has a constant base load. 1 h gives 129 kWh. Loads that genuinely stay on longer than 1 h are cut short.
* Always-on base load produces no events, so it is not in any channel. The estimates cover 77 % of the measured energy.
* There is no ground-truth evaluation in this version: the function is unsupervised and does not use the sub-meters.

## 4. Output

Running the script prints to the **terminal** the number of events read, the load channel counts, the channel table, and estimated vs measured energy. All files are written to `results/disaggregation/`:

| File | Contents |
|---|---|
| `disaggregated_power.csv` | **Disaggregated power traces.** Columns: `timestamp`, `datetime_utc`, one column per channel (`Appliance 1` … `Appliance 13`, `Unidentified appliance 1` … `Unidentified appliance 13`), `total_estimated_w`. One row per moment when any channel's power changes (3 348 rows). Each row's values hold until the next row. Unidentified channels built only from unmatched OFF events are all zero. |
| `events_assigned.csv` | Every input event with three added columns: `channel`, `action` (`on`, `off` or `unmatched_off`) and `unidentified` (True/False). 3 221 rows; none is dropped. |
| `load_channels.csv` | One row per channel: `channel`, `type`, `nominal_power_w`, `on_events`, `complete_cycles`, `unmatched_off_events`, `energy_kwh` |
| `summary.json` | Counts, estimated vs measured energy, the window shown in figure A |
| `disaggregation_window.png` | **A:** measured whole-house power (black line) with the estimated channels stacked beneath it. The 6 largest appliance channels are coloured; the rest are shown as "Other appliance channels" (grey) and "Unidentified channels" (hatched). **B:** the unidentified channels' power and their events in the same window, labelled U&lt;k&gt; = Unidentified appliance k. By default the window is the 6 h with the most events and complete mains data. |
| `unidentified_events.png` | Every event assigned to an unidentified channel over the whole recording (\|dP\| vs time; ▲ unidentified ON, ▼ unmatched OFF) |
| `load_channels.png` | One bar per detected channel (events assigned), labelled with its nominal power; the title gives the counts |

**Result on REDD house 1 (default parameters):**

| | |
|---|---|
| Input events read | 3 221 |
| **Detected load channels** | **26** = 13 appliance + 13 unidentified |
| Events assigned to appliance channels | 2 922 |
| Events assigned to unidentified channels | 299 (298 unmatched OFF + 1 ON) |
| ON periods ended by OFF event / timeout / repeat ON | 1 350 / 127 / 95 |
| Estimated channel energy vs measured whole-house energy | 128.7 kWh vs 167.7 kWh (77 %) |

The largest channels are a ~5.3 kW load (111 complete cycles), a ~215 W load (375 cycles), a ~1.5 kW load (281 cycles), a ~4.1 kW load (24) and a ~1.1 kW load (80). Twelve of the 13 unidentified channels consist only of unmatched OFF events. The most common unmatched OFF sizes are ~35 W, ~80 W and ~173 W (80, 79 and 43 events): small or decaying loads whose OFF step no longer matches their ON step.

## 5. How to run the code

From the project root (`nilm system/`), on Windows:

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\run_disaggregation.py
```

With the virtual environment activated, `python scripts/run_disaggregation.py` is the same command.

Optional arguments of `run_disaggregation.py`:

| Argument | Default | Purpose |
|---|---|---|
| `--input` | `data/redd_house1_events.csv` | Event CSV (relative to the project root, or an absolute path) |
| `--output-dir` | `results/disaggregation` | Where outputs are written |
| `--plot-start` | busiest window | UTC start of figure A, e.g. `"2011-05-03 08:00"` |
| `--plot-hours` | 6 | Length of figure A |

The event CSV is already in the project. To rebuild it from the raw REDD data: `.venv\Scripts\python.exe scripts\make_event_csv.py`. On first run this downloads the two mains files (~55 MB) into `data/redd/house_1/`. Figure A draws the measured mains from those files. If they are missing, it draws the steady levels from the event CSV's `power_after_w` column instead.

Tests: `.venv\Scripts\python.exe -m pytest -v tests`

## 6. Libraries and dependencies

**External libraries** (`requirements.txt`)

| Library | Version | Why | Where | Essential? |
|---|---|---|---|---|
| pandas | 2.3.3 | Read/write CSV; DataFrames for events, traces and channel table; rolling min/max in the detector; datetime formatting | `nilm/disaggregate.py`, `nilm/events.py`, `nilm/data.py`, `nilm/plots.py`, both scripts, tests | Yes in practice. The disaggregation loop alone could use the `csv` module, but the detector and outputs rely on pandas. |
| numpy | 2.0.2 | Array maths: cumulative sums for traces and detector levels, searching sorted times | same files | Yes in practice (replaceable with plain Python lists, but much slower on the 3.1 M-sample mains) |
| matplotlib | 3.9.4 | The three figures | `nilm/plots.py` | Needed only for figures; the function itself does not use it |
| pytest | 8.4.2 | Test runner | `tests/test_disaggregate.py` | Only for tests (the standard `unittest` module could replace it) |

scikit-learn, used by the previous version, is no longer needed and has been removed from `requirements.txt`.

**Standard-library modules:** `__future__` (annotations), `argparse`, `dataclasses`, `json`, `pathlib`, `sys`, `urllib.request`.

**Every import, by file**

| File | Imports |
|---|---|
| `nilm/__init__.py` | none |
| `nilm/data.py` | `from __future__ import annotations`, `import urllib.request`, `from pathlib import Path`, `import numpy as np`, `import pandas as pd` |
| `nilm/events.py` | `from __future__ import annotations`, `from dataclasses import dataclass`, `import numpy as np`, `import pandas as pd` |
| `nilm/disaggregate.py` | `from __future__ import annotations`, `from dataclasses import dataclass`, `from pathlib import Path`, `import numpy as np`, `import pandas as pd` |
| `nilm/plots.py` | `from __future__ import annotations`, `from pathlib import Path`, `import matplotlib`, `import matplotlib.pyplot as plt`, `import numpy as np`, `import pandas as pd` |
| `scripts/make_event_csv.py` | `from __future__ import annotations`, `import sys`, `from pathlib import Path`, `import pandas as pd`, `from nilm.data import download_mains, load_mains`, `from nilm.events import detect_events` |
| `scripts/run_disaggregation.py` | `from __future__ import annotations`, `import argparse`, `import json`, `import sys`, `from pathlib import Path`, `import numpy as np`, `import pandas as pd`, `from nilm.data import DATA_DIR, load_mains`, `from nilm.disaggregate import disaggregate_events`, `from nilm.plots import plot_channels, plot_unidentified_events, plot_window` |
| `tests/test_disaggregate.py` | `import sys`, `from pathlib import Path`, `import numpy as np`, `import pandas as pd`, `import pytest`, `from nilm.disaggregate import disaggregate_events`, `from nilm.events import detect_events` |

## 7. Testing

`tests/test_disaggregate.py` checks small event lists with known answers. **10 tests, all passing** (`10 passed` on the final run).

| Test | What it shows |
|---|---|
| `test_two_loads_become_two_appliance_channels` | Two loads (200 W, 1500 W) with interleaved cycles become exactly two appliance channels with correct power at given times and correct energy |
| **`test_unmatched_off_is_kept_as_unidentified_load`** | **A −900 W OFF step with no matching ON is kept:** action `unmatched_off`, channel `Unidentified appliance 1`, counted in the unidentified counts, present as a column in the trace output, and no event is dropped |
| `test_rare_load_is_unidentified_but_keeps_its_power` | A load seen only once is unidentified but its 700 W still appears in its trace |
| `test_unidentified_events_join_or_create_channels_by_size` | Unmatched OFFs of 900 W and 950 W share one unidentified channel; a 3000 W one creates a second channel |
| `test_missed_off_times_out` (×2) | An ON with no OFF lasts exactly `max_on_s`, both mid-file and when it is the last event. This test found and fixed a bug where a load still ON at the end of the file got zero duration. |
| `test_repeat_on_reuses_channel_instead_of_duplicating` | A second matching ON while a channel is ON reuses that channel (1 channel, 1 repeat ON) |
| `test_reads_csv_and_rejects_bad_columns` | Reads a real CSV file from disk and checks the output columns; a CSV without `timestamp`/`delta_power_w` raises a clear error |
| `test_detector_finds_steps_and_ignores_inrush_spike` (×2 noise seeds) | The detector used to build the input finds 4 known steps at the exact sample, with \|dP\| within 10 W, and does not turn a 3-sample inrush peak into an event |

**End-to-end checks run on the real data:**
* Both documented commands were run from the project root, after `results/` had been deleted.
* The script printed `3221 events read`, the counts above, and the 7 output files listed in section 4, all written to `results/disaggregation/`.
* **The input is really read:** running on a copy holding only the first 500 events printed `500 events read` and different counts (15 channels: 6 appliance, 9 unidentified).
* **Unidentified events are preserved:** all 3 221 events appear in `events_assigned.csv` with a channel. The 299 flagged unidentified (298 `unmatched_off`, 1 `on`) all carry an `Unidentified appliance k` label.
* **The traces agree with the channel table:** integrating `disaggregated_power.csv` over time reproduces each channel's `energy_kwh` (maximum difference 0.000 kWh). The total returns to 0 W after the last change.

## Workspace

**Removed:**
* The earlier signature-learning disaggregator (old `nilm/disaggregate.py`)
* Its sub-meter evaluation module `nilm/metrics.py`
* Its report `reports/01_event_based_disaggregation.md`
* Its outputs `results/01_event_disaggregation/`
* Python caches

None of these had been committed. A copy was kept in the session's temporary scratchpad folder, which may be cleared.

**Kept although not used by the disaggregation:** the REDD sub-meter files (`data/redd/house_1/channel_3.dat` … `channel_20.dat`, plus `labels.dat`). They are part of the original dataset and would be needed for any later evaluation against ground truth. They are gitignored and not committed.
