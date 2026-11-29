# FYP – NILM system

Event-based load disaggregation: split whole-house power events into estimated
individual load channels ("Appliance k" and "Unidentified appliance k").

Full description: [reports/event_disaggregation_report.md](reports/event_disaggregation_report.md)

## Files

The working code (the disaggregation function itself) is in **`nilm/disaggregate.py`**.
Everything else prepares its input, runs it, draws the results or tests it.

### Code
| File | What it does |
|---|---|
| `nilm/disaggregate.py` | **The disaggregation function** `disaggregate_events(input_csv)`. Reads the event CSV, groups ON/OFF steps into load channels named `Appliance k` / `Unidentified appliance k`, and returns the power traces, the events with their assigned channel, the channel table and the counts. |
| `scripts/run_disaggregation.py` | **The script you run.** Calls `disaggregate_events`, prints the channel counts, and saves the CSVs and figures to `results/disaggregation/`. |
| `nilm/events.py` | Step detector: finds ON/OFF power steps in the whole-house signal. Used only to build the input CSV. |
| `nilm/data.py` | Downloads and loads the REDD house 1 mains (whole-house power). |
| `nilm/plots.py` | Draws the three figures. |
| `scripts/make_event_csv.py` | Builds the input file `data/redd_house1_events.csv` from the REDD mains. Only needed to rebuild that file. |
| `nilm/__init__.py` | Marks `nilm/` as a Python package (one-line description, no code). |
| `tests/test_disaggregate.py` | 10 pytest tests, including one showing that an unmatched event is kept as an unidentified load. |

### Data
| File | What it is |
|---|---|
| `data/redd_house1_events.csv` | **The input**: 3,221 whole-house power events (`timestamp`, `datetime_utc`, `delta_power_w`, `power_before_w`, `power_after_w`). |
| `data/redd/house_1/` | Raw REDD files: `channel_1.dat` and `channel_2.dat` are the mains, `channel_3` to `channel_20` are the per-appliance meters (kept, not used), `labels.dat` names each channel. Downloaded, not tracked by git. |

### Outputs (`results/disaggregation/`, regenerated on every run)
| File | What it is |
|---|---|
| `disaggregated_power.csv` | Estimated power of each channel over time: one column per channel plus `total_estimated_w`. Each row holds until the next one. |
| `events_assigned.csv` | Every input event with its assigned `channel`, its `action` (`on`, `off` or `unmatched_off`) and an `unidentified` flag. |
| `load_channels.csv` | One row per channel: type, nominal power, cycles and energy. |
| `summary.json` | The counts and energy totals. |
| `disaggregation_window.png` | A 6-hour window: whole-house power with the estimated channels stacked beneath it, and the unidentified loads in a separate panel. |
| `unidentified_events.png` | All unidentified events across the whole recording. |
| `load_channels.png` | One bar per detected channel, with the channel count in the title. |

### Documentation and setup
| File | What it is |
|---|---|
| `reports/event_disaggregation_report.md` | Full report: input, algorithm, outputs, how to run, libraries, tests. |
| `README.md` | This file. |
| `requirements.txt` | External libraries: numpy, pandas, matplotlib, plus pytest for the tests. |
| `.gitignore` | Keeps the virtual environment, the raw REDD files and caches out of git. |

## Run (from the project root, Windows)
```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe scripts\run_disaggregation.py
.venv\Scripts\python.exe -m pytest -q tests
```
`data/redd_house1_events.csv` is included. To rebuild it from the raw REDD mains
(downloads ~55 MB on first run): `.venv\Scripts\python.exe scripts\make_event_csv.py`.
