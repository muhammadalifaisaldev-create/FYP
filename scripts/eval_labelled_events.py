"""Run a labelled ΔP/ΔQ event list through the pipeline and score it per appliance.

    python scripts/eval_labelled_events.py examples/synthetic_nilm_labelled_events.csv \
        --model models/redd_house1.joblib --out results/synthetic_labelled

The event list is turned into a 1 Hz total_P_W / total_Q_VAR series
(baseline + cumulative sum of the steps), the step-change detector runs on P
(settings taken from the model bundle), ΔQ is read from the same steady
windows, and each detected step is identified by the nearest (ΔP, ΔQ)
signature (one or two appliances per step). Signatures are learned
leave-one-out: the rows a detection covers are left out when fitting it.

Three results are written:
  end_to_end   series -> detector -> ΔP/ΔQ signature classifier
  labels_only  each labelled row's own ΔP/ΔQ -> signature classifier (no detector)
  p_only_*     same as end_to_end but the classifier ignores ΔQ (ablation)
  redd_rf      series -> detector -> the existing REDD RF (P only), if --model given
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from nilm.classifier import SignatureClassifier, split_label  # noqa: E402
from nilm.detector import DetectorParams, detect_pq  # noqa: E402
from nilm.labelled_events import (load_labelled_events, match_events, rebuild_series, score,  # noqa: E402
                                  summary_row)


def per_appliance(true_sets, pred_sets, name):
    df = score(true_sets, pred_sets)
    df = pd.concat([df, summary_row(df, "micro avg").to_frame().T], ignore_index=True)
    df.insert(0, "run", name)
    return df


def run(labelled, prm, args, bundle=None, noise=(0.0, 0.0), tag="clean"):
    series = rebuild_series(labelled, args.base_p, args.base_q, noise_p=noise[0], noise_q=noise[1],
                            seed=args.seed)
    det = detect_pq(series, prm)
    cover = match_events(det, labelled, args.tol)
    true_sets, pred_sets, rows, ponly = [], [], [], []
    for k, (t, dp, dq, idx) in enumerate(zip(det.t, det.delta_p, det.delta_q, cover)):
        clf = SignatureClassifier().fit(labelled.drop(index=labelled.index[idx]))
        pred, dist = clf.predict_one(dp, dq)
        ponly.append(SignatureClassifier(use_q=False).fit(labelled.drop(index=labelled.index[idx]))
                     .predict_one(dp, dq)[0])
        truth = sorted(sum((labelled.labels.iloc[i] for i in idx), []))
        true_sets.append(truth)
        pred_sets.append(pred)
        rows.append({"t": int(t), "delta_P": round(dp, 1), "delta_Q": round(dq, 1),
                     "label_rows_t": ";".join(str(labelled.time_seconds.iloc[i]) for i in idx),
                     "true": ";".join(truth), "predicted": ";".join(pred), "distance": round(dist, 2),
                     "correct": truth == pred})
    covered = set(i for c in cover for i in c)
    missed = [i for i in range(len(labelled)) if i not in covered]
    for i in missed:                       # rows no detection covered: all labels are FN
        true_sets.append(list(labelled.labels.iloc[i]))
        pred_sets.append([])
        rows.append({"t": int(labelled.time_seconds.iloc[i]), "delta_P": np.nan, "delta_Q": np.nan,
                     "label_rows_t": str(labelled.time_seconds.iloc[i]),
                     "true": labelled.event_label.iloc[i], "predicted": "(not detected)",
                     "distance": np.nan, "correct": False})
    events = pd.DataFrame(rows).sort_values("t").reset_index(drop=True)
    events.insert(0, "run", f"end_to_end_{tag}")
    n_det_matched = sum(1 for c in cover if c)
    detection = {"run": tag, "label_rows": len(labelled),
                 "appliance_events": int(labelled.number_of_events.sum()),
                 "detections": len(det), "detections_matched": n_det_matched,
                 "rows_covered": len(covered), "rows_missed": len(missed),
                 "detections_covering_2plus_rows": sum(1 for c in cover if len(c) > 1),
                 "precision": n_det_matched / max(len(det), 1),
                 "recall": len(covered) / len(labelled)}
    detection["f1"] = 2 * detection["precision"] * detection["recall"] / (
        detection["precision"] + detection["recall"])
    metrics = [per_appliance(true_sets, pred_sets, f"end_to_end_{tag}"),
               per_appliance(true_sets, ponly + [[] for _ in missed], f"p_only_signature_{tag}")]
    events["p_only_predicted"] = events.t.map(dict(zip(det.t.astype(int), [";".join(p) for p in ponly])))

    if bundle is not None:                 # existing REDD random forest, P only
        from nilm.features import event_features
        X = event_features(series.total_P_W.to_numpy(float), det)[bundle["features"]]
        app = bundle["model"].predict(X)
        name = {a.lower(): a for a in labelled.labels.explode().map(lambda x: split_label(x)[0])}
        rf_pred = [[f"{name.get(a, a)}_{'ON' if dp > 0 else 'OFF'}"] for a, dp in zip(app, det.delta_p)]
        rf_pred += [[] for _ in missed]
        metrics.append(per_appliance(true_sets, rf_pred, f"redd_rf_{tag}"))
        events["redd_rf_predicted"] = None
        order = list(det.t.astype(int)) + [int(labelled.time_seconds.iloc[i]) for i in missed]
        m = dict(zip(order, [";".join(p) or "(not detected)" for p in rf_pred]))
        events["redd_rf_predicted"] = events.t.map(m)
    return series, det, events, detection, metrics


def labels_only(labelled):
    true_sets, pred_sets = [], []
    for i in range(len(labelled)):
        clf = SignatureClassifier().fit(labelled.drop(index=labelled.index[i]))
        pred, _ = clf.predict_one(labelled.delta_P_W.iloc[i], labelled.delta_Q_VAR.iloc[i])
        true_sets.append(sorted(labelled.labels.iloc[i]))
        pred_sets.append(pred)
    return per_appliance(true_sets, pred_sets, "labels_only")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", type=Path)
    ap.add_argument("--model", type=Path, default=None, help="REDD bundle: detector settings + RF baseline")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "synthetic_labelled")
    ap.add_argument("--base-p", type=float, default=100.0, help="W always-on baseline added to P")
    ap.add_argument("--base-q", type=float, default=20.0, help="VAR baseline added to Q")
    ap.add_argument("--noise-p", type=float, default=3.0, help="W std for the noisy run")
    ap.add_argument("--noise-q", type=float, default=2.0, help="VAR std for the noisy run")
    ap.add_argument("--tol", type=int, default=2, help="s, detection-to-label matching tolerance")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    labelled = load_labelled_events(a.csv)
    bundle = None
    prm = DetectorParams()
    if a.model:
        from nilm.model import detector_params, load_model
        bundle = load_model(a.model)
        prm = detector_params(bundle)
    print("detector:", prm.to_dict())

    a.out.mkdir(parents=True, exist_ok=True)
    all_metrics, all_det, all_events = [labels_only(labelled)], [], []
    for tag, noise in [("clean", (0.0, 0.0)), ("noisy", (a.noise_p, a.noise_q))]:
        series, det, events, detection, metrics = run(labelled, prm, a, bundle, noise, tag)
        all_metrics += metrics
        all_det.append(detection)
        all_events.append(events)
        series.to_csv(a.out / f"series_{tag}.csv", index=False)
    metrics = pd.concat(all_metrics, ignore_index=True)
    for c in ["precision", "recall", "f1"]:
        metrics[c] = pd.to_numeric(metrics[c]).round(3)
    det = pd.DataFrame(all_det).round(3)
    events = pd.concat(all_events, ignore_index=True)
    metrics.to_csv(a.out / "per_appliance_metrics.csv", index=False)
    det.to_csv(a.out / "detection_metrics.csv", index=False)
    events.to_csv(a.out / "events.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print("\nDETECTION\n", det.to_string(index=False))
        print("\nPER APPLIANCE\n", metrics.to_string(index=False))
        print("\nWRONG / MISSED (end-to-end)\n", events[~events.correct].to_string(index=False))
    return metrics, det, events


if __name__ == "__main__":
    main()
