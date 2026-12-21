"""REALDISP R4-B: refit the virtual/real type classifier on REALDISP tuning episodes (additional, not confirmatory).

Episodes come from the deployed pipeline itself: injected S1-S3 streams (`med`, 5 of 14 clients) run under
ph_mode_oracle (PH alarms, repair chosen by the true mode), and at every alarm the typer's 14 label-free features are
recorded with the true mode. Only alarms of drifted clients at or after their first onset are kept (false alarms have
no type). Same features, scaler and GradientBoostingClassifier(150, depth 3) as the PAMAP2 typer.
  fit seeds   1004-1010  -> results/realdisp/typer_refit.pkl
  check seeds 1001-1003  -> recall per true mode, PAMAP2 typer vs refit typer on the same episodes
Evaluation seeds are never used here. Writes results/realdisp/typer_refit.md|json.
"""
import dataclasses
import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("DRIFT_BENCH", "v2")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from src.data import DataConfig, build_federation  # noqa: E402
from src.detect.detectors import make_calibration  # noqa: E402
from src.detect.drift_type import Memory, episode_features, series  # noqa: E402
from src.detect.signals import cal_signals  # noqa: E402
from src.drift import ClientStream  # noqa: E402
from src.fl.engine import TrainConfig  # noqa: E402
from src.fl.streaming import run_stream  # noqa: E402
from src.utils.io import load_config  # noqa: E402
from phase4_streaming import LABEL_FREE, POLICIES, apply_tuned, train_mode_classifier  # noqa: E402
from realdisp_r2_precheck import models as pretrained  # noqa: E402
from realdisp_r3_detector import INJECTED, N_ROUNDS, VAL_BLOCK, injected_setup  # noqa: E402

OUT = ROOT / "results/realdisp"
FIT, CHECK = list(range(1004, 1011)), [1001, 1002, 1003]


def collect(seeds, clients, cal, n_classes, tc):
    rows = []
    for seed in seeds:
        pers = pretrained(seed, clients, cal, n_classes, tc)
        for scn, f, v in INJECTED:
            ev, f3 = injected_setup(clients, seed, f, v)
            onset = {c: min(cp["round"] for e in ev[c] for cp in e.change_points(N_ROUNDS) if cp["kind"] == "onset")
                     for c in ev if ev[c]}
            calib = {c: make_calibration(cal_signals(pers[c], ClientStream(clients[c], [], 60, seed, block=VAL_BLOCK))) for c in clients}
            mem = {c: Memory() for c in clients}

            def typer(cid, rec, ev=ev, onset=onset, calib=calib, mem=mem, seed=seed, scn=scn, v=v):
                out = episode_features(series(rec, calib[cid]), rec["alarm_window"], rec["per_round"], mem[cid])
                if out is None:
                    return None
                feats, sig = out
                mem[cid].sigs.append(sig[:-1]); mem[cid].levels.append(float(sig[-1]))
                mode = ev[cid][0].mode if ev[cid] else "virtual"
                if cid in onset and rec["alarm_round"] >= onset[cid]:
                    rows.append(dict(seed=seed, scn=scn, variant=v, client=int(cid), round=int(rec["alarm_round"]),
                                     mode=mode, x=np.asarray(feats, float)))
                return {"mode": mode, "type4": None, "channels": ()}

            pol = dataclasses.replace(apply_tuned(POLICIES["ph_mode_oracle"]), typer=typer)
            run_stream(clients, pers, ev, N_ROUNDS, seed, n_classes, pol, tc,
                       stream_factory=lambda cid, cl, e, n, s, f3=f3: f3(cid, cl, e))
            print(seed, scn, v, "episodes so far", len(rows), flush=True)
    return rows


def recall(clf, sc, rows):
    X = np.stack([r["x"] for r in rows])[:, LABEL_FREE]
    y = np.array([r["mode"] for r in rows])
    p = clf.predict(sc.transform(X))
    return {m: dict(recall=float(np.mean(p[y == m] == m)), n=int((y == m).sum())) for m in ("virtual", "real")} | \
           {"accuracy": float(np.mean(p == y)), "balanced": float(np.mean([np.mean(p[y == m] == m) for m in ("virtual", "real")]))}


def main():
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    cfg = load_config(ROOT / "configs/realdisp_r1.yaml")
    dc, tc = DataConfig(**cfg["data"]), TrainConfig(**cfg["train"])
    clients, lm, _ = build_federation(dc)
    cal = {c: (cl.x["val"], cl.y["val"]) for c, cl in clients.items()}
    fit_rows = collect(FIT, clients, cal, len(lm), tc)
    chk_rows = collect(CHECK, clients, cal, len(lm), tc)
    X = np.stack([r["x"] for r in fit_rows])[:, LABEL_FREE]
    y = np.array([r["mode"] for r in fit_rows])
    sc = StandardScaler().fit(X)
    clf = GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=0).fit(sc.transform(X), y)
    pickle.dump({"clf": clf, "sc": sc, "fit_seeds": FIT, "n": len(y)}, open(OUT / "typer_refit.pkl", "wb"))
    pam_clf, pam_sc = train_mode_classifier()
    res = {"fit": {"n": len(y), "virtual_share": float((y == "virtual").mean())},
           "check_pamap2_typer": recall(pam_clf, pam_sc, chk_rows), "check_refit_typer": recall(clf, sc, chk_rows),
           "fit_pamap2_typer": recall(pam_clf, pam_sc, fit_rows)}
    json.dump(res, open(OUT / "typer_refit.json", "w"), indent=1)
    L = ["# REALDISP R4-B: type classifier refitted on REALDISP tuning episodes", "",
         f"Fit: {len(y)} alarm episodes from seeds 1004-1010 ({res['fit']['virtual_share']:.2f} virtual). "
         f"Check: {len(chk_rows)} episodes from seeds 1001-1003 (not used for fitting).", "",
         "| typer | episodes | virtual recall | real recall | balanced accuracy |", "|---|---|---|---|---|"]
    for name, k in (("PAMAP2 typer (A)", "check_pamap2_typer"), ("REALDISP refit (B)", "check_refit_typer")):
        r = res[k]
        L.append(f"| {name}, check seeds | {r['virtual']['n'] + r['real']['n']} | {r['virtual']['recall']:.2f} | "
                 f"{r['real']['recall']:.2f} | {r['balanced']:.2f} |")
    r = res["fit_pamap2_typer"]
    L.append(f"| PAMAP2 typer (A), fit seeds | {r['virtual']['n'] + r['real']['n']} | {r['virtual']['recall']:.2f} | "
             f"{r['real']['recall']:.2f} | {r['balanced']:.2f} |")
    (OUT / "typer_refit.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
