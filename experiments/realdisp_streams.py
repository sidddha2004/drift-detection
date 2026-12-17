"""REALDISP streaming runs: NATURAL drift (N1: ideal -> self recording at round 30) and INJECTED drift (S1-S3, `med`,
same transforms as PAMAP2), 5 of 14 clients drifting, 2 labelled windows per round.

Same engine, policies, pretrained-model recipe, PH settings (decision D-R7: PAMAP2 settings, not re-tuned) and type
classifier (trained on PAMAP2 Phase 3 episodes of seeds 1004-1010; transferred unchanged) as the PAMAP2 streams.
Tuning-side seeds only (1001-1010) until the REALDISP analysis plan is registered.
    python experiments/realdisp_streams.py --tag r3 --variants N1:natural_self S1:virtual_gain_partial --policies ...
Writes results/realdisp/streams_<tag>.json (metrics, per-round F1, alarms, uplink, typer decisions).
"""
import argparse
import dataclasses
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("DRIFT_BENCH", "v2")          # the PAMAP2 type classifier comes from the v2 Phase 3 episodes
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from src.data import DataConfig, build_federation  # noqa: E402
from src.drift.natural import NaturalClientStream, natural_events, natural_manifest, other_session_windows  # noqa: E402
from src.eval.streaming import stream_metrics  # noqa: E402
from src.fl.engine import TrainConfig  # noqa: E402
from src.fl.streaming import run_stream  # noqa: E402
from src.utils.io import load_config, run_metadata  # noqa: E402
from phase4_streaming import LABEL_FREE, POLICIES, apply_tuned, is_learned, train_mode_classifier  # noqa: E402
from src.detect.detectors import make_calibration  # noqa: E402
from src.detect.drift_type import Memory, episode_features, series  # noqa: E402
from src.detect.signals import cal_signals  # noqa: E402
from src.drift import ClientStream  # noqa: E402
from realdisp_r2_precheck import models as pretrained  # noqa: E402
from realdisp_r3_detector import INJECTED, N_DRIFT, N_ROUNDS, ONSET, PER_ROUND, VAL_BLOCK, injected_setup  # noqa: E402

TUNING_SIDE = set(range(1001, 1011))
OUT = ROOT / "results/realdisp"
SCN_FILE = {s: f for s, f, _ in INJECTED}
MUTUAL_SUBJECTS = [2, 5, 15]
MUTUAL_EMPTY = {(15, "mutual4")}


def make_typer(clf, sc, models, clients, seed, events=None):
    """As phase4_streaming.make_typer, but the clean calibration pool uses REALDISP's 4-window val blocks (VAL_BLOCK)."""
    cal = {c: make_calibration(cal_signals(models[c], ClientStream(clients[c], [], 60, seed, block=VAL_BLOCK))) for c in clients}
    mem = {c: Memory() for c in clients}

    def typer(cid, rec):
        out = episode_features(series(rec, cal[cid]), rec["alarm_window"], rec["per_round"], mem[cid])
        if out is None:
            return None
        feats, sig = out
        mem[cid].sigs.append(sig[:-1]); mem[cid].levels.append(float(sig[-1]))
        if events is not None:
            return {"mode": events[cid][0].mode if events[cid] else "virtual", "type4": None, "channels": ()}
        proba = clf.predict_proba(sc.transform(feats[LABEL_FREE][None]))[0]
        pv = float(proba[list(clf.classes_).index("virtual")])
        return {"mode": "virtual" if pv >= 0.5 else "real", "type4": None, "channels": (), "p_virtual": pv}
    return typer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1001, 1002, 1003])
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--variants", nargs="+", default=["N1:natural_self"])
    ap.add_argument("--typer", choices=["pamap2", "realdisp"], default="pamap2",
                    help="pamap2: PAMAP2 typer unchanged (R4-A); realdisp: refit on REALDISP tuning episodes (R4-B, results/realdisp/typer_refit.pkl)")
    ap.add_argument("--ph", type=float, nargs=2, default=None, metavar=("DELTA", "LAM"),
                    help="R5.4: override the PH setting of every PH-triggered policy (default: tuned PAMAP2 setting)")
    ap.add_argument("--confirmatory", action="store_true", help="allow evaluation seeds (only after the plan is registered)")
    args = ap.parse_args()
    if not args.confirmatory and not set(args.seeds) <= TUNING_SIDE:
        raise SystemExit("evaluation seeds are reserved for the registered confirmatory run")

    cfg = load_config(ROOT / "configs/realdisp_r1.yaml")
    dc, tc = DataConfig(**cfg["data"]), TrainConfig(**cfg["train"])
    clients, lm, _ = build_federation(dc)
    n_classes = len(lm)
    cal = {c: (cl.x["val"], cl.y["val"]) for c, cl in clients.items()}
    other = {c: other_session_windows(cl, "self", dc) for c, cl in clients.items()}
    mutual = {}                                      # R5.3: (client, k) -> mutual<k> windows; subject15_mutual4 is empty
    for var in args.variants:
        if var.startswith("N2:"):
            src = var.split(":")[1]
            for c in MUTUAL_SUBJECTS:
                if (c, src) not in MUTUAL_EMPTY:
                    mutual[(c, src)] = other_session_windows(clients[c], src, dc)
    clf = sc = None
    if any(is_learned(p) for p in args.policies):
        if args.typer == "realdisp":
            import pickle
            blob = pickle.load(open(OUT / "typer_refit.pkl", "rb"))
            clf, sc = blob["clf"], blob["sc"]
        else:
            clf, sc = train_mode_classifier()

    out_path = OUT / f"streams_{args.tag}.json"
    runs = []
    for seed in args.seeds:
        glob, pers = pretrained(seed, clients, cal, n_classes, tc, with_global=True)
        for var in args.variants:
            scn, v = var.split(":")
            if scn == "N1":
                ev = natural_events(natural_manifest(clients, seed, N_ROUNDS, ONSET, N_DRIFT, "self"))
                fac = lambda cid, cl, e, n, s: NaturalClientStream(cl, e, n, s, other=other[cid] if e else None, per_round=PER_ROUND, block=VAL_BLOCK)
            elif scn == "N2":
                drift_ids = [c for c in MUTUAL_SUBJECTS if (c, v) in mutual]
                ev = natural_events(natural_manifest(clients, seed, N_ROUNDS, ONSET, len(drift_ids), v, drifted=drift_ids))
                fac = lambda cid, cl, e, n, s, v=v: NaturalClientStream(cl, e, n, s, other=mutual[(cid, v)] if e else None, per_round=PER_ROUND, block=VAL_BLOCK)
            else:
                ev, f3 = injected_setup(clients, seed, SCN_FILE[scn], v)
                fac = lambda cid, cl, e, n, s, f3=f3: f3(cid, cl, e)
            drifted = sorted(c for c in ev if ev[c])
            for p in args.policies:
                pol, log = apply_tuned(POLICIES[p]), []   # tuned detector settings, as in phase4_streaming
                if args.ph and pol.trigger == "detector" and pol.detector_kind != "adwin":
                    pol = dataclasses.replace(pol, detector=tuple(args.ph))
                start = {c: (glob if pol.start_model == "global" else pers[c]) for c in clients}
                if is_learned(p) or p == "ph_mode_oracle":
                    if p == "ph_mode_oracle":
                        if scn in ("N1", "N2"):
                            continue                   # natural drift has no true mode
                        typer = make_typer(None, None, start, clients, seed, events=ev)
                    else:
                        typer = make_typer(clf, sc, start, clients, seed)

                    def logged(cid, rec, typer=typer, log=log):
                        o = typer(cid, rec)
                        log.append([int(cid), int(rec["alarm_round"]), o["mode"] if o else None])
                        return o
                    pol = dataclasses.replace(pol, typer=logged)
                res = run_stream(clients, start, ev, N_ROUNDS, seed, n_classes, pol, tc, stream_factory=fac)
                m = stream_metrics(res)
                runs.append({"seed": seed, "scenario": scn, "variant": v, "policy": p, "typer": args.typer, "ph": list(pol.detector) if pol.trigger == "detector" else None, "drifted": drifted, "metrics": m,
                             "f1": res["f1"].tolist(), "alarms": res["alarms"], "up_bytes": res["up_bytes"].tolist(),
                             "clients": res["clients"], "typer_log": log,
                             "true_mode": {str(c): ev[c][0].mode for c in drifted}})
                print(f"seed {seed} {scn}:{v:26s} {p:22s} post {m['post_change_f1']:.3f} clean {m['clean_clients_post_f1']:.3f} "
                      f"alarms {len(res['alarms'])} up {m['uplink_bytes'] / 1e3:.0f} kB typer {len(log)}", flush=True)
            json.dump({"meta": run_metadata(), "args": vars(args), "runs": runs}, open(out_path, "w"))   # checkpoint
    print("saved", out_path)


if __name__ == "__main__":
    main()
