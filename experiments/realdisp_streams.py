"""REALDISP streaming runs with NATURAL drift (scenario N1: switch from the ideal to the self-placement recording).

Same engine, policies and pretrained-model recipe as the PAMAP2 streams (experiments/phase4_streaming.py); only the
stream source differs (src/drift/natural.py). Tuning-side seeds only (1001-1010) until the REALDISP analysis plan is
registered. Detector settings: the PAMAP2-tuned Page-Hinkley (delta 0.05, lambda 8) unless re-tuned later.
    python experiments/realdisp_streams.py --tag smoke --seeds 1001 --policies frozen_E3b_personal ph_head_long
Writes results/realdisp/streams_<tag>.json (metrics + per-round curves).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from src.data import DataConfig, build_federation  # noqa: E402
from src.drift.natural import NaturalClientStream, natural_events, natural_manifest, other_session_windows  # noqa: E402
from src.eval.streaming import stream_metrics  # noqa: E402
from src.fl.engine import TrainConfig  # noqa: E402
from src.fl.streaming import run_stream  # noqa: E402
from src.utils.io import load_config, run_metadata  # noqa: E402
from phase4_streaming import POLICIES  # noqa: E402
from realdisp_r2_precheck import models as pretrained  # noqa: E402

TUNING_SIDE = set(range(1001, 1011))
OUT = ROOT / "results/realdisp"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1001, 1002, 1003])
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--source", default="self")
    ap.add_argument("--n-drift", type=int, default=5)
    ap.add_argument("--n-rounds", type=int, default=120)
    ap.add_argument("--onset", type=int, default=30)
    ap.add_argument("--per-round", type=int, default=2)
    ap.add_argument("--confirmatory", action="store_true", help="allow evaluation seeds (only after the plan is registered)")
    args = ap.parse_args()
    if not args.confirmatory and not set(args.seeds) <= TUNING_SIDE:
        raise SystemExit("evaluation seeds are reserved for the registered confirmatory run")

    cfg = load_config(ROOT / "configs/realdisp_r1.yaml")
    dc, tc = DataConfig(**cfg["data"]), TrainConfig(**cfg["train"])
    clients, lm, _ = build_federation(dc)
    n_classes = len(lm)
    cal = {c: (cl.x["val"], cl.y["val"]) for c, cl in clients.items()}
    other = {c: other_session_windows(cl, args.source, dc) for c, cl in clients.items()}

    runs = []
    for seed in args.seeds:
        pers = pretrained(seed, clients, cal, n_classes, tc)
        man = natural_manifest(clients, seed, args.n_rounds, args.onset, args.n_drift, args.source)
        ev = natural_events(man)
        fac = lambda cid, cl, e, n, s: NaturalClientStream(cl, e, n, s, other=other[cid] if e else None, per_round=args.per_round)
        for p in args.policies:
            res = run_stream(clients, pers, ev, args.n_rounds, seed, n_classes, POLICIES[p], tc, stream_factory=fac)
            m = stream_metrics(res)
            runs.append({"seed": seed, "scenario": "N1", "variant": man["variant"], "policy": p, "drifted": man["drifted_clients"],
                         "metrics": m, "f1": res["f1"].tolist(), "alarms": res["alarms"], "up_bytes": res["up_bytes"].tolist(),
                         "clients": res["clients"]})
            print(f"seed {seed} {p:24s} drifted {man['drifted_clients']}  post-change F1 {m['post_change_f1']:.3f}  "
                  f"clean {m['clean_clients_post_f1']:.3f}  alarms {len(res['alarms'])}  uplink {m['uplink_bytes'] / 1e3:.0f} kB", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"meta": run_metadata(), "args": vars(args), "runs": runs}, open(OUT / f"streams_{args.tag}.json", "w"))
    print("saved", OUT / f"streams_{args.tag}.json")


if __name__ == "__main__":
    main()
