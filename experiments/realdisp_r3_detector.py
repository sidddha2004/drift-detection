"""REALDISP step R3a: does the PAMAP2-tuned Page-Hinkley detector transfer? (tuning seeds only)

Each client's E3b model is run WITHOUT adaptation through its stream; its error bits feed the online PH detector exactly
as in the engine (_PHOnline, delta 0.05, lambda 8, cooldown 30 windows). Metrics as in PAMAP2 Phase 3:
  false alarms per 1,000 clean windows (clean clients all rounds + drifted clients before the onset),
  recall = share of drifted clients with an alarm within 20 rounds of the onset, delay = rounds to the first such alarm,
  'ever' = alarm at any time after the onset (as in the Phase 6 descriptive number).
Streams: natural N1 (ideal -> self) and injected S1-S3 (`med`, same transforms as PAMAP2) with 5 of 14 clients drifting.
Writes results/realdisp/r3_detector.md|json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from src.data import DataConfig, build_federation  # noqa: E402
from src.drift import ClientStream, build_schedule, events_from_manifest, load_yaml  # noqa: E402
from src.drift.natural import NaturalClientStream, natural_events, natural_manifest, other_session_windows  # noqa: E402
from src.fl.engine import TrainConfig, predict, to_tensors  # noqa: E402
from src.fl.streaming import _PHOnline  # noqa: E402
from src.utils.io import load_config  # noqa: E402
from realdisp_r2_precheck import models as pretrained  # noqa: E402

OUT = ROOT / "results/realdisp"
N_ROUNDS, ONSET, N_DRIFT, PER_ROUND, HORIZON = 120, 30, 5, 2, 20
VAL_BLOCK = 4          # REALDISP val runs are 5-7 windows per activity: 16-window blocks would leave no clean calibration pool
PH, COOLDOWN = (0.05, 8.0), 30
INJECTED = [("S1", "s1_sudden", v) for v in ("virtual_gain_partial", "virtual_offset_partial", "virtual_rotation_partial", "real_partial")] + \
           [("S2", "s2_gradual", v) for v in ("virtual_rotation_partial", "real_partial")] + \
           [("S3", "s3_recurring", v) for v in ("virtual_rotation_partial", "real_partial")]


def injected_setup(clients, seed, scn_file, variant):
    scn = load_yaml(ROOT / "configs/scenarios_v2" / f"{scn_file}.yaml")
    scn["variants"][variant] = dict(scn["variants"][variant], coverage=N_DRIFT)
    sev = load_yaml(ROOT / "configs/scenarios_v2/severity.yaml")
    cls = {c: sorted(np.unique(cl.y["train"]).tolist()) for c, cl in clients.items()}
    man = build_schedule(scn, sev, variant, "med", seed, sorted(clients), cls)
    ev = events_from_manifest(man)
    fac = lambda cid, cl, e: ClientStream(cl, e, N_ROUNDS, seed, per_round=PER_ROUND, block=VAL_BLOCK, passes=int(scn.get("passes", 1)))
    return ev, fac


def detect(model, stream):
    ph, w, last, alarms = _PHOnline(*PH), 0, -10 ** 9, []
    for r in range(N_ROUNDS):
        x, y = stream.arrival_batch(r)
        err = (predict(model, to_tensors(x, y)[0]) != y).astype(float)
        for e in err:
            w += 1
            if ph.update(float(e)):
                if w - last >= COOLDOWN:
                    alarms.append((r, w)); last = w
                ph.reset()
    return alarms


def score(ev, alarms_by_client):
    fa, clean_w, hit, delay, ever = 0, 0, [], [], []
    for c, alarms in alarms_by_client.items():
        onsets = [cp["round"] for e in ev[c] for cp in e.change_points(N_ROUNDS) if cp["kind"] == "onset"]
        if not onsets:
            fa += len(alarms); clean_w += N_ROUNDS * PER_ROUND
            continue
        o = onsets[0]
        fa += sum(1 for r, _ in alarms if r < o); clean_w += o * PER_ROUND
        after = [r - o for r, _ in alarms if r >= o]
        hit.append(bool(after) and after[0] <= HORIZON); ever.append(bool(after))
        if after and after[0] <= HORIZON:
            delay.append(after[0])
    return dict(fa_per_1000=1000 * fa / clean_w, false_alarms=fa, clean_windows=clean_w, recall=float(np.mean(hit)),
                ever=float(np.mean(ever)), delay_mean=float(np.mean(delay)) if delay else float("nan"), n_drifted=len(hit))


def main():
    cfg = load_config(ROOT / "configs/realdisp_r1.yaml")
    dc, tc = DataConfig(**cfg["data"]), TrainConfig(**cfg["train"])
    clients, lm, _ = build_federation(dc)
    cal = {c: (cl.x["val"], cl.y["val"]) for c, cl in clients.items()}
    other = {c: other_session_windows(cl, "self", dc) for c, cl in clients.items()}
    rows = []
    for seed in cfg["seeds"]:
        pers = pretrained(seed, clients, cal, len(lm), tc)
        setups = []
        man = natural_manifest(clients, seed, N_ROUNDS, ONSET, N_DRIFT, "self")
        nev = natural_events(man)
        setups.append(("N1", "natural_self", nev,
                       lambda cid, cl, e: NaturalClientStream(cl, e, N_ROUNDS, seed, other=other[cid] if e else None, per_round=PER_ROUND, block=VAL_BLOCK)))
        for scn, f, v in INJECTED:
            ev, fac = injected_setup(clients, seed, f, v)
            setups.append((scn, v, ev, fac))
        for scn, v, ev, fac in setups:
            al = {c: detect(pers[c], fac(c, cl, ev[c])) for c, cl in clients.items()}
            rows.append(dict(seed=seed, scenario=scn, variant=v, **score(ev, al)))
            print(seed, scn, v, {k: round(x, 3) if isinstance(x, float) else x for k, x in rows[-1].items() if k not in ("seed", "scenario", "variant")}, flush=True)
    json.dump(rows, open(OUT / "r3_detector.json", "w"), indent=1)
    L = ["# REALDISP R3a: PAMAP2-tuned Page-Hinkley on REALDISP streams (tuning seeds 1001-1003)", "",
         f"PH delta {PH[0]}, lambda {PH[1]}, cooldown {COOLDOWN} windows; {PER_ROUND} labelled windows per round; {N_DRIFT} of 14 clients drift; "
         f"recall within {HORIZON} rounds. Bound used on PAMAP2: <= 1 false alarm per 1,000 clean windows.", "",
         "| scenario | variant | FA / 1000 clean windows | recall (20 rounds) | alarmed ever | mean delay (rounds) |", "|---|---|---|---|---|---|"]
    keys = sorted({(r["scenario"], r["variant"]) for r in rows})
    for k in keys:
        rs = [r for r in rows if (r["scenario"], r["variant"]) == k]
        fa = 1000 * sum(r["false_alarms"] for r in rs) / sum(r["clean_windows"] for r in rs)
        L.append(f"| {k[0]} | {k[1]} | {fa:.2f} | {np.mean([r['recall'] for r in rs]):.2f} | {np.mean([r['ever'] for r in rs]):.2f} | "
                 f"{np.nanmean([r['delay_mean'] for r in rs]):.1f} |")
    allfa = 1000 * sum(r["false_alarms"] for r in rows) / sum(r["clean_windows"] for r in rows)
    L += ["", f"Pooled false alarms: {allfa:.2f} per 1,000 clean windows."]
    (OUT / "r3_detector.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
