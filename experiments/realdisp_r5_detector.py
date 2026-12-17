"""REALDISP R5.1 / R5.4 (registered in docs/decisions.md, 2026-12-17; descriptive).

Same procedure as R3a (realdisp_r3_detector.py): each client's E3b model runs WITHOUT adaptation through its stream and its
error bits feed the online Page-Hinkley detector (cooldown 30 windows); recall within 20 rounds of the first onset, FA per
1,000 clean windows, alarmed ever, delay. Streams: N1 + the 8 injected variants. Error bits are computed once per stream,
then every PH setting is run on the same bits.

  --mode tune : seeds 1001-1003, PAMAP2 D2 grid (delta {0.02,0.05,0.1,0.2} x lambda {2,4,8,16}); selection = PAMAP2 rule
                (FA <= 1 per 1,000 clean windows, then minimum objective delay, a miss counted as 20 rounds).
                Writes results/realdisp/r5_ph_tune.json|md.
  --mode eval : evaluation seeds; PAMAP2 PH (0.05/8, R5.1) and the re-tuned PH (R5.4, from r5_ph_tune.json).
                Writes results/realdisp/r5_detector.json|md.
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
from src.fl.engine import TrainConfig, predict, to_tensors  # noqa: E402
from src.fl.streaming import _PHOnline  # noqa: E402
from src.utils.io import load_config, run_metadata  # noqa: E402
from realdisp_r2_precheck import models as pretrained  # noqa: E402
from realdisp_r3_detector import COOLDOWN, HORIZON, INJECTED, N_DRIFT, N_ROUNDS, ONSET, PER_ROUND, VAL_BLOCK, injected_setup  # noqa: E402

OUT = ROOT / "results/realdisp"
TUNE_SEEDS = [1001, 1002, 1003]
EVAL_SEEDS = [42, 123, 999, 2024, 7, 11, 13, 17, 19, 23]
GRID = [(d, l) for d in (0.02, 0.05, 0.1, 0.2) for l in (2.0, 4.0, 8.0, 16.0)]
PAMAP2_PH = (0.05, 8.0)
FA_BOUND = 1.0


def bits(model, stream):
    return [(predict(model, to_tensors(x, y)[0]) != y).astype(float) for x, y in (stream.arrival_batch(r) for r in range(N_ROUNDS))]


def run_ph(err_rounds, ph):
    det, w, last, alarms = _PHOnline(*ph), 0, -10 ** 9, []
    for r, err in enumerate(err_rounds):
        for e in err:
            w += 1
            if det.update(float(e)):
                if w - last >= COOLDOWN:
                    alarms.append(r); last = w
                det.reset()
    return alarms


def score(streams, ph):
    """streams: list of (onset or None, err_rounds). Pooled over all streams given."""
    fa = clean = 0
    hit, ever, delay = [], [], []
    for onset, err in streams:
        al = run_ph(err, ph)
        if onset is None:
            fa += len(al); clean += N_ROUNDS * PER_ROUND
            continue
        fa += sum(r < onset for r in al); clean += onset * PER_ROUND
        after = [r - onset for r in al if r >= onset]
        h = bool(after) and after[0] <= HORIZON
        hit.append(h); ever.append(bool(after))
        delay.append(after[0] if h else None)
    d = [x for x in delay if x is not None]
    return dict(fa_per_1000=1000 * fa / max(clean, 1), false_alarms=fa, clean_windows=clean, n_drifted=len(hit),
                recall=float(np.mean(hit)), ever=float(np.mean(ever)), delay=float(np.mean(d)) if d else float("nan"),
                objective=float((sum(d) + HORIZON * (len(hit) - len(d))) / len(hit)))


def collect(seeds):
    cfg = load_config(ROOT / "configs/realdisp_r1.yaml")
    dc, tc = DataConfig(**cfg["data"]), TrainConfig(**cfg["train"])
    clients, lm, _ = build_federation(dc)
    cal = {c: (cl.x["val"], cl.y["val"]) for c, cl in clients.items()}
    other = {c: other_session_windows(cl, "self", dc) for c, cl in clients.items()}
    data = {}                                       # (seed, scenario, variant) -> list of (onset, err_rounds)
    for seed in seeds:
        pers = pretrained(seed, clients, cal, len(lm), tc)
        nev = natural_events(natural_manifest(clients, seed, N_ROUNDS, ONSET, N_DRIFT, "self"))
        setups = [("N1", "natural_self", nev, lambda cid, cl, e, seed=seed: NaturalClientStream(
            cl, e, N_ROUNDS, seed, other=other[cid] if e else None, per_round=PER_ROUND, block=VAL_BLOCK))]
        for scn, f, v in INJECTED:
            ev, fac = injected_setup(clients, seed, f, v)
            setups.append((scn, v, ev, fac))
        for scn, v, ev, fac in setups:
            rows = []
            for c, cl in clients.items():
                on = [cp["round"] for e in ev[c] for cp in e.change_points(N_ROUNDS) if cp["kind"] == "onset"]
                rows.append((on[0] if on else None, bits(pers[c], fac(c, cl, ev[c]))))
            data[(seed, scn, v)] = rows
        print("bits", seed, flush=True)
    return data


def table(data, keys, phs):
    L = ["| scenario | variant | " + " | ".join(f"PH {d}/{l:g}: FA/1000, recall, ever, delay" for d, l in phs) + " |",
         "|---|---|" + "---|" * len(phs)]
    out = {}
    for k in keys:
        cells = []
        for ph in phs:
            s = score([x for (sd, scn, v), rows in data.items() if (scn, v) == k for x in rows], ph)
            out.setdefault(f"{ph[0]}/{ph[1]:g}", {})[f"{k[0]}:{k[1]}"] = s
            cells.append(f"{s['fa_per_1000']:.2f}, {s['recall']:.2f}, {s['ever']:.2f}, {s['delay']:.1f}")
        L.append(f"| {k[0]} | {k[1]} | " + " | ".join(cells) + " |")
    for ph in phs:
        s = score([x for rows in data.values() for x in rows], ph)
        out[f"{ph[0]}/{ph[1]:g}"]["pooled"] = s
        L.append(f"\nPooled, PH {ph[0]}/{ph[1]:g}: FA {s['fa_per_1000']:.2f} per 1,000 clean windows, recall {s['recall']:.2f}, "
                 f"ever {s['ever']:.2f}, delay {s['delay']:.1f} rounds, objective {s['objective']:.2f}")
    return L, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tune", "eval"], required=True)
    args = ap.parse_args()
    keys = [("N1", "natural_self")] + [(s, v) for s, _, v in INJECTED]
    if args.mode == "tune":
        data = collect(TUNE_SEEDS)
        allrows = [x for rows in data.values() for x in rows]
        grid = []
        for ph in GRID:
            s = score(allrows, ph)
            grid.append(dict(delta=ph[0], lam=ph[1], **s))
            print(ph, {k: round(v, 3) for k, v in s.items() if isinstance(v, float)}, flush=True)
        feas = [g for g in grid if g["fa_per_1000"] <= FA_BOUND]
        best = min(feas, key=lambda g: g["objective"]) if feas else min(grid, key=lambda g: g["fa_per_1000"])
        json.dump({"meta": run_metadata(), "grid": grid, "selected": [best["delta"], best["lam"]], "feasible": bool(feas)},
                  open(OUT / "r5_ph_tune.json", "w"), indent=1)
        L = ["# REALDISP R5.4: Page-Hinkley re-tuned on REALDISP (tuning seeds 1001-1003, N1 + 8 injected)", "",
             f"Rule (PAMAP2): FA <= {FA_BOUND} per 1,000 clean windows, then minimum objective delay (miss = {HORIZON} rounds).", "",
             "| delta | lambda | FA/1000 | recall | ever | delay | objective |", "|---|---|---|---|---|---|---|"]
        for g in grid:
            L.append(f"| {g['delta']} | {g['lam']:g} | {g['fa_per_1000']:.2f} | {g['recall']:.2f} | {g['ever']:.2f} | {g['delay']:.1f} | {g['objective']:.2f} |")
        L += ["", f"Selected: delta {best['delta']}, lambda {best['lam']:g} (PAMAP2 setting: {PAMAP2_PH[0]}/{PAMAP2_PH[1]:g})."]
        L2, _ = table(data, keys, [PAMAP2_PH, (best["delta"], best["lam"])])
        (OUT / "r5_ph_tune.md").write_text("\n".join(L + ["", "## Per variant (tuning seeds)", ""] + L2) + "\n")
        print("\n".join(L))
    else:
        sel = tuple(json.load(open(OUT / "r5_ph_tune.json"))["selected"])
        phs = [PAMAP2_PH] + ([sel] if sel != PAMAP2_PH else [])
        data = collect(EVAL_SEEDS)
        L, out = table(data, keys, phs)
        json.dump({"meta": run_metadata(), "results": out}, open(OUT / "r5_detector.json", "w"), indent=1)
        head = ["# REALDISP R5.1 / R5.4: detector on the 10 evaluation seeds (E3b without adaptation)", "",
                f"Cooldown {COOLDOWN} windows; {PER_ROUND} labelled windows per round; {N_DRIFT} of 14 clients drift; recall within "
                f"{HORIZON} rounds of the first onset. PH {PAMAP2_PH[0]}/{PAMAP2_PH[1]:g} = PAMAP2 setting (transfer, R5.1)"
                + (f"; PH {sel[0]}/{sel[1]:g} = re-tuned on REALDISP tuning seeds (R5.4)." if len(phs) > 1 else "; re-tuning selected the same setting."), ""]
        (OUT / "r5_detector.md").write_text("\n".join(head + L) + "\n")
        print("\n".join(head + L))


if __name__ == "__main__":
    main()
