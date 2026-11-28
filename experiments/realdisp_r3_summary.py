"""REALDISP step R3 summary (tuning seeds 1001-1003): post-change / clean / worst-client F1 and uplink per system and
scenario, typer accuracy on injected drift (typer_log vs true_mode), typer choices on natural drift.
Reads results/realdisp/streams_r3.json, writes results/realdisp/r3_summary.md|json. Descriptive only, no tests."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
_key = lambda r: (r["seed"], r["scenario"], r["variant"], r["policy"])
# streams_r3fix.json reruns frozen_E3_global (the first grid started it from the personal models) and adwin_full_fed_E4
# (the first grid skipped apply_tuned: delta 0.05 instead of the tuned 0.3); its runs replace those in streams_r3.json.
_FIX = {_key(r): r for r in json.load(open(ROOT / "results/realdisp/streams_r3fix.json"))["runs"]}
_OLD = json.load(open(ROOT / "results/realdisp/streams_r3.json"))["runs"]
# reproducibility check: frozen_E3b_personal was run by both grids and must match exactly
_rep = [abs(_FIX[_key(r)]["metrics"]["post_change_f1"] - r["metrics"]["post_change_f1"]) for r in _OLD
        if r["policy"] == "frozen_E3b_personal" and _key(r) in _FIX]
REPRO = (len(_rep), max(_rep) if _rep else float("nan"))
RUNS = [_FIX.get(_key(r), r) for r in _OLD]
ORDER = ["frozen_E3_global", "frozen_E3b_personal", "periodic_E3c_full_fed", "adwin_full_fed_E4", "ph_full_fed_E5",
         "ph_fedprox_E7a", "ph_adapter_fed", "ph_full_local", "ph_align", "ph_head_long", "typed_learned", "ph_mode_oracle",
         "oracle_align", "oracle_head_long"]
VARS = []
for r in RUNS:
    k = (r["scenario"], r["variant"])
    if k not in VARS:
        VARS.append(k)


def short(v):
    return v.replace("virtual_", "v-").replace("_partial", "")


def main():
    cell = defaultdict(list)
    for r in RUNS:
        cell[(r["scenario"], r["variant"], r["policy"])].append(r)
    out, L = {}, ["# REALDISP R3: stream grid on tuning seeds 1001-1003 (descriptive)", "",
                  "Mean post-change F1 of the 5 drifted clients over 3 seeds. 14 clients, 120 rounds, onset 30, 2 labelled windows/round.",
                  f"frozen_E3_global and adwin_full_fed_E4 come from the corrected rerun (streams_r3fix); reproducibility check on "
                  f"frozen_E3b_personal: {REPRO[0]} streams, max |difference| {REPRO[1]:.2e}.", ""]
    hdr = "| system | " + " | ".join(f"{s} {short(v)}" for s, v in VARS) + " | injected mean | clean F1 | uplink kB |"
    L += [hdr, "|" + "---|" * (len(VARS) + 4)]
    for p in ORDER:
        row, inj, clean, up = [], [], [], []
        for s, v in VARS:
            rs = cell.get((s, v, p), [])
            if not rs:
                row.append("-"); continue
            m = float(np.mean([r["metrics"]["post_change_f1"] for r in rs]))
            out[f"{s}:{v}:{p}"] = dict(post=m, clean=float(np.mean([r["metrics"]["clean_clients_post_f1"] for r in rs])),
                                       worst=float(np.mean([r["metrics"]["worst_client_post_f1"] for r in rs])),
                                       up_kB=float(np.mean([r["metrics"]["uplink_bytes"] for r in rs])) / 1e3,
                                       per_seed=[r["metrics"]["post_change_f1"] for r in rs])
            row.append(f"{m:.3f}")
            if s != "N1":
                inj.append(m)
            clean += [r["metrics"]["clean_clients_post_f1"] for r in rs]
            up += [r["metrics"]["uplink_bytes"] / 1e3 for r in rs]
        L.append(f"| {p} | " + " | ".join(row) + f" | {np.mean(inj):.3f} | {np.mean(clean):.3f} | {np.mean(up):.0f} |")

    # N1 per-seed detail for the main systems
    L += ["", "## N1 natural displacement, per seed (post-change F1)", "", "| system | 1001 | 1002 | 1003 | worst client |", "|---|---|---|---|---|"]
    for p in ORDER:
        k = f"N1:natural_self:{p}"
        if k in out:
            L.append(f"| {p} | " + " | ".join(f"{x:.3f}" for x in out[k]["per_seed"]) + f" | {out[k]['worst']:.3f} |")

    # typer
    L += ["", "## Type classifier (transferred from PAMAP2)", "", "| scenario | variant | true mode | calls | said virtual | accuracy |", "|---|---|---|---|---|---|"]
    typ = {}
    for s, v in VARS:
        rs = cell.get((s, v, "typed_learned"), [])
        calls = [(e[2], r["true_mode"].get(str(e[0]))) for r in rs for e in r["typer_log"] if str(e[0]) in r["true_mode"] and e[2]]
        if not calls:
            continue
        tm = calls[0][1]
        nv = sum(c == "virtual" for c, _ in calls)
        acc = float(np.mean([c == t for c, t in calls])) if tm != "natural" else float("nan")
        typ[f"{s}:{v}"] = dict(true=tm, calls=len(calls), virtual=nv, acc=acc)
        L.append(f"| {s} | {short(v)} | {tm} | {len(calls)} | {nv} | " + ("n/a" if tm == "natural" else f"{acc:.2f}") + " |")
    inj_calls = [(e[2], r["true_mode"].get(str(e[0]))) for r in RUNS if r["policy"] == "typed_learned" and r["scenario"] != "N1"
                 for e in r["typer_log"] if str(e[0]) in r["true_mode"] and e[2]]
    for mode in ("virtual", "real"):
        cs = [c for c, t in inj_calls if t == mode]
        L.append(f"\nRecall on injected {mode}: {np.mean([c == mode for c in cs]):.2f} ({len(cs)} calls).")
    (ROOT / "results/realdisp/r3_summary.md").write_text("\n".join(L) + "\n")
    json.dump({"cells": out, "typer": typ}, open(ROOT / "results/realdisp/r3_summary.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
