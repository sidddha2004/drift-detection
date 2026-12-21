"""REALDISP R5 analysis (registered in docs/decisions.md, 2026-12-17). Descriptive only: means and seed-level 95% bootstrap
CIs (10,000 resamples), no p-values.

R5.1 / R5.4 detector tables come from realdisp_r5_detector.py (r5_detector.md) and are linked, not recomputed here.
R5.2 oracle trigger on N1: streams_r5orc.json vs ph_align / ph_head_long / no adaptation from streams_r4a_*.json.
R5.3 mutual displacement N2: streams_r5mut_*.json, per k and per subject.
R5.4 re-tuned PH (0.02/4): streams_r5ph_*.json vs the same policies with the PAMAP2 PH in streams_r4a_*.json.
Also reported (not in the registration, labelled as such): F1 over the last 30 rounds of each drifted client, which shows
the level a repair settles at once detection delay no longer matters.
Writes results/realdisp/r5_analysis.md|json.
"""
import glob
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/realdisp"
EVAL_SEEDS = [42, 123, 999, 2024, 7, 11, 13, 17, 19, 23]
ONSET, HORIZON = 30, 20
NAMES = {"frozen_E3b_personal": "No adaptation", "ph_fedprox_E7a": "PH + FedProx", "ph_align": "PH + align",
         "ph_head_long": "PH + head", "typed_learned": "TLA", "oracle_align": "Oracle trigger + align",
         "oracle_head_long": "Oracle trigger + head"}
INJ = [("S1", "virtual_gain_partial"), ("S1", "virtual_offset_partial"), ("S1", "virtual_rotation_partial"), ("S1", "real_partial"),
       ("S2", "virtual_rotation_partial"), ("S2", "real_partial"), ("S3", "virtual_rotation_partial"), ("S3", "real_partial")]


def load(pattern):
    runs = []
    for f in sorted(glob.glob(str(OUT / pattern))):
        runs += json.load(open(f))["runs"]
    return runs


def boot(x, n=10_000, seed=0):
    x = np.asarray(x, float)
    m = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def pick(runs, policy, scn, variant=None):
    d = {r["seed"]: r for r in runs if r["policy"] == policy and r["scenario"] == scn and (variant is None or r["variant"] == variant)}
    missing = [s for s in EVAL_SEEDS if s not in d]
    assert not missing, f"{policy} {scn} {variant}: missing seeds {missing}"
    return [d[s] for s in EVAL_SEEDS]


def drifted_f1(r, sl):
    f1 = np.array(r["f1"])
    return {c: float(f1[r["clients"].index(c), sl].mean()) for c in r["drifted"]}


def last30(r):
    return float(np.mean(list(drifted_f1(r, slice(-30, None)).values())))


def detect(r):
    """First alarm of each drifted client after the onset; recall within HORIZON rounds."""
    hits = []
    for c in r["drifted"]:
        after = [a[1] - ONSET for a in r["alarms"] if a[0] == c and a[1] >= ONSET]
        hits.append(bool(after) and min(after) <= HORIZON)
    return hits


def fmt(m, ci):
    return f"{m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def main():
    A = load("streams_r4a_*.json")
    res = {}
    L = ["# REALDISP R5 results (descriptive; registered 2026-12-17 in docs/decisions.md)", "",
         "Unit = one value per evaluation seed (10 seeds); differences with seed-level 95% bootstrap CIs; no p-values.",
         "Detector tables (R5.1 transferred PH and R5.4 re-tuned PH, no adaptation): `r5_detector.md`.", ""]

    # R5.2 ---------------------------------------------------------------------------------------------------------
    O = load("streams_r5orc.json")
    sysA = {p: pick(A, p, "N1") for p in ["frozen_E3b_personal", "ph_align", "ph_head_long", "typed_learned"]}
    sysO = {p: pick(O, p, "N1") for p in ["oracle_align", "oracle_head_long"]}
    allS = {**sysA, **sysO}
    L += ["## R5.2 Oracle trigger on natural displacement N1 (does the late alarm or the repair limit recovery?)", "",
          f"Pre-drift F1 of the displaced clients: {np.mean([r['metrics']['pre_drift_f1'] for r in sysA['frozen_E3b_personal']]):.3f}.", "",
          "| system | post-change F1 | last 30 rounds (not registered) | worst displaced client |", "|---|---|---|---|"]
    r52 = {}
    for p, rs in allS.items():
        post = [r["metrics"]["post_change_f1"] for r in rs]
        l30 = [last30(r) for r in rs]
        worst = np.mean([min(drifted_f1(r, slice(ONSET, None)).values()) for r in rs])
        r52[p] = dict(post=float(np.mean(post)), last30=float(np.mean(l30)), worst=float(worst))
        L.append(f"| {NAMES[p]} | {np.mean(post):.3f} | {np.mean(l30):.3f} | {worst:.3f} |")
    L += ["", "| difference | post-change F1 [95% CI] | last 30 rounds [95% CI] |", "|---|---|---|"]
    for a, b in [("oracle_align", "ph_align"), ("oracle_head_long", "ph_head_long"), ("oracle_head_long", "oracle_align")]:
        dp = np.array([x["metrics"]["post_change_f1"] - y["metrics"]["post_change_f1"] for x, y in zip(allS[a], allS[b])])
        dl = np.array([last30(x) - last30(y) for x, y in zip(allS[a], allS[b])])
        r52[f"{a}-{b}"] = dict(post=[float(dp.mean()), *boot(dp)], last30=[float(dl.mean()), *boot(dl)])
        L.append(f"| {NAMES[a]} - {NAMES[b]} | {fmt(dp.mean(), boot(dp))} | {fmt(dl.mean(), boot(dl))} |")
    res["R5.2"] = r52

    # R5.3 ---------------------------------------------------------------------------------------------------------
    M = load("streams_r5mut_*.json")
    pols = ["frozen_E3b_personal", "ph_fedprox_E7a", "ph_align", "ph_head_long", "typed_learned", "oracle_align", "oracle_head_long"]
    ks = ["mutual4", "mutual5", "mutual6", "mutual7"]
    L += ["", "## R5.3 Mutual displacement N2 (clients 2, 5, 15 switch to mutual<k> at round 30; descriptive)", "",
          "Post-change macro-F1 of the displaced clients, mean over 10 seeds (pre-drift F1 in the first row).", "",
          "| system | " + " | ".join(ks) + " | mean | uplink kB |", "|---|" + "---|" * (len(ks) + 2)]
    r53 = {"post": {}, "per_subject": {}, "detector_recall": {}, "typer_virtual_share": {}}
    pre = [np.mean([r["metrics"]["pre_drift_f1"] for r in pick(M, "frozen_E3b_personal", "N2", k)]) for k in ks]
    L.append("| (pre-drift) | " + " | ".join(f"{x:.3f}" for x in pre) + f" | {np.mean(pre):.3f} | |")
    for p in pols:
        vals = [np.mean([r["metrics"]["post_change_f1"] for r in pick(M, p, "N2", k)]) for k in ks]
        up = np.mean([r["metrics"]["uplink_bytes"] for k in ks for r in pick(M, p, "N2", k)]) / 1e3
        r53["post"][p] = dict(zip(ks, map(float, vals)))
        L.append(f"| {NAMES[p]} | " + " | ".join(f"{v:.3f}" for v in vals) + f" | {np.mean(vals):.3f} | {up:.0f} |")
    L += ["", "| difference (mean over k, per seed) | post-change F1 [95% CI] |", "|---|---|"]
    for a, b in [("typed_learned", "frozen_E3b_personal"), ("typed_learned", "ph_fedprox_E7a"), ("typed_learned", "ph_head_long"),
                 ("ph_head_long", "ph_align"), ("oracle_head_long", "ph_head_long"), ("oracle_align", "ph_align")]:
        d = np.array([np.mean([pick(M, a, "N2", k)[i]["metrics"]["post_change_f1"] - pick(M, b, "N2", k)[i]["metrics"]["post_change_f1"]
                               for k in ks]) for i in range(len(EVAL_SEEDS))])
        r53[f"{a}-{b}"] = [float(d.mean()), *boot(d)]
        L.append(f"| {NAMES[a]} - {NAMES[b]} | {fmt(d.mean(), boot(d))} |")
    L += ["", "Per subject (post-change F1, mean over seeds; '-' = no such recording):", "",
          "| system | subject | " + " | ".join(ks) + " |", "|---|---|" + "---|" * len(ks)]
    for p in ["frozen_E3b_personal", "ph_align", "ph_head_long", "typed_learned"]:
        for c in [2, 5, 15]:
            cells = []
            for k in ks:
                v = [drifted_f1(r, slice(ONSET, None)).get(c) for r in pick(M, p, "N2", k)]
                cells.append("-" if v[0] is None else f"{np.mean(v):.3f}")
                if v[0] is not None:
                    r53["per_subject"].setdefault(p, {})[f"{c}:{k}"] = float(np.mean(v))
            L.append(f"| {NAMES[p]} | {c} | " + " | ".join(cells) + " |")
    for p in ["ph_head_long", "typed_learned"]:
        h = [x for k in ks for r in pick(M, p, "N2", k) for x in detect(r)]
        r53["detector_recall"][p] = float(np.mean(h))
    tl = [e[2] for k in ks for r in pick(M, "typed_learned", "N2", k) for e in r["typer_log"] if e[2]]
    r53["typer_virtual_share"] = float(np.mean([m == "virtual" for m in tl])) if tl else float("nan")
    L += ["", f"PH (PAMAP2 0.05/8) recall within {HORIZON} rounds on N2, from the PH + head runs: {r53['detector_recall']['ph_head_long']:.2f}. "
          f"Typer A chose 'virtual' (input alignment) in {100 * r53['typer_virtual_share']:.0f}% of {len(tl)} calls."]
    res["R5.3"] = r53

    # R5.4 ---------------------------------------------------------------------------------------------------------
    P = load("streams_r5ph_*.json")
    assert all(r["ph"] == [0.02, 4.0] for r in P), "R5.4 runs must use PH 0.02/4"
    L += ["", "## R5.4 Page-Hinkley re-tuned on REALDISP (0.02/4) vs transferred PAMAP2 setting (0.05/8)", "",
          "Post-change F1 of drifted clients; difference = re-tuned - transferred, per seed. Clean-client F1 and alarms per stream also shown.", "",
          "| setting | system | PAMAP2 PH | re-tuned PH | difference [95% CI] | clean F1 (PAMAP2 / re-tuned) | alarms per stream (PAMAP2 / re-tuned) |",
          "|---|---|---|---|---|---|---|"]
    r54 = {}
    for scn, v in [("N1", "natural_self")] + INJ:
        for p in ["ph_align", "ph_head_long", "typed_learned"]:
            a, b = pick(A, p, scn, v), pick(P, p, scn, v)
            d = np.array([y["metrics"]["post_change_f1"] - x["metrics"]["post_change_f1"] for x, y in zip(a, b)])
            ca, cb = (np.mean([r["metrics"]["clean_clients_post_f1"] for r in rs]) for rs in (a, b))
            na, nb = (np.mean([r["metrics"]["alarms"] for r in rs]) for rs in (a, b))
            ma, mb = (np.mean([r["metrics"]["post_change_f1"] for r in rs]) for rs in (a, b))
            r54[f"{scn}:{v}:{p}"] = dict(pamap2=float(ma), retuned=float(mb), diff=[float(d.mean()), *boot(d)],
                                        clean=[float(ca), float(cb)], alarms=[float(na), float(nb)])
            L.append(f"| {scn} {v} | {NAMES[p]} | {ma:.3f} | {mb:.3f} | {fmt(d.mean(), boot(d))} | {ca:.3f} / {cb:.3f} | {na:.1f} / {nb:.1f} |")
    L += ["", "Injected mean (8 variants):", "", "| system | PAMAP2 PH | re-tuned PH | difference [95% CI] |", "|---|---|---|---|"]
    for p in ["ph_align", "ph_head_long", "typed_learned"]:
        d = np.array([np.mean([pick(P, p, s, v)[i]["metrics"]["post_change_f1"] - pick(A, p, s, v)[i]["metrics"]["post_change_f1"]
                               for s, v in INJ]) for i in range(len(EVAL_SEEDS))])
        ma = np.mean([r54[f"{s}:{v}:{p}"]["pamap2"] for s, v in INJ]); mb = np.mean([r54[f"{s}:{v}:{p}"]["retuned"] for s, v in INJ])
        r54[f"injected_mean:{p}"] = dict(pamap2=float(ma), retuned=float(mb), diff=[float(d.mean()), *boot(d)])
        L.append(f"| {NAMES[p]} | {ma:.3f} | {mb:.3f} | {fmt(d.mean(), boot(d))} |")
    res["R5.4"] = r54

    json.dump(res, open(OUT / "r5_analysis.json", "w"), indent=1)
    (OUT / "r5_analysis.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
