"""REALDISP R4 analysis, exactly as registered in docs/realdisp_r4_plan.md (hypotheses frozen at commit 09dd4c3).

A (confirmatory): results/realdisp/streams_r4a_*.json, PAMAP2 typer unchanged. Unit = one value per evaluation seed =
mean post-change macro-F1 of that seed's 5 displaced clients on N1.
  H1 TLA > no adaptation (one-sided Wilcoxon)   H2 TLA > PH+FedProx (one-sided)   H3 TLA vs PH+head (two-sided)
  Holm over H1-H3, alpha 0.05.   H4 clean-client F1: TLA - frozen + 0.01 > 0 (one-sided Wilcoxon, separate check).
  Effects: mean difference, 95% seed-level bootstrap CI (10,000 resamples).
Descriptive: injected S1-S3 per system, typer recall per true mode, typer choices on N1, worst displaced client.
B (additional, descriptive only): results/realdisp/streams_r4b_*.json, typer refit on REALDISP; bootstrap CIs, no p-values.
Writes results/realdisp/r4_analysis.md|json.
"""
import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/realdisp"
EVAL_SEEDS = [42, 123, 999, 2024, 7, 11, 13, 17, 19, 23]
NAMES = {"frozen_E3b_personal": "No adaptation", "ph_fedprox_E7a": "PH + FedProx", "ph_align": "PH + align",
         "ph_head_long": "PH + head", "typed_learned": "TLA", "ph_mode_oracle": "TLA, true type"}


def load(pattern):
    runs = []
    for f in sorted(glob.glob(str(OUT / pattern))):
        runs += json.load(open(f))["runs"]
    return runs


def per_seed(runs, policy, scn="N1", key="post_change_f1", variant=None):
    d = {r["seed"]: r["metrics"][key] for r in runs if r["policy"] == policy and r["scenario"] == scn
         and (variant is None or r["variant"] == variant)}
    return np.array([d[s] for s in EVAL_SEEDS])


def boot(diff, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    m = diff[rng.integers(0, len(diff), (n, len(diff)))].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[k])); adj[k] = run
    return adj


def main():
    A = load("streams_r4a_*.json")
    seeds = sorted({r["seed"] for r in A})
    assert seeds == sorted(EVAL_SEEDS), f"A incomplete: seeds {seeds}"
    tla = per_seed(A, "typed_learned")
    tests = [("H1", "TLA > No adaptation", "frozen_E3b_personal", "greater"),
             ("H2", "TLA > PH + FedProx", "ph_fedprox_E7a", "greater"),
             ("H3", "TLA vs PH + head", "ph_head_long", "two-sided")]
    res = {"A": {}, "B": {}}
    rows, ps = [], []
    for h, txt, other, alt in tests:
        o = per_seed(A, other)
        d = tla - o
        p = float(wilcoxon(tla, o, alternative=alt).pvalue)
        ps.append(p)
        rows.append(dict(h=h, txt=txt, tla=float(tla.mean()), other=float(o.mean()), diff=float(d.mean()), ci=boot(d), p=p,
                         wins=int((d > 0).sum())))
    for r, a in zip(rows, holm(np.array(ps))):
        r["p_holm"] = float(a); r["reject"] = bool(a < 0.05)
    c_t, c_f = per_seed(A, "typed_learned", key="clean_clients_post_f1"), per_seed(A, "frozen_E3b_personal", key="clean_clients_post_f1")
    d4 = c_t - c_f
    p4 = float(wilcoxon(d4 + 0.01, alternative="greater").pvalue) if np.any(d4 + 0.01 != 0) else 0.0
    res["A"] = {"tests": rows, "H4": dict(diff=float(d4.mean()), ci=boot(d4), p=p4, pass_=bool(p4 < 0.05)),
                "n1_per_seed": {p: per_seed(A, p).tolist() for p in NAMES if p != "ph_mode_oracle"}}

    L = ["# REALDISP R4 results (evaluation seeds; plan registered at commit 09dd4c3)", "",
         "## A — confirmatory (PAMAP2 type classifier unchanged)", "",
         "Natural sensor displacement N1, post-change macro-F1 of the displaced clients, mean of 10 evaluation seeds.", "",
         "| | hypothesis | TLA | other | difference [95% CI] | seeds TLA better | p | p (Holm) | result |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['h']} | {r['txt']} | {r['tla']:.3f} | {r['other']:.3f} | {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] | "
                 f"{r['wins']}/{len(tla)} | {r['p']:.4f} | {r['p_holm']:.4f} | {'supported' if r['reject'] else 'not supported'} |")
    h4 = res["A"]["H4"]
    L += ["", f"H4 (clean clients, non-inferiority margin 0.01): TLA − no adaptation = {h4['diff']:+.4f} "
              f"[{h4['ci'][0]:+.4f}, {h4['ci'][1]:+.4f}], p = {h4['p']:.4f} → {'non-inferior' if h4['pass_'] else 'not shown'}.", ""]

    L += ["### N1 all systems (descriptive)", "", "| system | mean | min seed | max seed | worst displaced client (mean) | uplink kB |", "|---|---|---|---|---|---|"]
    for p, n in NAMES.items():
        if p == "ph_mode_oracle":
            continue
        v = per_seed(A, p); w = per_seed(A, p, key="worst_client_post_f1"); u = per_seed(A, p, key="uplink_bytes") / 1e3
        L.append(f"| {n} | {v.mean():.3f} | {v.min():.3f} | {v.max():.3f} | {w.mean():.3f} | {u.mean():.0f} |")

    variants = []
    for r in A:
        k = (r["scenario"], r["variant"])
        if r["scenario"] != "N1" and k not in variants:
            variants.append(k)
    L += ["", "### Injected drift S1-S3 (descriptive)", "",
          "| system | " + " | ".join(f"{s} {v.replace('virtual_', 'v-').replace('_partial', '')}" for s, v in variants) + " | mean |",
          "|" + "---|" * (len(variants) + 2)]
    inj = {}
    for p, n in NAMES.items():
        vals = [per_seed(A, p, s, variant=v).mean() for s, v in variants]
        inj[p] = vals
        L.append(f"| {n} | " + " | ".join(f"{x:.3f}" for x in vals) + f" | {np.mean(vals):.3f} |")
    res["A"]["injected"] = {p: dict(zip([f"{s}:{v}" for s, v in variants], map(float, vals))) for p, vals in inj.items()}

    def typer_stats(runs):
        out = {}
        for mode in ("virtual", "real"):
            calls = [e[2] for r in runs if r["policy"] == "typed_learned" and r["scenario"] != "N1"
                     for e in r["typer_log"] if r["true_mode"].get(str(e[0])) == mode and e[2]]
            out[mode] = (float(np.mean([c == mode for c in calls])) if calls else float("nan"), len(calls))
        n1 = [e[2] for r in runs if r["policy"] == "typed_learned" and r["scenario"] == "N1"
              for e in r["typer_log"] if str(e[0]) in r["true_mode"] and e[2]]
        out["n1_virtual_share"] = (float(np.mean([c == "virtual" for c in n1])) if n1 else float("nan"), len(n1))
        return out
    ta = typer_stats(A)
    res["A"]["typer"] = ta
    L += ["", f"Typer A on injected drift: virtual recall {ta['virtual'][0]:.2f} ({ta['virtual'][1]} calls), "
              f"real recall {ta['real'][0]:.2f} ({ta['real'][1]} calls). On N1 it chose 'virtual' (input alignment) in "
              f"{ta['n1_virtual_share'][0]:.0%} of {ta['n1_virtual_share'][1]} calls."]

    B = load("streams_r4b_*.json")
    if B:
        assert sorted({r["seed"] for r in B}) == sorted(EVAL_SEEDS), "B incomplete"
        tb = typer_stats(B)
        L += ["", "## B — additional, descriptive (type classifier refitted on REALDISP tuning episodes)", "",
              "Same evaluation seeds and streams; only the type classifier differs. No p-values (not part of the registered tests).", "",
              "| setting | TLA-A | TLA-B | B − A [95% CI] | PH + head | B − head [95% CI] |", "|---|---|---|---|---|---|"]
        res["B"]["rows"] = []
        for s, v in [("N1", "natural_self")] + variants:
            a = per_seed(A, "typed_learned", s, variant=v); b = per_seed(B, "typed_learned", s, variant=v)
            hd = per_seed(A, "ph_head_long", s, variant=v)
            L.append(f"| {s} {v} | {a.mean():.3f} | {b.mean():.3f} | {(b - a).mean():+.3f} [{boot(b - a)[0]:+.3f}, {boot(b - a)[1]:+.3f}] | "
                     f"{hd.mean():.3f} | {(b - hd).mean():+.3f} [{boot(b - hd)[0]:+.3f}, {boot(b - hd)[1]:+.3f}] |")
            res["B"]["rows"].append(dict(setting=f"{s}:{v}", A=float(a.mean()), B=float(b.mean()), head=float(hd.mean())))
        ia = np.mean([per_seed(A, "typed_learned", s, variant=v) for s, v in variants], 0)
        ib = np.mean([per_seed(B, "typed_learned", s, variant=v) for s, v in variants], 0)
        ih = np.mean([per_seed(A, "ph_head_long", s, variant=v) for s, v in variants], 0)
        L.append(f"| injected mean | {ia.mean():.3f} | {ib.mean():.3f} | {(ib - ia).mean():+.3f} [{boot(ib - ia)[0]:+.3f}, {boot(ib - ia)[1]:+.3f}] | "
                 f"{ih.mean():.3f} | {(ib - ih).mean():+.3f} [{boot(ib - ih)[0]:+.3f}, {boot(ib - ih)[1]:+.3f}] |")
        res["B"]["typer"] = tb
        L += ["", f"Typer B on injected drift: virtual recall {tb['virtual'][0]:.2f} ({tb['virtual'][1]} calls), real recall "
                  f"{tb['real'][0]:.2f} ({tb['real'][1]} calls). On N1 it chose 'virtual' in {tb['n1_virtual_share'][0]:.0%} "
                  f"of {tb['n1_virtual_share'][1]} calls."]
    (OUT / "r4_analysis.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    json.dump(res, open(OUT / "r4_analysis.json", "w"), indent=1)
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
