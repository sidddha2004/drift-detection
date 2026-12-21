"""REALDISP step R2 pre-check: is natural (self-placement) drift strong enough to study?

For each tuning seed: pretrain the deployment models exactly as for the PAMAP2 streams (FedAvg on ideal train pools,
then local fine-tuning = E3b; checkpoints chosen on the clean ideal val pool), then score each client's personalised
model on (a) its ideal test split (same session) and (b) ALL windows of its self-placement recording (other session),
normalised with the client's frozen ideal train statistics. Mutual-displacement files (subjects 2, 5, 15) are scored too
(descriptive). The macro-F1 drop is related to how far the three used sensors moved (R0 audit angles).
Control: clients none of whose three used sensors moved (> 20 deg) show the drop caused by the session change alone.
Writes results/realdisp/r2_precheck.md|json; caches models in results/raw/realdisp/pretrained_seed<seed>.pt.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import DataConfig, build_federation  # noqa: E402
from src.data import realdisp as rd  # noqa: E402
from src.data.federation import window_starts  # noqa: E402
from src.fl.engine import DEVICE, TrainConfig, evaluate, make_model, to_tensors  # noqa: E402
from src.fl.streaming import pretrain_federation  # noqa: E402
from src.utils.io import load_config  # noqa: E402

OUT = ROOT / "results/realdisp"
CACHE = ROOT / "results/raw/realdisp"
MOVED_DEG = 20.0


def windows(subj, scenario, dc, label_map, mean, std):
    bouts = rd.load_bouts(subj, scenario, activities=dc.activities)
    xs, ys = [], []
    for b in bouts:
        t = dc.trim_samples
        d = b.data[t:len(b.data) - t]
        st = window_starts(len(d), dc.window, dc.stride)
        if len(st) == 0:
            continue
        xs.append(np.stack([d[s:s + dc.window] for s in st]))
        ys.append(np.full(len(st), label_map[b.activity], dtype=np.int64))
    x = ((np.concatenate(xs) - mean) / std).astype(np.float32)
    return x, np.concatenate(ys)


def models(seed, clients, cal, n_classes, tc, with_global=False):
    path = CACHE / f"pretrained_seed{seed}.pt"
    if path.exists():
        blob = torch.load(path, map_location=DEVICE)
        pers = {}
        for c, st in blob["personal"].items():
            m = make_model(n_classes, 9, tc)
            m.load_state_dict(st)
            pers[int(c)] = m.eval()
        if with_global:
            g = make_model(n_classes, 9, tc)
            g.load_state_dict(blob["global"])
            return g.eval(), pers
        return pers
    glob, pers = pretrain_federation(clients, cal, n_classes, tc, seed)
    CACHE.mkdir(parents=True, exist_ok=True)
    torch.save({"global": glob.state_dict(), "personal": {c: m.state_dict() for c, m in pers.items()}}, path)
    return (glob, pers) if with_global else pers


def main():
    cfg = load_config(ROOT / "configs/realdisp_r1.yaml")
    dc, tc = DataConfig(**cfg["data"]), TrainConfig(**cfg["train"])
    clients, lm, _ = build_federation(dc)
    n_classes = len(lm)
    cal = {c: (cl.x["val"], cl.y["val"]) for c, cl in clients.items()}
    audit = json.loads((OUT / "r0_audit.json").read_text())
    ang = {(d["subject"], d["scenario"]): d["angle_median_deg"] for d in audit["displacement"]}
    files = {(s, scn) for s, scn, _ in rd.list_files()}
    empty = {(6, "self"), (13, "self"), (15, "mutual4")}

    data = {}
    for c, cl in clients.items():
        for scn in ["self", "mutual4", "mutual5", "mutual6", "mutual7"]:
            if (c, scn) in files and (c, scn) not in empty:
                data[(c, scn)] = to_tensors(*windows(c, scn, dc, lm, cl.mean, cl.std))
    rows = []
    for seed in cfg["seeds"]:
        pers = models(seed, clients, cal, n_classes, tc)
        for c, cl in clients.items():
            same = evaluate(pers[c], *to_tensors(cl.x["test"], cl.y["test"]), n_classes)["macro_f1"]
            for (cc, scn), (x, y) in data.items():
                if cc != c:
                    continue
                f1 = evaluate(pers[c], x, y, n_classes)["macro_f1"]
                a = ang.get((c, scn), {})
                moved = [s for s in rd.SENSORS_USED if a.get(s, 0) > MOVED_DEG]
                rows.append(dict(seed=seed, client=c, scenario=scn, ideal_test_f1=same, other_session_f1=f1, drop=same - f1,
                                 n_windows=int(len(y)), moved_used_sensors=moved,
                                 angles_used={s: a.get(s) for s in rd.SENSORS_USED}))
        print("seed", seed, "done", flush=True)
    json.dump(rows, open(OUT / "r2_precheck.json", "w"), indent=1)

    def agg(sel):
        per_c = {}
        for r in sel:
            per_c.setdefault(r["client"], []).append(r)
        return per_c

    L = ["# REALDISP R2 pre-check: E3b models on the other session", "",
         f"Tuning seeds {cfg['seeds']}; macro-F1 of each client's personalised model; mean over seeds. 'moved' = used sensors "
         f"(BACK, RLA, RC) whose R0 angle exceeds {MOVED_DEG:.0f} deg.", "",
         "| client | scenario | ideal test F1 | other-session F1 | drop | windows | moved used sensors | angles BACK/RLA/RC |",
         "|---|---|---|---|---|---|---|---|"]
    for scn in ["self", "mutual4", "mutual5", "mutual6", "mutual7"]:
        for c, rs in sorted(agg([r for r in rows if r["scenario"] == scn]).items()):
            m = lambda k: np.mean([r[k] for r in rs])
            a = rs[0]["angles_used"]
            L.append(f"| {c} | {scn} | {m('ideal_test_f1'):.3f} | {m('other_session_f1'):.3f} | {m('drop'):+.3f} | {rs[0]['n_windows']} | "
                     f"{', '.join(rs[0]['moved_used_sensors']) or '-'} | {a['BACK']}/{a['RLA']}/{a['RC']} |")
    self_rows = [r for r in rows if r["scenario"] == "self"]
    for name, sel in [("self, at least one used sensor moved", [r for r in self_rows if r["moved_used_sensors"]]),
                      ("self, no used sensor moved (session-change control)", [r for r in self_rows if not r["moved_used_sensors"]])]:
        pc = agg(sel)
        d = [np.mean([r["drop"] for r in rs]) for rs in pc.values()]
        L += ["", f"**{name}:** {len(pc)} clients, mean drop {np.mean(d):+.3f} (min {np.min(d):+.3f}, max {np.max(d):+.3f})"]
    (OUT / "r2_precheck.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
