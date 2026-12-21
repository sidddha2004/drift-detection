"""Natural drift (REALDISP step R2, decision D-R6): a client's stream switches from its ideal recording to its
self-placement recording at a known round. Nothing is synthesised; the onset is the file boundary.

Pools of a drifting client after the onset come from the SELF recording only (normalised with the client's frozen ideal
train statistics, as a deployed device would): its windows are cut into contiguous blocks of `block` windows (per
activity run), and blocks alternate between an arrival pool (labelled windows that arrive, about `per_round` per round)
and an evaluation pool (held out; the primary endpoint is measured on it). Before the onset, and for clean clients
throughout, everything is identical to the PAMAP2 streams (ClientStream with no events).
"""
from typing import Dict, List

import numpy as np

from src.data import ClientData
from src.data import realdisp as rd
from src.data.federation import window_starts

from .schedule import DriftEvent
from .stream import ClientStream, split_val_blocks

MODE = "natural"


def other_session_windows(client: ClientData, scenario: str, dc) -> tuple:
    """All windows of one subject's other recording (self / mutual<k>), labelled with the global class indices of the
    ideal federation, normalised with the client's frozen ideal statistics."""
    label_map = {a: i for i, a in enumerate(sorted(dc.activities))}
    xs, ys = [], []
    for b in rd.load_bouts(client.client_id, scenario, activities=dc.activities):
        t = dc.trim_samples
        d = b.data[t:len(b.data) - t]
        st = window_starts(len(d), dc.window, dc.stride)
        if len(st):
            xs.append(np.stack([d[s:s + dc.window] for s in st]))
            ys.append(np.full(len(st), label_map[b.activity], dtype=np.int64))
    return ((np.concatenate(xs) - client.mean) / client.std).astype(np.float32), np.concatenate(ys)


def natural_manifest(client_ids, seed: int, n_rounds: int = 120, onset: int = 30, n_drift: int = 5,
                     scenario: str = "self", drifted=None) -> Dict:
    """Which clients switch to their `scenario` recording at round `onset` (drawn from the seed, unless `drifted` fixes
    them: used for the mutual recordings, which exist for subjects 2, 5 and 15 only)."""
    if drifted is None:
        rng = np.random.default_rng((seed, 11))
        drifted = rng.choice(sorted(client_ids), size=n_drift, replace=False)
    drifted = sorted(int(c) for c in drifted)
    return {"scenario": "N1", "variant": f"natural_{scenario}", "seed": int(seed), "n_rounds": n_rounds, "onset": onset,
            "source": scenario, "clients": sorted(int(c) for c in client_ids), "drifted_clients": drifted}


def natural_events(manifest: Dict) -> Dict[int, List[DriftEvent]]:
    ev = {c: [] for c in manifest["clients"]}
    for c in manifest["drifted_clients"]:
        ev[c] = [DriftEvent(client=c, event_id=0, profile="sudden", mode=MODE, transform=manifest["source"],
                            channels=tuple(range(9)), magnitude=0.0, start=manifest["onset"])]
    return ev


class NaturalClientStream(ClientStream):
    def __init__(self, client: ClientData, events, n_rounds: int, seed: int, other: tuple = None, per_round: int = 2,
                 block: int = 16, passes: int = 1, other_block: int = 4):
        super().__init__(client, events, n_rounds, seed, per_round=per_round, block=block, passes=passes)
        self.ox = self.oy = None
        if events:
            ox, oy = other
            rng = np.random.default_rng((seed, 37, client.client_id))
            eval_idx, arr_blocks = split_val_blocks(oy, other_block, rng)
            self.ox, self.oy = ox, oy
            self.o_eval = eval_idx
            self.o_order = np.concatenate([arr_blocks[i] for i in rng.permutation(len(arr_blocks))])
            self.onset = events[0].start

    def _transform(self, x, y, r, pool):            # natural drift: nothing is synthesised
        return x.copy(), y.copy()

    def arrival_batch(self, r: int):
        if self.ox is None or r < self.onset:
            return super().arrival_batch(r)
        k = r - self.onset
        idx = self.o_order[(np.arange(self.per_round) + k * self.per_round) % len(self.o_order)]
        return self.ox[idx].copy(), self.oy[idx].copy()

    def eval_batch(self, r: int):
        if self.ox is None or r < self.onset:
            return super().eval_batch(r)
        return self.ox[self.o_eval].copy(), self.oy[self.o_eval].copy()
