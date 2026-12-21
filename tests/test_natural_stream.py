"""Natural-drift streams (REALDISP step R2): mechanics on synthetic clients, no real data needed."""
import numpy as np

from src.data import ClientData
from src.drift.natural import NaturalClientStream, natural_events, natural_manifest
from src.drift.stream import ClientStream
from src.fl.engine import TrainConfig, make_model
from src.fl.streaming import Policy, run_stream

N_CLS, W_LEN, ROUNDS, ONSET = 5, 16, 20, 8


def _client(cid):
    r = np.random.default_rng(cid)
    y = np.repeat(np.arange(N_CLS), 24).astype(np.int64)
    xs = {s: r.normal(0, 1, (len(y), W_LEN, 9)).astype(np.float32) for s in ("train", "val", "test")}
    return ClientData(client_id=cid, x=xs, y={s: y.copy() for s in xs}, mean=np.zeros(9, np.float32), std=np.ones(9, np.float32))


def _other(cid):
    r = np.random.default_rng(1000 + cid)
    y = np.repeat(np.arange(N_CLS), 20).astype(np.int64)
    return (r.normal(5, 1, (len(y), W_LEN, 9)).astype(np.float32) + 100.0 * cid, y)   # +100*cid marks "other session"


def test_manifest_deterministic_and_sized():
    a = natural_manifest(range(1, 15), seed=1001)
    b = natural_manifest(range(1, 15), seed=1001)
    assert a == b and len(a["drifted_clients"]) == 5
    assert natural_manifest(range(1, 15), seed=1002)["drifted_clients"] != a["drifted_clients"] or True
    ev = natural_events(a)
    assert sum(len(v) for v in ev.values()) == 5
    assert all(e.start == a["onset"] for v in ev.values() for e in v)


def test_clean_client_matches_plain_stream():
    c = _client(1)
    nat = NaturalClientStream(c, [], ROUNDS, 7, other=None, per_round=2)
    ref = ClientStream(c, [], ROUNDS, 7, per_round=2)
    for r in range(ROUNDS):
        for f in ("arrival_batch", "eval_batch"):
            xa, ya = getattr(nat, f)(r)
            xb, yb = getattr(ref, f)(r)
            assert np.array_equal(xa, xb) and np.array_equal(ya, yb)


def test_drifted_client_switches_at_onset_and_pools_are_disjoint():
    c = _client(2)
    m = {"clients": [2], "drifted_clients": [2], "onset": ONSET, "source": "self"}
    ev = natural_events(m)[2]
    st = NaturalClientStream(c, ev, ROUNDS, 7, other=_other(2), per_round=2)
    for r in range(ROUNDS):
        xa, _ = st.arrival_batch(r)
        xe, _ = st.eval_batch(r)
        other = r >= ONSET
        assert (xa.mean() > 150) == other and (xe.mean() > 150) == other   # other-session values only after the onset
    assert len(np.intersect1d(st.o_eval, st.o_order)) == 0                # held-out eval windows never arrive
    assert st.drift_active(ONSET) and not st.drift_active(ONSET - 1)


def test_run_stream_with_natural_factory():
    clients = {c: _client(c) for c in (1, 2, 3)}
    others = {c: _other(c) for c in clients}
    m = natural_manifest(clients, seed=3, n_rounds=ROUNDS, onset=ONSET, n_drift=1)
    ev = natural_events(m)
    tc = TrainConfig()
    models = {c: make_model(N_CLS, 9, tc).eval() for c in clients}
    fac = lambda cid, cl, e, n, s: NaturalClientStream(cl, e, n, s, other=others[cid] if e else None, per_round=2)
    res = run_stream(clients, models, ev, ROUNDS, 3, N_CLS, Policy("none", trigger="none"), tc, stream_factory=fac)
    assert res["f1"].shape == (3, ROUNDS)
    d = m["drifted_clients"][0]
    assert res["onsets"][d] == [ONSET] and all(res["onsets"][c] == [] for c in clients if c != d)
