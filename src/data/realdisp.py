"""REALDISP (Banos et al., UbiComp 2012) raw-file access.

Layout (dataset manual, 27 Mar 2014): 50 Hz; 120 tab-separated columns per row:
  col 0 timestamp seconds, col 1 microseconds, cols 2..118 = 9 sensors x 13 modalities, col 119 activity label (0 = none).
Sensor order: RLA RUA BACK LUA LLA RC RT LT LC. Modality order per sensor:
  ACC X Y Z, GYR X Y Z, MAG X Y Z, QUAT 1..4.
Scenarios: ideal (instructor placement), self (subject re-places 3 sensors), mutual<k> (k = 4..7 sensors displaced).

Parsing the ~150 MB text files is slow, so each file is converted once to a float32 .npy cache next to the raw data.
"""
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

SENSORS = ("RLA", "RUA", "BACK", "LUA", "LLA", "RC", "RT", "LT", "LC")
MODALITIES = ("ACC_X", "ACC_Y", "ACC_Z", "GYR_X", "GYR_Y", "GYR_Z", "MAG_X", "MAG_Y", "MAG_Z", "Q1", "Q2", "Q3", "Q4")
N_COLS = 2 + 13 * len(SENSORS) + 1
FS = 50.0
FILE_RE = re.compile(r"subject(\d+)_(ideal|self|mutual(\d))\.log$")
DEFAULT_RAW = Path(__file__).resolve().parents[3] / "datasets" / "realdisp" / "raw"


def col(sensor: str, modality: str) -> int:
    """Column index (0-based, in the raw file) of one sensor modality."""
    return 2 + 13 * SENSORS.index(sensor) + MODALITIES.index(modality)


def acc_cols(sensors) -> List[int]:
    return [col(s, m) for s in sensors for m in ("ACC_X", "ACC_Y", "ACC_Z")]


def list_files(raw: Path = DEFAULT_RAW) -> List[Tuple[int, str, Path]]:
    """[(subject, scenario, path)] sorted by subject then scenario."""
    out = []
    for p in Path(raw).glob("*.log"):
        m = FILE_RE.search(p.name)
        if m:
            out.append((int(m.group(1)), m.group(2), p))
    return sorted(out, key=lambda t: (t[0], t[1]))


def load(path: Path) -> np.ndarray:
    """Full (n, 120) float array of one log file, cached as .npy (float64 for the timestamp columns' sake)."""
    path = Path(path)
    cache = path.with_suffix(".npy")
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    import pandas as pd
    arr = pd.read_csv(path, sep="\t", header=None, dtype=np.float64, engine="c").to_numpy()
    if arr.shape[1] != N_COLS:
        raise ValueError(f"{path.name}: {arr.shape[1]} columns, expected {N_COLS}")
    np.save(cache, arr)
    return arr


def time_s(arr: np.ndarray) -> np.ndarray:
    return arr[:, 0] + arr[:, 1] * 1e-6


def labels(arr: np.ndarray) -> np.ndarray:
    return arr[:, -1].astype(int)


def runs(lab: np.ndarray) -> List[Tuple[int, int, int]]:
    """Contiguous label runs [(label, start, end)] (end exclusive), label 0 included."""
    change = np.r_[True, lab[1:] != lab[:-1]]
    st = np.flatnonzero(change)
    en = np.r_[st[1:], len(lab)]
    return [(int(lab[s]), int(s), int(e)) for s, e in zip(st, en)]


SENSORS_USED = ("BACK", "RLA", "RC")          # D-R2: PAMAP2 analogue of chest, hand, ankle
ACTIVITIES_USED = tuple(a for a in range(1, 34) if a not in (4, 8, 24, 26, 27))   # D-R4: 28 classes
CLIENTS = (1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 14, 15, 16, 17)                        # D-R1


def load_bouts(subject: int, scenario: str = "ideal", sensors=SENSORS_USED, activities=ACTIVITIES_USED,
               raw: Path = DEFAULT_RAW, stats: dict = None):
    """Usable bouts (contiguous runs of one activity label) of one subject/scenario, accelerometer of `sensors` in m/s^2.
    Returns PAMAP2-compatible `Bout` objects. Label 0 (transitions) is skipped."""
    from .pamap2 import Bout
    stats = stats if stats is not None else {}
    arr = load(Path(raw) / f"subject{subject}_{scenario}.log")
    lab = labels(arr)
    x = np.asarray(arr[:, acc_cols(sensors)], dtype=np.float32)
    stats.update(rows=int(len(arr)), transient_rows=int((lab == 0).sum()), n_gaps=0, dropped_nan=0, dropped_activity=0)
    bouts = []
    for a, s, e in runs(lab):
        if a == 0:
            continue
        if a not in activities:
            stats["dropped_activity"] += e - s
            continue
        seg = x[s:e]
        if np.isnan(seg).any() or (np.abs(seg).sum(1) == 0).any():
            stats["dropped_nan"] += e - s
            continue
        bouts.append(Bout(subject, int(a), seg, int(s), 0.0))
    return bouts


def summary_by_activity(lab: np.ndarray) -> Dict[int, float]:
    """Seconds of data per activity label (0 = unlabelled)."""
    u, c = np.unique(lab, return_counts=True)
    return {int(a): float(n / FS) for a, n in zip(u, c)}
