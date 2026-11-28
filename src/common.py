"""Společné utility: konfigurace, stupně CD, ukládání JSON/modelů."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
GRADES = ["0", "I", "II", "IIIa", "IIIb", "IVa", "IVb", "V"]
G2I = {g: i for i, g in enumerate(GRADES)}


def load_config(path: str | Path | None = None) -> dict:
    p = Path(path) if path else ROOT / "config.yaml"
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    for k, v in cfg["paths"].items():                     # relativní cesty vůči kořeni projektu
        cfg["paths"][k] = str((ROOT / v) if not Path(v).is_absolute() else Path(v))
    return cfg


def steps(a: str, b: str) -> int:
    """Vzdálenost dvou stupňů na pořadové škále (IIIa vs IIIb = 1, 0 vs V = 7)."""
    return abs(G2I[a] - G2I[b])


def proba_full(classes, proba: np.ndarray) -> np.ndarray:
    """Pravděpodobnosti modelu (jen pro třídy viděné v tréninku) -> 8 sloupců v pořadí GRADES."""
    out = np.zeros((proba.shape[0], len(GRADES)))
    for j, c in enumerate(classes):
        out[:, int(c)] = proba[:, j]
    s = out.sum(1, keepdims=True)
    s[s == 0] = 1
    return out / s


def write_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=_np_default), encoding="utf-8")


def read_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_pickle(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def load_pickle(path: str | Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
