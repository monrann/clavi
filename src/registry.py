"""
Registr zpracovaných pacientů (trvalé uložení mimo relaci prohlížeče).

data/registry/<pseudonym>.json  – jeden soubor na pacienta:
    pseudonym, processed_at, source (cesta k nahranému XML), system (stupeň, odhad, stav, důvody),
    result (celý výsledek analýzy bez surového textu dokumentů), doctor (poslední rozhodnutí lékaře),
    history (všechna rozhodnutí lékaře: potvrzení / změna stupně / úprava faktů)

Audit log data/corrections.jsonl zůstává (z něj se učí run_all.py); registr je přehled pro lékaře.
Na serveru v nemocnici se adresář nahradí databází (PostgreSQL) – rozhraní funkcí zůstane stejné.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path


def _dir(cfg: dict) -> Path:
    d = Path(cfg["paths"].get("registry", Path(cfg["paths"]["work"]).parent / "registry"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def _path(cfg: dict, pid: str) -> Path:
    return _dir(cfg) / f"{pid}.json"


def load(cfg: dict, pid: str) -> dict | None:
    p = _path(cfg, pid)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def save_result(cfg: dict, result: dict, source: str) -> dict:
    """Uloží (nebo přepíše) výsledek analýzy. Historie rozhodnutí lékaře se zachová."""
    old = load(cfg, result["pseudonym"]) or {}
    slim = {k: v for k, v in result.items() if k != "case" and not k.startswith("_")}
    entry = {
        "pseudonym": result["pseudonym"],
        "processed_at": _now(),
        "source": source,
        "system": {
            "grade": result["tree"]["grade"],
            "p_correct": result.get("confidence", {}).get("p_correct"),
            "level": result.get("confidence", {}).get("level"),
            "status": result["decision"]["status"],
            "reasons": result["decision"]["reasons"],
        },
        "result": slim,
        "doctor": old.get("doctor"),
        "history": old.get("history", []),
    }
    for k in ("clavi_rec", "clavi_case"):          # stav Modelu B se při opakovaném zpracování zachová
        if k in old:
            entry[k] = old[k]
    _path(cfg, result["pseudonym"]).write_text(json.dumps(entry, ensure_ascii=False, indent=1), encoding="utf-8")
    return entry


def record_decision(cfg: dict, pid: str, action: str, grade: str | None, user: str = "",
                    reason: str = "", note: str = "", overrides: dict | None = None) -> None:
    """action: confirmed | changed | facts_edited | undone"""
    e = load(cfg, pid)
    if e is None:
        return
    item = {"action": action, "grade": grade, "user": user, "timestamp": _now(),
            "reason": reason, "note": note, "overrides": overrides or {}}
    e["history"].append(item)
    e["doctor"] = None if action == "undone" else item
    _path(cfg, pid).write_text(json.dumps(e, ensure_ascii=False, indent=1), encoding="utf-8")


def list_all(cfg: dict) -> list[dict]:
    out = []
    for p in sorted(_dir(cfg).glob("*.json")):
        if p.name.startswith("_"):
            continue
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return sorted(out, key=lambda e: e.get("processed_at", ""), reverse=True)


def delete(cfg: dict, pid: str) -> None:
    p = _path(cfg, pid)
    if p.exists():
        p.unlink()


def update(cfg: dict, pid: str, key: str, value) -> None:
    """Uloží jedno pole záznamu pacienta (např. stav rozhodnutí Clavi)."""
    e = load(cfg, pid)
    if e is None:
        return
    e[key] = value
    _path(cfg, pid).write_text(json.dumps(e, ensure_ascii=False, indent=1), encoding="utf-8")


def load_global(cfg: dict) -> dict:
    p = _dir(cfg) / "_global.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def save_global(cfg: dict, data: dict) -> None:
    (_dir(cfg) / "_global.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
