"""
Analýza JEDNOHO pacienta (pro web: nahraj soubor -> Zpracovat -> výsledek).

Stejné kroky jako run_all.py, ale pro jeden XML soubor a s mezivýsledky každého kroku:
  1 preprocessing   XML -> časová osa
  2 fakty           regex (+ volitelně LLM) -> fakty s citacemi
  3 strom CD        stupeň + cesta + příznaky nejistoty
  4 druhé názory    natrénované modely (pokud existují ve složce models/)
  5 rozhodnutí      modul shody -> auto / review

Parametry, které může měnit lékař (options):
  window_end_day        do kterého dne po operaci se komplikace hodnotí (None = do propuštění)
  use_discharge_summary zda brát v úvahu závěrečnou zprávu (False = jen průběžná dokumentace)
"""
from __future__ import annotations

import copy
import csv
import time
from pathlib import Path

import numpy as np

from common import GRADES, load_pickle
from preprocess import load_case, compressed_timeline
from facts import extract_facts, facts_to_json, facts_from_json
from cd_tree import evaluate as tree_evaluate
import features as F
from agreement import decide
import confidence as CONF  # noqa: E402

_MODEL_CACHE: dict = {}


def load_models(cfg: dict) -> dict:
    mdir = Path(cfg["paths"]["models"])
    key = (str(mdir), max([p.stat().st_mtime for p in mdir.glob("*.pkl")] + [0]) if mdir.exists() else 0)
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    m = {}
    for n in ("sentence_clf", "knn", "conformal", "decision_tree", "ordinal_logistic",
              "random_forest", "lightgbm", "text_model", "confidence"):
        p = mdir / f"{n}.pkl"
        if p.exists():
            try:
                m[n] = load_pickle(p)
            except Exception:
                pass
    _MODEL_CACHE.clear()
    _MODEL_CACHE[key] = m
    return m


def lookup_label(cfg: dict, pid: str) -> dict | None:
    p = Path(cfg["paths"]["labels"])
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if r["pseudonym"] == pid:
                return {"grade": r["grade"], "raw": r.get("dindo_clavien_raw"),
                        "sex": r.get("_sex"), "age": r.get("_age_at_op")}
    return None


def _apply_options(case: dict, options: dict) -> dict:
    c = copy.deepcopy(case)
    end = options.get("window_end_day")
    if end is None:
        end = case.get("discharge_day")
    keep = []
    for d in c["documents"]:
        if d["phase"] in ("pre_op", "index_op"):
            keep.append(d)
            continue
        if end is not None and d["day"] is not None and d["day"] > end:
            continue
        if not options.get("use_discharge_summary", True) and d["doc_type"] == "INP.ZaverecnaZprava":
            continue
        keep.append(d)
    c["documents"] = keep
    return c


def preprocessing_stats(case: dict, raw_size: int) -> dict:
    docs = case["documents"]
    lines = [l for d in docs for l in d["lines"]]
    info = [l for l in lines if not l["boilerplate"]]
    phases = {}
    for d in docs:
        phases[d["phase"]] = phases.get(d["phase"], 0) + 1
    types = {}
    for d in docs:
        types[d["doc_type"]] = types.get(d["doc_type"], 0) + 1
    return {"raw_bytes": raw_size, "timeline_bytes": len(compressed_timeline(case).encode("utf-8")),
            "n_documents": len(docs), "n_lines": len(lines), "n_informative": len(info),
            "phases": phases, "doc_types": types}


def analyze(xml_path: str | Path, cfg: dict, overrides: dict | None = None, options: dict | None = None) -> dict:
    options = options or {}
    t = {}
    t0 = time.perf_counter()
    case_full = load_case(Path(xml_path))
    t["1_preprocessing"] = time.perf_counter() - t0
    case = _apply_options(case_full, options)

    t0 = time.perf_counter()
    facts = extract_facts(case)
    t["2_fakty"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    tree_orig = tree_evaluate(facts).to_json()
    tree = tree_evaluate(facts, overrides or {}).to_json()
    t["3_strom"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    F.configure(cfg)
    models = load_models(cfg)
    probs, opinions, neigh, cset, cands = {}, {}, [], None, []
    if models:
        x = np.array([F.case_features(facts_to_json(facts), case)])
        text = F.postop_text(case)
        from case_models import predict_full
        for n in ("decision_tree", "ordinal_logistic", "random_forest", "lightgbm"):
            if n in models:
                try:
                    probs[n] = predict_full(models[n], x)[0]
                except Exception:
                    pass        # model natrénovaný na jiné sadě příznaků -> přeskočit
        if "text_model" in models:
            probs["text_model"] = predict_full(models["text_model"], [text])[0]
        if "knn" in models:
            from knn import CaseKNN
            neigh = models["knn"].neighbors(text, exclude_id=case["pseudonym"])
            probs["knn"] = CaseKNN.vote(neigh)
        opinions = {n: GRADES[int(np.argmax(p))] for n, p in probs.items()}
        base = cfg["conformal"]["base_model"]
        if "conformal" in models and base in probs:
            cset = models["conformal"].predict_set(probs[base])
        if "sentence_clf" in models:
            present = {k for k, f in facts.items() if f.present}
            cands = [c for c in models["sentence_clf"].candidates(case) if c["fact_id"] not in present]
    t["4_druhe_nazory"] = time.perf_counter() - t0

    accepted = {k for k, v in (overrides or {}).items() if v}
    cands = [c for c in cands if c["fact_id"] not in accepted]
    dec = decide(tree, opinions, cset, cands, cfg)
    conf = CONF.assess(tree, probs, models.get("confidence"))
    dec = CONF.apply_to_decision(dec, conf, cfg)
    if overrides:
        dec["status"] = "corrected"
        dec["final_grade"] = tree["grade"]

    return {
        "confidence": conf,
        "pseudonym": case["pseudonym"],
        "case": case,
        "stats": preprocessing_stats(case_full, Path(xml_path).stat().st_size),
        "timeline_text": compressed_timeline(case),
        "facts": facts_to_json(facts),
        "tree": tree,
        "tree_original": tree_orig,
        "opinions": opinions,
        "probabilities": {n: [float(v) for v in p] for n, p in probs.items()},
        "conformal_set": cset,
        "neighbors": neigh,
        "candidates": cands,
        "decision": dec,
        "label": lookup_label(cfg, case["pseudonym"]),
        "models_available": bool(models),
        "timings": t,
        "options": options,
    }


def recompute(result: dict, overrides: dict, cfg: dict) -> dict:
    """Rychlý přepočet po opravě faktu lékařem (bez znovunačtení XML)."""
    facts = facts_from_json(result["facts"])
    tree = tree_evaluate(facts, overrides).to_json()
    accepted = {k for k, v in overrides.items() if v}
    cands = [c for c in result["candidates"] if c["fact_id"] not in accepted]
    dec = decide(tree, result["opinions"], result["conformal_set"], cands, cfg)
    conf = CONF.assess(tree, result["probabilities"], load_models(cfg).get("confidence"))
    dec = CONF.apply_to_decision(dec, conf, cfg)
    if overrides:
        dec["status"] = "corrected"
        dec["final_grade"] = tree["grade"]
    return {**result, "tree": tree, "decision": dec, "candidates": cands, "confidence": conf}
