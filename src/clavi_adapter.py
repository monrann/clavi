"""
Model 2 – Clavi (složka clavi/) napojený na stejné webové rozhraní.

Clavi má vlastní kód: vlastní čtení XML a hledání důkazů (cdc_engine.py), vlastní slovník pravidel,
znalosti od lékařů (knowledge.json), naučený model jazyka léčby (treatment_model.joblib) a pravděpodobnost
stupňů počítanou PŘES rozhodovací strom s naučenými parametry (probability.py + calib.json).
Volitelně i významovou vrstvu (sentence embeddings) a lokální LLM přes Ollama (config.yaml -> clavi).

Tento modul jen převádí výstup Clavi do stejného formátu, jaký vrací src/analyze.py (Model 1),
takže web ukazuje oba modely ve stejném designu. Výsledky (stupeň, fakta, důkazy, pravděpodobnosti)
jsou čistě z Clavi. Společné je jen zobrazení dokumentů (předzpracování pro záložky Dokumenty/Časová osa).
"""
from __future__ import annotations

import collections
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLAVI_DIR = ROOT / "clavi"
if str(CLAVI_DIR) not in sys.path:
    sys.path.insert(0, str(CLAVI_DIR))

import cdc_engine as CE            # noqa: E402  (Clavi)
import probability as PR           # noqa: E402  (Clavi)
from hybrid import analyse_hybrid, _PARSED   # noqa: E402  (Clavi)
from knowledge import Knowledge    # noqa: E402  (Clavi)

from common import GRADES          # noqa: E402
from preprocess import load_case, compressed_timeline   # noqa: E402
from early_warning import lab_values   # noqa: E402

STEP_NAME = {"V": "úmrtí", "IV": "JIP/ORIM", "IV:plíce": "selhání plic", "IV:ledviny": "selhání ledvin",
             "IV:oběh": "selhání oběhu", "IV:MODS": "MODS", "III:CA": "výkon v celkové anestezii",
             "III:LA": "výkon v místní anestezii", "III:?": "výkon (anestezie neuvedena)",
             "II": "léky nad rámec", "I": "povolená léčba"}
SOURCE_NAME = {"pravidla": "pravidla", "význam": "významová vrstva", "LLM": "lokální LLM", "lékař": "ověřeno lékařem"}
CCI_W = {"I": 300, "II": 1750, "IIIa": 4550, "IIIb": 8550, "IVa": 26000, "IVb": 52000}
NODE = [  # (náš uzel, fakt Clavi, stupeň při ANO, otázka)
    ("N1_death", "death", "V", "Zemřel pacient během hospitalizace?"),
    ("N2_icu", "organ_failure", "IVa", "Selhání orgánu s orgánovou podporou na JIP/ORIM?"),
    ("N2b_multi", "multi_organ", "IVb", "Selhává více než jeden orgán?"),
    ("N3_intervention", "procedure", "IIIa", "Byl nutný chirurgický, endoskopický nebo radiologický zákrok?"),
    ("N3b_ga", "general_anaesthesia", "IIIb", "Proběhl zákrok v celkové anestezii?"),
    ("N4_drugs", "drugs", "II", "Byla nutná léčba nad rámec stupně I (ATB, transfuze, PN, …)?"),
    ("N5_minor", "deviation", "I", "Odchylka od běžného průběhu řešená jen základními opatřeními?"),
]
DECISIVE = {"V": "N1_death", "IVb": "N2_icu", "IVa": "N2_icu", "IIIb": "N3_intervention",
            "IIIa": "N3_intervention", "II": "N4_drugs", "I": "N5_minor", "0": None}
RULE_INFO = {rid: (step, label) for rid, step, label, *_ in CE.RULES}
FIND_INFO = {fid: label for fid, label, _ in CE.FINDINGS}


# ------------------------------------------------------------------ zdroje (načtou se jednou)
_CACHE: dict = {}


def _clavi_cfg(cfg: dict) -> dict:
    return {"semantic_model": None, "semantic_threshold": 0.4, "semantic_temperature": None,
            "llm_model": None, "llm_host": "http://localhost:11434", "llm_timeout": 120, **(cfg.get("clavi") or {})}


def ollama_status(host: str, model: str) -> tuple[bool, str]:
    """Běží Ollama a je model stažený? (žádné volání modelu, jen seznam modelů)"""
    import urllib.request
    try:
        with urllib.request.urlopen(host.rstrip("/") + "/api/tags", timeout=3) as r:
            names = [m.get("name", "") for m in json.loads(r.read()).get("models", [])]
    except Exception:
        return False, f"Ollama neběží na {host} (spusťte aplikaci Ollama nebo `ollama serve`)"
    base = model if ":" in model else model + ":latest"
    if not any(n == model or n == base for n in names):
        return False, f"model {model} není stažený – spusťte `ollama pull {model}`"
    return True, "ok"


def _load_semantic(c: dict, raw_dir: str, knowledge):
    """Významová vrstva Clavi. Vektory prototypových vět se uloží na disk (clavi/sem_cache_*.npz),
    takže dlouhý výpočet proběhne jen poprvé."""
    import numpy as np
    from semantic_layer import Embedder, SemanticLayer
    from hybrid import silver_sentences
    name = c["semantic_model"]
    emb = Embedder(name, backend="tfidf" if name == "tfidf" else "hf")
    sem = SemanticLayer(emb, threshold=c["semantic_threshold"])
    if c.get("semantic_temperature") is not None:
        sem.temp = c["semantic_temperature"]
    cache = CLAVI_DIR / f"sem_cache_{name.replace('/', '_').replace(':', '_')}.npz"
    if cache.exists() and name != "tfidf":
        d = np.load(cache, allow_pickle=False)
        texts, labels = list(d["texts"]), [set(json.loads(x)) for x in d["labels"]]
        sem.texts, sem.labels, sem.P = texts, labels, d["P"]
        sem._base, sem._extra_vec = (list(texts), list(labels), d["P"]), {}
    else:
        sem.fit(silver_sentences(raw_dir))
        if name != "tfidf":
            np.savez(cache, texts=np.array(sem.texts), P=sem.P,
                     labels=np.array([json.dumps(sorted(x)) for x in sem.labels]))
    sem.set_extra(knowledge.prototypes())          # věty ověřené lékaři
    return sem


def resources(cfg: dict) -> dict:
    c = _clavi_cfg(cfg)
    key = json.dumps(c, sort_keys=True)
    if _CACHE.get("key") == key:
        return _CACHE["res"]
    res = {"knowledge": Knowledge(str(CLAVI_DIR / "knowledge.json")), "sem": None, "llm": None, "model": None,
           "calib": dict(PR.DEFAULT), "calib_loaded": False, "layers": ["pravidla + slovník lékařů"]}
    try:
        cal = json.load(open(CLAVI_DIR / "calib.json", encoding="utf-8"))
        res["calib"].update({k: v for k, v in cal.items() if k in PR.DEFAULT})
        res["calib_loaded"] = True
        res["calib_info"] = cal.get("fitted_on", "")
    except Exception:
        pass
    try:
        import joblib
        from treatment_model import TreatmentModel  # noqa: F401  (nutné pro načtení)
        res["model"] = joblib.load(CLAVI_DIR / "treatment_model.joblib")
    except Exception as e:      # jiná verze scikit-learn -> python clavi/train_full.py data/raw data/labels.csv ...
        res["model_error"] = str(e)
    if res["model"] is not None:
        res["layers"].append("model jazyka léčby")
    if c["semantic_model"]:
        try:
            res["sem"] = _load_semantic(c, str(ROOT / cfg["paths"]["raw"]), res["knowledge"])
            res["layers"].append(f"významová vrstva ({c['semantic_model']})")
        except ModuleNotFoundError as e:
            res["sem_error"] = f"chybí knihovna {e.name} – nainstalujte `pip install torch transformers`"
        except Exception as e:
            res["sem_error"] = f"{type(e).__name__}: {e}"
    if c["llm_model"]:
        ok, msg = ollama_status(c["llm_host"], c["llm_model"])
        if ok:
            from llm_layer import LLMLayer
            res["llm"] = LLMLayer(c["llm_model"], host=c["llm_host"], timeout=c["llm_timeout"],
                                  cache_path=str(CLAVI_DIR / f"llm_cache_{c['llm_model'].replace(':', '_')}.json"))
            res["llm"].verbose = False
            res["layers"].append(f"lokální LLM ({c['llm_model']})")
        else:
            res["llm_error"] = msg
    res["config"] = c
    _CACHE.update(key=key, res=res)
    return res


# ------------------------------------------------------------------ převod důkazů a faktů
def _line_index(case: dict):
    idx = collections.defaultdict(list)
    for d in case["documents"]:
        for l in d["lines"]:
            idx[d["day"]].append((d["doc_type"], l["line_id"], l["text"]))
    return idx


def _line_id(idx, day, doc_type, quote):
    """Najde řádek našeho předzpracování, ve kterém je citace Clavi (kvůli zvýraznění v Dokumentech)."""
    q = quote.strip()[:60]
    if not q:
        return None
    same = idx.get(day, [])
    for group in ([x for x in same if x[0] == doc_type], same, [x for v in idx.values() for x in v]):
        for _, lid, text in group:
            if q in text:
                return lid
    return None


def _doc_type(docs, doc_id):
    return next((d["type"] for d in docs if d["id"] == doc_id), "")


def _ev(e, docs, idx):
    dtp = _doc_type(docs, e["doc"])
    return {"doc_id": e["doc"], "line_id": _line_id(idx, e["day"], dtp, e["quote"]), "doc_type": dtp,
            "day": e["day"], "quote": e["quote"], "negated": False, "neg_reason": None,
            "source": SOURCE_NAME.get(e.get("source") or "pravidla", e.get("source")), "step": e.get("step")}


def _fact_id(e):
    if e["kind"] == "finding":
        return e["rule"]
    src = e.get("source") or "pravidla"
    return e["rule"] if src == "pravidla" and e["rule"] in RULE_INFO else f"{src}:{e['step']}"


def _facts_json(evidence, docs, idx, overrides):
    facts = {}
    for rid, (step, label) in RULE_INFO.items():
        facts[rid] = {"fact_id": rid, "label": label, "kind": "organ" if step.startswith("IV:") else "treatment",
                      "step": step, "present": False, "evidence": [], "excluded": [], "source": "Clavi pravidla",
                      "first_day": None}
    for e in evidence:
        fid = _fact_id(e)
        if fid not in facts:
            if e["kind"] == "finding":
                facts[fid] = {"fact_id": fid, "label": FIND_INFO.get(fid, fid), "kind": "signal", "step": "finding",
                              "present": False, "evidence": [], "excluded": [], "source": "Clavi", "first_day": None}
            else:
                src = SOURCE_NAME.get(e.get("source"), e.get("source"))
                facts[fid] = {"fact_id": fid, "label": f"{STEP_NAME.get(e['step'], e['step'])} ({src})",
                              "kind": "organ" if e["step"].startswith("IV:") else "treatment", "step": e["step"],
                              "present": False, "evidence": [], "excluded": [], "source": src, "first_day": None}
        facts[fid]["evidence"].append(_ev(e, docs, idx))
    for f in facts.values():
        f["present"] = bool(f["evidence"])
        days = [e["day"] for e in f["evidence"] if e["day"] is not None]
        f["first_day"] = min(days) if days else None
    for fid, v in (overrides or {}).items():
        if fid in facts:
            facts[fid]["present"] = bool(v)
    return facts


def _apply_overrides(evidence, overrides):
    """Oprava lékaře: fakt NE -> jeho důkazy pryč; fakt ANO -> doplní se důkaz 'potvrzeno lékařem'."""
    if not overrides:
        return evidence
    out = [e for e in evidence if not (e["kind"] == "treatment" and overrides.get(_fact_id(e)) is False)]
    have = {_fact_id(e) for e in out if e["kind"] == "treatment"}
    for fid, v in overrides.items():
        if v and fid not in have:
            step = RULE_INFO.get(fid, (fid.split(":", 1)[-1], ""))[0]
            out.append({"rule": fid, "step": step, "label": "Doplněno lékařem", "doc": "", "day": None,
                        "quote": "Doplněno lékařem", "start": 0, "end": 0, "kind": "treatment",
                        "source": "lékař", "confirmed": True})
    return out


def _tree_json(cfacts, grade, alts, overrides, docs, idx):
    fv = {f["id"]: f for f in cfacts}
    path = []
    for nid, cid, gy, q in NODE:
        f = fv[cid]
        ans = bool(f["value"])
        ev = [_ev(e, docs, idx) for e in f["evidence"] if e.get("doc")][:6]
        if cid == "general_anaesthesia" and f["value"] is None:
            expl = "Anestezie v dokumentaci neuvedena – systém volí IIIa a ptá se lékaře."
        elif cid == "multi_organ" and f.get("detail"):
            expl = f"Selhávající orgány: {', '.join(f['detail'])}."
        else:
            steps = sorted({STEP_NAME.get(e["step"], e["step"]) for e in f["evidence"]})
            expl = ("Nalezeno: " + ", ".join(steps) + ".") if ans and steps else ("Ano." if ans else "Nenalezeno.")
        path.append({"node_id": nid, "grade_if_yes": gy, "question": q, "answer": ans, "facts_used": [cid],
                     "evidence": ev, "explanation": expl, "overridden": bool(overrides)})
    flags = []
    if alts:
        flags.append(f"Anestezie u výkonu není uvedena – možný i stupeň {', '.join(alts)}")
    present_grades = {n["grade_if_yes"] for n in path if n["answer"]}
    if grade == "V":
        cci = 100.0
    else:
        s = sum(CCI_W[x] for x in present_grades if x in CCI_W and GRADES.index(x) <= GRADES.index(grade))
        if grade in CCI_W and grade not in present_grades:
            s += CCI_W[grade]
        cci = round(math.sqrt(s) / 2, 1) if s else 0.0
    return {"grade": grade, "grade_num": GRADES.index(grade), "path": path, "decisive_node": DECISIVE[grade],
            "flags": flags, "status": "review" if flags else "auto", "confidence": "medium" if flags else "high",
            "cci_lower_bound": cci}


def _ml_dist(ml_ev, P):
    """Pravděpodobnost stupňů z naučeného modelu jazyka léčby (stejný strom, pravděpodobnost věty = výstup modelu)."""
    q = collections.defaultdict(float)
    for e in ml_ev:
        q[e["step"]] = 1 - (1 - q[e["step"]]) * (1 - e["prob"])
    g = lambda s: q.get(s, 0.0)  # noqa: E731
    organs = [p for s, p in q.items() if s.startswith("IV:") and s != "IV:MODS"]
    none_org = math.prod(1 - p for p in organs)
    one_org = sum(p * math.prod(1 - o for j, o in enumerate(organs) if j != i) for i, p in enumerate(organs))
    mods = g("IV:MODS")
    ca, la, unk = g("III:CA"), g("III:LA"), g("III:?")
    proc = 1 - (1 - ca) * (1 - la) * (1 - unk)
    ga_mass = ca + (1 - ca) * (1 - la) * unk * P["ga_prior"]
    f = {"death": g("V"), "organ_failure": 1 - (1 - mods) * none_org,
         "multi_organ": mods + (1 - mods) * (1 - none_org - one_org), "procedure": proc,
         "ga": ga_mass / proc if proc > 1e-9 else P["ga_prior"], "drugs": g("II"), "deviation": g("I")}
    d = PR.grade_probs_from_facts(f, P)
    return [d[x] for x in GRADES]


def _early(evidence, case, final_grade):
    tr = [e for e in evidence if e["kind"] == "treatment" and e["day"] is not None]
    disc = case.get("discharge_day")
    end = max([e["day"] for e in tr if e["day"] >= 0] + [disc or 0])
    timeline = []
    for D in range(0, end + 1):
        g, _, _ = CE.grade_from_facts(CE.build_facts([e for e in tr if e["day"] <= D]))
        timeline.append({"den": D, "stupeň": g, "úroveň": GRADES.index(g)})
    alerts, seen = [], set()
    for e in evidence:
        if e["kind"] == "finding" and e["day"] is not None and e["day"] >= 0 and (e["rule"], e["day"]) not in seen:
            seen.add((e["rule"], e["day"]))
            alerts.append({"den": e["day"], "signál": e["label"], "zdroj": e.get("doc_label", ""), "citace": e["quote"][:180]})
    for r in lab_values(case):
        if r["lab"] == "CRP" and r["den"] >= 3 and r["hodnota"] >= 150:
            alerts.append({"den": r["den"], "signál": f"CRP {r['hodnota']:.0f} mg/l", "zdroj": r["doc_type"],
                           "citace": f"CRP {r['hodnota']:.0f}"})
    alerts.sort(key=lambda x: x["den"])
    fl = GRADES.index(final_grade)
    first_alert = alerts[0]["den"] if alerts else None
    first_any = next((r["den"] for r in timeline if r["úroveň"] > 0), None)
    return {"timeline": timeline, "alerts": alerts, "first_alert_day": first_alert, "first_complication_day": first_any,
            "final_grade_day": next((r["den"] for r in timeline if r["úroveň"] >= fl), None) if fl else None,
            "discharge_day": disc,
            "lead_vs_treatment": (first_any - first_alert) if first_alert is not None and first_any is not None else None,
            "lead_vs_discharge": (disc - first_alert) if first_alert is not None and disc is not None and fl else None,
            "false_alarm": bool(alerts) and fl == 0}


def _groups(facts):
    order = [("V – úmrtí", ("V",)), ("IV – intenzivní péče a orgány", ("IV",)), ("III – výkony a anestezie", ("III",)),
             ("II – léky nad rámec", ("II",)), ("I – povolená léčba", ("I",))]
    out = {}
    for name, pre in order:
        ids = [fid for fid, f in facts.items() if f["kind"] != "signal" and f["step"].split(":")[0] in pre]
        if ids:
            out[name] = ids
    return out


# ------------------------------------------------------------------ hlavní funkce
def _finish(raw: dict, cfg: dict, overrides: dict | None) -> dict:
    """Ze surového výsledku Clavi (+ případné opravy lékaře) spočítá strom, pravděpodobnosti a rozhodnutí."""
    R = resources(cfg)
    case, docs, idx = raw["case"], raw["docs"], _line_index(raw["case"])
    ev = _apply_overrides(raw["evidence"], overrides or {})
    cfacts = CE.build_facts(ev)
    grade, _, alts = CE.grade_from_facts(cfacts)
    tree = _tree_json(cfacts, grade, alts, overrides, docs, idx)
    facts = _facts_json(raw["evidence"], docs, idx, overrides)

    P = R["calib"]
    d_rules = PR.grade_probs(ev, P)
    dist = [d_rules[x] for x in GRADES]
    probs = {"clavi_strom": dist}
    per_model = [{"model": "clavi_strom", "název": "Clavi: pravidla + strom", "stupeň": grade, "p_navrhu": dist[GRADES.index(grade)],
                  "váha": None, "souhlasí": True}]
    if raw["ml_ev"] is not None:
        mdist = _ml_dist(raw["ml_ev"], P)
        probs["clavi_ml"] = mdist
        mg = GRADES[max(range(8), key=lambda i: mdist[i])]
        per_model.append({"model": "clavi_ml", "název": "Clavi: model jazyka léčby", "stupeň": mg,
                          "p_navrhu": mdist[GRADES.index(grade)], "váha": None, "souhlasí": mg == grade})
    opinions = {n: GRADES[max(range(8), key=lambda i: p[i])] for n, p in probs.items()}

    p = dist[GRADES.index(grade)]
    srt = sorted(range(8), key=lambda i: -dist[i])
    level = "vysoká" if p >= 0.8 else "střední" if p >= 0.5 else "nízká"
    conf = {"grade": grade, "p_correct": round(p, 3), "level": level, "score": round(p, 3),
            "distribution": [round(x, 4) for x in dist],
            "alternative": GRADES[srt[1]] if srt[0] == GRADES.index(grade) else GRADES[srt[0]],
            "per_model": per_model, "n_agree": sum(m["souhlasí"] for m in per_model), "n_models": len(per_model),
            "calibration_k": None, "calibration_n": None, "historical_rate": None,
            "basis": ("Clavi počítá pravděpodobnost přes rozhodovací strom: každý nalezený fakt má pravděpodobnost "
                      f"(pravidlo {P['rule']:.0%}, LLM {P['llm']:.0%}, ověřeno lékařem 100 %), více různých vět se skládá. "
                      + ("Parametry naučené na vývojové polovině případů (calib.json)." if R["calib_loaded"]
                         else "Výchozí parametry (calib.json nenalezen).")),
            "dist_caption": "Pravděpodobnost stupňů podle Clavi (fakta → strom). Druhý model = model jazyka léčby."}

    reasons = [f"Strom: {f}" for f in tree["flags"]]
    dis = [m for m in per_model if not m["souhlasí"]]
    if dis:
        reasons.append("Nesouhlas: " + ", ".join(f"{m['název']} = {m['stupeň']}" for m in dis))
    thr = cfg.get("agreement", {}).get("min_confidence", 0.8)
    if p < thr:
        reasons.append(f"Odhad správnosti {p:.0%} je pod prahem {thr:.0%}")
    status = "review" if reasons else "auto"
    dec = {"suggested_grade": grade, "final_grade": None if status == "review" else grade, "status": status,
           "priority": "high" if dis and abs(GRADES.index(dis[0]["stupeň"]) - GRADES.index(grade)) >= 2 else "normal",
           "agree_fraction": round(conf["n_agree"] / conf["n_models"], 2),
           "max_step_disagreement": max([abs(GRADES.index(m["stupeň"]) - GRADES.index(grade)) for m in per_model] + [0]),
           "reasons": reasons}
    if overrides:
        dec.update(status="corrected", final_grade=grade)

    lanes = [(name, ids) for name, ids in _groups(facts).items()]
    return {**raw["base"], "facts": facts, "tree": tree, "tree_original": raw.get("tree_original", tree),
            "opinions": opinions, "probabilities": probs, "conformal_set": [GRADES[i] for i in srt if dist[i] >= 0.1],
            "set_label": "Možné stupně (p ≥ 10 %)", "neighbors": [], "candidates": [], "decision": dec,
            "confidence": conf, "early": _early(ev, case, grade), "fact_groups": _groups(facts), "lanes": lanes,
            "engine": "clavi", "models_available": True, "layers": R["layers"], "_raw": raw}


def analyze_clavi(xml_path, cfg: dict, overrides: dict | None = None, options: dict | None = None) -> dict:
    from analyze import preprocessing_stats, lookup_label
    options = options or {}
    R = resources(cfg)
    t = {}
    t0 = time.perf_counter()
    case = load_case(Path(xml_path))
    t["1_preprocessing"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    _PARSED.pop(str(xml_path), None)
    warnings = []
    try:
        h = analyse_hybrid(str(xml_path), R["sem"], R["llm"], knowledge=R["knowledge"])
    except SystemExit:          # LLM 3× selhal (Ollama spadla / timeout) -> bez LLM, s upozorněním
        warnings.append("Lokální LLM během analýzy přestal odpovídat – výsledek je bez vrstvy LLM.")
        R["llm_error"], R["llm"] = "LLM přestal odpovídat (Ollama?)", None
        _PARSED.pop(str(xml_path), None)
        h = analyse_hybrid(str(xml_path), R["sem"], None, knowledge=R["knowledge"])
    if R["llm"] is not None:
        R["llm"].save()         # cache odpovědí LLM (opakovaná analýza je okamžitá)
    llm_calls = h["stats"].get("llm_calls", 0)
    ev = h["evidence"]
    if not options.get("use_discharge_summary", True):
        zz = {d["id"] for d in h["docs"] if d["type"] == "INP.ZaverecnaZprava"}
        ev = [e for e in ev if e["doc"] not in zz]
    docs_by = {d["id"]: d for d in h["docs"]}
    for e in ev:
        e.setdefault("doc_label", docs_by.get(e["doc"], {}).get("label", ""))
    t["2_fakty"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    t["3_strom"] = 0.0
    ml_ev = None
    if R["model"] is not None:
        ml_ev = R["model"].evidence(h["docs"], thr=0.35)
    t["4_druhe_nazory"] = time.perf_counter() - t0

    raw = {"case": case, "docs": h["docs"], "evidence": ev, "ml_ev": ml_ev, "meta": h["meta"],
           "series": CE.daily_series(h["docs"]),
           "base": {"pseudonym": case["pseudonym"], "case": case,
                    "stats": preprocessing_stats(case, Path(xml_path).stat().st_size),
                    "timeline_text": compressed_timeline(case), "label": lookup_label(cfg, case["pseudonym"]),
                    "timings": t, "options": options,
                    "clavi_info": {"layers": list(R["layers"]), "warnings": warnings, "llm_calls": llm_calls,
                                   "sem_error": R.get("sem_error"), "llm_error": R.get("llm_error"),
                                   "model_error": R.get("model_error")}}}
    t0 = time.perf_counter()
    res = _finish(raw, cfg, None)
    raw["tree_original"] = res["tree"]
    res["tree_original"] = res["tree"]
    t["3_strom"] = time.perf_counter() - t0
    if overrides:
        res = _finish(raw, cfg, overrides)
    return res


def recompute_clavi(result: dict, overrides: dict, cfg: dict) -> dict:
    return _finish(result["_raw"], cfg, overrides)


# ------------------------------------------------------------------ učení od lékařů (knowledge.json Clavi)
def _orig_source(src_name):
    inv = {v: k for k, v in SOURCE_NAME.items()}
    return inv.get(src_name, src_name)


def teach_facts(cfg: dict, result: dict, overrides: dict, user: str = "") -> int:
    """Lékař vypnul fakt -> každá jeho věta dostane verdikt 'misread' (krok pro tuto větu neplatí),
    lékař zapnul fakt doplněný ručně -> nic (není věta). Znalost platí i pro další pacienty."""
    R = resources(cfg)
    K, n = R["knowledge"], 0
    for fid, v in (overrides or {}).items():
        f = result["facts"].get(fid)
        if f is None or v or f["kind"] == "signal":
            continue
        for e in f["evidence"]:
            if e.get("quote") and e.get("step"):
                n += K.record(e["quote"], e["step"], "misread", case=result["pseudonym"],
                              source=_orig_source(e.get("source")), by=user)
    if n and R["sem"] is not None:
        R["sem"].set_extra(K.prototypes())
    return n


def teach_confirm(cfg: dict, result: dict, user: str = "") -> int:
    """Lékař potvrdil stupeň -> věty nalezené významovou vrstvou nebo LLM se uloží jako 'ok'
    (ověřeno lékařem): příště se počítají s jistotou 100 % a stanou se vzorem pro podobné formulace."""
    R = resources(cfg)
    K, n = R["knowledge"], 0
    for f in result["facts"].values():
        if not f["present"] or f["kind"] == "signal":
            continue
        for e in f["evidence"]:
            if e.get("source") in ("významová vrstva", "lokální LLM") and e.get("step"):
                n += K.record(e["quote"], e["step"], "ok", case=result["pseudonym"],
                              source=_orig_source(e["source"]), by=user)
    if n and R["sem"] is not None:
        R["sem"].set_extra(K.prototypes())
    return n


def status(cfg: dict) -> dict:
    """Stav vrstev Clavi pro zobrazení ve webu."""
    R = resources(cfg)
    c = R.get("config", _clavi_cfg(cfg))
    return {"rules": True, "knowledge": R["knowledge"].summary(),
            "model": R["model"] is not None, "model_error": R.get("model_error"),
            "sem_model": c["semantic_model"], "sem": R["sem"] is not None, "sem_error": R.get("sem_error"),
            "llm_model": c["llm_model"], "llm": R["llm"] is not None, "llm_error": R.get("llm_error"),
            "calib": R["calib_loaded"]}


def reload(cfg: dict) -> None:
    """Znovu načte vrstvy (např. po spuštění Ollamy)."""
    _CACHE.clear()


if __name__ == "__main__":
    # Příprava předem:  python src/clavi_adapter.py   (stáhne a spočítá významovou vrstvu, ověří Ollamu)
    from common import load_config
    t0 = time.time()
    st_ = status(load_config())
    print(json.dumps(st_, ensure_ascii=False, indent=1))
    print(f"hotovo za {time.time() - t0:.0f} s")


def clavi_case(res: dict, cfg: dict) -> dict:
    """Případ ve formátu původní aplikace Clavi (stejně jako export.case_record) + podobné případy z registru."""
    if "_clavi_case" in res:
        return res["_clavi_case"]
    from export import case_record
    import clavi_logic as CL
    raw = res["_raw"]
    ml = [{k: e[k] for k in ("doc", "day", "quote", "start", "end", "step", "prob")} for e in (raw["ml_ev"] or [])]
    c = case_record({"meta": raw["meta"], "docs": raw["docs"], "evidence": raw["evidence"], "series": raw["series"]},
                    {}, ml)
    c["registry"] = {"grade": res["label"]["grade"], "text": res["label"]["raw"]} if res.get("label") else None
    try:
        c["similar"] = CL.similar_cases(c, str(ROOT / cfg["paths"]["raw"]), str(ROOT / cfg["paths"]["labels"]),
                                        str(CLAVI_DIR / "similar_index.json"))
    except Exception:
        c["similar"] = []
    c["calib"] = resources(cfg)["calib"]
    res["_clavi_case"] = c
    return c
