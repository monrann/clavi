"""
Logika původní aplikace Clavi (clavi/app/index.html) přepsaná do Pythonu pro webové rozhraní.

Stejné výpočty jako v originálu: fakty z důkazů, stupeň z faktů (schody Clavien–Dindo), opravy faktů
lékařem (Ano / Ne / Nevím), hodnocení jednotlivých vět (Správně / Není komplikace / Špatně přečteno),
pravděpodobnost stupňů přes strom (parametry calib.json), rozhodující a podpůrné údaje, přehrávání
hospitalizace po dnech, podobné případy, druhý názor modelu, přehled oddělení a návrhy úprav slovníku.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

GRADES = ["0", "I", "II", "IIIa", "IIIb", "IVa", "IVb", "V"]
ORDER = ["death", "organ_failure", "multi_organ", "procedure", "ga", "drugs", "deviation"]
STEPS = [
    {"g": "V", "fact": "death", "q": "Zemřel pacient během hospitalizace?"},
    {"g": "IVb", "fact": "multi_organ", "q": "Selhává víc než jeden orgán současně?", "parent": "organ_failure"},
    {"g": "IVa", "fact": "organ_failure",
     "q": "Selhal orgán a byla nutná orgánová podpora (ventilace, eliminační metoda, vazopresory)?"},
    {"g": "IIIb", "fact": "ga", "q": "Proběhl zákrok v celkové anestezii?", "parent": "procedure", "tri": True},
    {"g": "IIIa", "fact": "procedure", "q": "Byl nutný chirurgický, endoskopický nebo radiologický zákrok?"},
    {"g": "II", "fact": "drugs",
     "q": "Byla nutná léčba nad rámec stupně I (antibiotika, transfuze, parenterální výživa)?"},
    {"g": "I", "fact": "deviation", "q": "Odchylka od běžného průběhu, řešená jen základními opatřeními?"},
    {"g": "0", "fact": None, "q": "Bez komplikace"},
]
FACT_CZ = {"death": "úmrtí", "organ_failure": "selhání orgánu", "multi_organ": "selhání více orgánů",
           "procedure": "zákrok", "ga": "celková anestezie u zákroku", "drugs": "léčba nad rámec stupně I",
           "deviation": "odchylka od průběhu"}
FACT_NAME = {"death": "Úmrtí", "organ_failure": "Selhání orgánu", "multi_organ": "Víc orgánů", "procedure": "Zákrok",
             "ga": "Celková anestezie", "drugs": "Léčba nad rámec stupně I", "deviation": "Odchylka od průběhu"}
WHY = {"V": "Pacient během hospitalizace zemřel.",
       "IVb": "Selhávalo víc orgánů současně a byla nutná orgánová podpora.",
       "IVa": "Selhal jeden orgán a byla nutná orgánová podpora.",
       "IIIb": "Komplikace vyžadovala zákrok v celkové anestezii.",
       "IIIa": "Komplikace vyžadovala zákrok bez celkové anestezie.",
       "II": "Komplikace vyžadovala léčbu nad rámec stupně I.",
       "I": "Odchylka od průběhu, řešená jen základními opatřeními.",
       "0": "V dokumentaci nebyla nalezena léčba, která by znamenala komplikaci."}
SRC = {"pravidla": "Slovník", "význam": "Podle významu", "LLM": "Jazykový model", "lékař": "Ověřeno lékařem"}
LLM_CZ = {"grade1_basic_measures": "základní opatření (stupeň I)", "drug_therapy": "léčba nad rámec stupně I",
          "procedure_local_or_sedation": "zákrok v místní anestezii nebo sedaci",
          "procedure_general_anaesthesia": "zákrok v celkové anestezii",
          "procedure_anaesthesia_not_stated": "zákrok bez uvedené anestezie",
          "icu_organ_support": "orgánová podpora na JIP/ORIM", "death": "úmrtí"}
REASONS = ["Údaj v textu chybí, vím ho odjinud", "Systém text špatně pochopil",
           "Událost nebyla komplikace, ale plánovaná péče", "Jiný důvod"]
STATUS_TXT = {"todo": "Ke kontrole", "confirmed": "Potvrzeno", "corrected": "Opraveno"}
FB_TXT = {"ok": "Věta potvrzena", "notcomp": "Není komplikace", "misread": "Špatně přečteno"}
LEX_V = {"Přidat do slovníku: nový výraz": "ok", "Přidat výjimku: není komplikace": "notcomp",
         "Opravit pravidlo: špatně přečteno": "misread"}


def D(d):
    return "?" if d is None else (f"D+{d}" if d >= 0 else f"D{d}")


def norm(t):
    return re.sub(r"\s+", " ", re.sub(r"\d+([,.]\d+)?", "#", str(t or "").lower())).strip()


def step_grade(s):
    if s == "V":
        return "V"
    if s.startswith("IV"):
        return "IVa"
    if s == "III:CA":
        return "IIIb"
    if s.startswith("III"):
        return "IIIa"
    return s if s in ("II", "I") else None


def STEP_CZ(st):
    if st == "V":
        return "úmrtí (V)"
    if st.startswith("IV"):
        org = ", " + st.split(":")[1] if ":" in st and st != "IV:MODS" else ""
        return f"orgánová podpora{org} (IV)"
    return {"III:CA": "zákrok v celkové anestezii (IIIb)", "III:LA": "zákrok bez celkové anestezie (IIIa)",
            "II": "léčba nad rámec stupně I (II)", "I": "základní opatření (I)"}.get(
        st, "zákrok (III)" if st.startswith("III") else st)


def ev_id(e):
    return f"{e['doc']}:{e['start']}:{e['step']}:{e.get('source') or 'pravidla'}"


def is_model(e):
    return e.get("source") in ("význam", "LLM")


def pct(p, sure=False):
    if p < 0.005:
        return "<1 %"
    if p > 0.995 and not sure:
        return ">99 %"
    return f"{round(p * 100)} %"


def short_op(op):
    return (op or "").replace("Pancreatoduodenectomia", "Pankreatoduodenektomie").replace(
        " - pylorus preserving", " (PPPD)")[:46]


# ------------------------------------------------------------------ globální rozhodnutí (slovník, hromadné ověření)
class Lex:
    """approved lexicon + batch decisions: stejná věta + stejný krok => stejný verdikt ve všech případech"""

    def __init__(self, glob: dict, recs: dict):
        self.map = {}
        for p in lexicon_proposals(recs):
            if glob.get("lex", {}).get(p["key"]):
                for q in p["quotes"]:
                    self.map[p["step"] + "|" + norm(q)] = LEX_V[p["kind"]]
        for k, b in glob.get("batch", {}).items():
            self.map[k] = b["v"]

    def get(self, e):
        return self.map.get(e["step"] + "|" + norm(e["quote"]))


def own_fb(rec, e):
    return (rec.get("fb") or {}).get(ev_id(e), {}).get("v")


def fb_of(rec, lex, e):
    return own_fb(rec, e) or lex.get(e)


def active_evidence(c, rec, lex):
    return [e for e in c["evidence"] if fb_of(rec, lex, e) not in ("notcomp", "misread")]


# ------------------------------------------------------------------ fakty -> stupeň
def facts_from(ev, upto=None):
    t = [e for e in ev if e["kind"] == "treatment" and (upto is None or (e["day"] is not None and e["day"] <= upto))]
    by = lambda f: [e for e in t if f(e)]  # noqa: E731
    organs = sorted({e["step"].split(":")[1] for e in t if e["step"].startswith("IV:") and e["step"] != "IV:MODS"})
    mods = by(lambda e: e["step"] == "IV:MODS")
    ca, la = by(lambda e: e["step"] == "III:CA"), by(lambda e: e["step"] == "III:LA")
    return {
        "death": {"value": bool(by(lambda e: e["step"] == "V")), "ev": by(lambda e: e["step"] == "V")},
        "organ_failure": {"value": bool(organs or mods), "ev": by(lambda e: e["step"].startswith("IV"))},
        "multi_organ": {"value": len(organs) >= 2 or bool(mods), "ev": by(lambda e: e["step"].startswith("IV:")),
                        "organs": organs},
        "procedure": {"value": bool(by(lambda e: e["step"].startswith("III"))),
                      "ev": by(lambda e: e["step"].startswith("III"))},
        "ga": {"value": True if ca else (False if la else None), "ev": ca + la},
        "drugs": {"value": bool(by(lambda e: e["step"] == "II")), "ev": by(lambda e: e["step"] == "II")},
        "deviation": {"value": bool(by(lambda e: e["step"] == "I")), "ev": by(lambda e: e["step"] == "I")},
    }


def with_overrides(f, ov):
    out = {k: {**v, "auto": v["value"], "changed": k in ov and ov[k] != v["value"]} for k, v in f.items()}
    for k, v in ov.items():
        if k in out:
            out[k]["value"] = v
    return out


def grade_of(f):
    if f["death"]["value"]:
        return {"grade": "V", "decisive": "death", "alts": []}
    if f["organ_failure"]["value"]:
        m = f["multi_organ"]["value"]
        return {"grade": "IVb" if m else "IVa", "decisive": "multi_organ" if m else "organ_failure", "alts": []}
    if f["procedure"]["value"]:
        if f["ga"]["value"] is None:
            return {"grade": "IIIa", "decisive": "ga", "alts": ["IIIb"]}
        return {"grade": "IIIb" if f["ga"]["value"] else "IIIa", "decisive": "ga" if f["ga"]["value"] else "procedure",
                "alts": []}
    if f["drugs"]["value"]:
        return {"grade": "II", "decisive": "drugs", "alts": []}
    if f["deviation"]["value"]:
        return {"grade": "I", "decisive": "deviation", "alts": []}
    return {"grade": "0", "decisive": None, "alts": []}


def influence_of(f, grade):
    out = {}
    for k in ORDER:
        if f[k]["value"] is not True:
            continue
        g = {kk: dict(v) for kk, v in f.items()}
        g[k]["value"] = False
        if k == "organ_failure":
            g["multi_organ"]["value"] = False
        ng = grade_of(g)["grade"]
        if ng != grade:
            out[k] = ng
    return out


def corroborated(c, F):
    if len({norm(e["quote"]) for e in F["ev"]}) >= 2:
        return True
    ml = {f"{m['doc']}:{m['start']}:{m['step'].split(':')[0]}" for m in c.get("ml") or []}
    return any(f"{e['doc']}:{e['start']}:{e['step'].split(':')[0]}" in ml for e in F["ev"])


def evaluate(c, rec, lex, upto=None):
    ev = active_evidence(c, rec, lex)
    auto = facts_from(ev, upto)
    ov = rec.get("overrides", {}) if upto is None else {}
    f = with_overrides(auto, ov)
    r = {"facts": f, "autoGrade": grade_of(facts_from(c["evidence"], upto))["grade"], **grade_of(f)}
    r["influence"] = influence_of(f, r["grade"])
    dec = [k for k in r["influence"] if not f[k]["changed"] and f[k]["ev"]
           and all(is_model(e) and fb_of(rec, lex, e) != "ok" for e in f[k]["ev"])]
    r["modelOnly"] = [k for k in dec if not corroborated(c, f[k])]
    r["modelBacked"] = [k for k in dec if k not in r["modelOnly"]]
    r["unsure"] = bool(r["alts"] or r["modelOnly"])
    return r


def first_flag_day(c):
    days = sorted({e["day"] for e in c["evidence"] if e["kind"] == "treatment" and e["day"] is not None})
    for d in days:
        if grade_of(facts_from(c["evidence"], d))["grade"] != "0":
            return d
    return None


# ------------------------------------------------------------------ pravděpodobnosti (stejně jako probability.py)
def _sig(z):
    import math
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def ev_prob(e, P, rec, lex):
    if fb_of(rec, lex, e) == "ok":
        return 1.0
    s = e.get("source") or "pravidla"
    if s == "význam":
        return _sig(P["sem_a"] + P["sem_b"] * ((e.get("score") or 0.9) - 0.9) * 10
                    + P["sem_c"] * ((e.get("vote") if e.get("vote") is not None else 0.5) - 0.5) * 4)
    if s == "LLM":
        return P["llm"]
    return P["rule"]


def fact_probs(c, rec, lex, P, upto=None):
    by = {}
    for e in active_evidence(c, rec, lex):
        if e["kind"] != "treatment" or (upto is not None and (e["day"] is None or e["day"] > upto)):
            continue
        k = norm(e["quote"])
        by.setdefault(e["step"], {})
        by[e["step"]][k] = max(by[e["step"]].get(k, 0), ev_prob(e, P, rec, lex))
    q = {}
    for st, d in by.items():
        p = 1.0
        for v in d.values():
            p *= 1 - v
        q[st] = 1 - p
    g = lambda st: q.get(st, 0.0)  # noqa: E731
    org = [p for st, p in q.items() if st.startswith("IV:") and st != "IV:MODS"]
    none = 1.0
    for p in org:
        none *= 1 - p
    one = 0.0
    for i, p in enumerate(org):
        o = p
        for j, x in enumerate(org):
            if j != i:
                o *= 1 - x
        one += o
    mods, ca, la, unk = g("IV:MODS"), g("III:CA"), g("III:LA"), g("III:?")
    proc = 1 - (1 - ca) * (1 - la) * (1 - unk)
    ga_mass = ca + (1 - ca) * (1 - la) * unk * P["ga_prior"]
    return {"death": g("V"), "organ_failure": 1 - (1 - mods) * none, "multi_organ": mods + (1 - mods) * (1 - none - one),
            "procedure": proc, "ga": ga_mass / proc if proc > 1e-9 else P["ga_prior"], "drugs": g("II"),
            "deviation": g("I")}


def probs_from_facts(f0, P, leak):
    f = dict(f0)
    if f["multi_organ"] > f["organ_failure"]:
        f["organ_failure"] = f["multi_organ"]
    out, rest = {}, 1.0
    out["V"] = f["death"]
    rest *= 1 - f["death"]
    multi = min(f["multi_organ"], f["organ_failure"])
    out["IVb"] = rest * multi
    out["IVa"] = rest * (f["organ_failure"] - multi)
    rest *= 1 - f["organ_failure"]
    out["IIIb"] = rest * f["procedure"] * f["ga"]
    out["IIIa"] = rest * f["procedure"] * (1 - f["ga"])
    rest *= 1 - f["procedure"]
    out["II"] = rest * f["drugs"]
    rest *= 1 - f["drugs"]
    out["I"] = rest * f["deviation"]
    out["0"] = rest * (1 - f["deviation"])
    if leak:
        m = out["0"] * P["leak"]
        out["0"] -= m
        for gr, w in P["prior"].items():
            out[gr] += m * w
    return out


def grade_probs(c, rec, lex, P, upto=None):
    if upto is None and rec.get("status") in ("confirmed", "corrected") and rec.get("grade"):
        return {g: 1.0 if g == rec["grade"] else 0.0 for g in GRADES}
    f = fact_probs(c, rec, lex, P, upto)
    ov = rec.get("overrides", {}) if upto is None else {}
    for k, v in ov.items():
        if k in f:
            f[k] = P["ga_prior"] if v is None else (1.0 if v else 0.0)
    return probs_from_facts(f, P, not ov)


def uncertainty_note(c, rec, lex, P, upto):
    if upto is None and rec.get("status") in ("confirmed", "corrected"):
        return "Stupeň potvrdil lékař."
    Pg = grade_probs(c, rec, lex, P, upto)
    f = fact_probs(c, rec, lex, P, upto)
    top = max(GRADES, key=lambda g: Pg[g])
    ov = rec.get("overrides", {}) if upto is None else {}

    def impact(k):
        hi, lo = {**f, k: 1.0}, {**f, k: 0.0}
        for o, v in ov.items():
            if o in hi:
                hi[o] = lo[o] = P["ga_prior"] if v is None else (1.0 if v else 0.0)
        return f[k] * (1 - f[k]) * abs(probs_from_facts(hi, P, True)[top] - probs_from_facts(lo, P, True)[top])

    cand = sorted([(x, impact(x)) for x in f if x not in ov and (x != "ga" or f["procedure"] > 0.05)],
                  key=lambda t: -t[1])
    cand = [x for x, v in cand if v > 0.01]
    if cand:
        k = cand[0]
        extra = ", v textu chybí údaj o anestezii" if k == "ga" and f["procedure"] > 0.05 else ""
        return f"Nejistota hlavně v otázce: {FACT_CZ[k]} (pravděpodobnost {pct(f[k])}{extra})."
    rg = evaluate(c, rec, lex, upto)["grade"]
    if 1 - Pg[rg] > 0.05:
        return (f"Údaje jsou jisté. Zbylých {pct(1 - Pg[rg])} je opatrnost: část komplikací v tomto stylu zápisu "
                "systém nemusí poznat.")
    return "Všechny rozhodující údaje mají vysokou jistotu."


def why_text(e):
    src = e.get("source") or "pravidla"
    if src == "lékař":
        ts = e.get("verified_ts")
        when = f" ({'. '.join(reversed(ts[:10].split('-')))})" if ts else ""
        return (f"Lékař tuto větu ověřil jako {STEP_CZ(e['step'])}{when}. Systém ji od té doby používá ve všech "
                "případech se stejnou větou a podobné věty pozná i jeho model podle významu.")
    if src == "význam":
        return (f"Věta má podobný význam jako ověřený příklad „{e.get('proto') or ''}“ "
                f"(shoda {round((e.get('score') or 0) * 100)} %).")
    if src == "LLM":
        t = (f"Lokální jazykový model zařadil větu jako „{LLM_CZ.get(e.get('llm_cat'), e.get('llm_cat') or '')}“ "
             f"a opřel se o slova „{e.get('llm_quote') or ''}“.")
        ss = e.get("sem_steps") or []
        if ss and ",".join(ss) != e["step"]:
            t += f" Model podle významu ji četl jako {', '.join(STEP_CZ(x) for x in ss)}; jazykový model to zpřesnil."
        return t
    if e.get("match"):
        return f"Ve větě je výraz „{e['match']}“ ze slovníku pracoviště: {e.get('label', '')}."
    return f"Věta odpovídá pravidlu ze slovníku pracoviště: {e.get('label', '')}."


def distinct(ev):
    seen, out = set(), []
    for e in sorted(ev, key=lambda x: (x["day"] if x["day"] is not None else 999)):
        k = re.sub(r"\d+([,.]\d+)?", "#", e["quote"])
        if k not in seen:
            seen.add(k)
            out.append(e)
    return out


def model_extra(c):
    """věty o léčbě, které našel jen naučený model (druhý názor), ne pravidla"""
    rk = {f"{e['doc']}:{e['start']}:{e['step']}" for e in c["evidence"] if e["kind"] == "treatment"}
    return [m for m in c.get("ml") or [] if f"{m['doc']}:{m['start']}:{m['step']}" not in rk]


# ------------------------------------------------------------------ přehled oddělení
def lexicon_proposals(recs: dict):
    agg = {}
    for cid, rec in recs.items():
        for f in (rec.get("fb") or {}).values():
            kind = None
            if f["v"] == "notcomp":
                kind = "Přidat výjimku: není komplikace"
            elif f["v"] == "misread":
                kind = "Opravit pravidlo: špatně přečteno"
            elif f["v"] == "ok" and f.get("source") != "pravidla":
                kind = "Přidat do slovníku: nový výraz"
            if not kind:
                continue
            key = f"{kind}|{f['step']}|{f['text']}"
            cur = agg.setdefault(key, {"key": key, "kind": kind, "step": f["step"], "text": f["text"], "n": 0,
                                       "cases": set(), "quotes": set()})
            cur["n"] += 1
            cur["cases"].add(cid)
            cur["quotes"].add(f.get("quote") or f["text"])
    return sorted(agg.values(), key=lambda p: -p["n"])


def pending_sentences(cases: dict, recs: dict, lex: Lex):
    m = {}
    for cid, c in cases.items():
        rec = recs.get(cid, {})
        if rec.get("status") in ("confirmed", "corrected"):
            continue
        r = evaluate(c, rec, lex)
        for k in r["modelOnly"]:
            for e in r["facts"][k]["ev"]:
                key = e["step"] + "|" + norm(e["quote"])
                cur = m.setdefault(key, {"key": key, "step": e["step"], "ev": e, "cases": set()})
                cur["cases"].add(cid)
    return sorted(m.values(), key=lambda p: -len(p["cases"]))


# ------------------------------------------------------------------ podobné případy z registru
_SIM = {}


def similar_cases(c: dict, raw_dir: str, labels_path: str, cache_path: str, k: int = 3):
    """TF-IDF nad citacemi důkazů (stejně jako export.add_similar), korpus = všechny XML v data/raw."""
    if not c["evidence"]:
        return []
    if "texts" not in _SIM:
        cp = Path(cache_path)
        if cp.exists():
            _SIM["texts"] = json.loads(cp.read_text(encoding="utf-8"))
        else:
            import cdc_engine as CE
            texts = {}
            for f in sorted(Path(raw_dir).glob("*.xml")):
                try:
                    a = CE.analyse(str(f))
                    texts[a["meta"]["id"]] = " ".join(sorted({e["quote"] for e in a["evidence"]})) or "bez nálezu"
                except Exception:
                    continue
            cp.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
            _SIM["texts"] = texts
        reg = {}
        if Path(labels_path).exists():
            for r in csv.DictReader(open(labels_path, encoding="utf-8"), delimiter=";"):
                reg[r["pseudonym"]] = {"grade": r.get("grade"), "text": r.get("dindo_clavien_raw")}
        _SIM["reg"] = reg
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    ids = [i for i in _SIM["texts"] if i != c["id"]]
    q = " ".join(sorted({e["quote"] for e in c["evidence"]}))
    V = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit([_SIM["texts"][i] for i in ids] + [q])
    S = cosine_similarity(V.transform([q]), V.transform([_SIM["texts"][i] for i in ids]))[0]
    best = S.argsort()[::-1][:k]
    return [{"id": ids[j], "sim": round(float(S[j]), 2), **(_SIM["reg"].get(ids[j]) or {"grade": None, "text": None})}
            for j in best]
