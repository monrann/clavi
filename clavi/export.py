"""Zapíše app/data.js pro aplikaci lékaře.
  py export.py <xml_dir> <labels.csv> app/data.js            # jen pravidla (rychlé)
Pro pravidla + významovou vrstvu + LLM použijte:  py hybrid.py export ... --out app/data.js
"""
import sys, os, glob, json, csv, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cdc_engine import analyse, daily_series

EV_KEYS = ("rule", "step", "label", "doc", "day", "quote", "start", "end", "kind",
           "source", "match", "score", "proto", "vote", "llm_cat", "llm_quote", "sem_steps", "verified_ts")

def load_registry(labels):
    reg = {}
    if labels and os.path.exists(labels):
        for r in csv.DictReader(open(labels, encoding="utf-8"), delimiter=";"):
            reg[r["pseudonym"]] = {"grade": r["grade"], "text": r["dindo_clavien_raw"]}
    return reg

def case_record(a, reg, ml=None):
    m = a["meta"]
    last = max([d["day"] for d in a["docs"] if d["day"] is not None] + [m.get("discharge_day") or 0])
    return {
        "id": m["id"], "sex": m.get("sex"), "age": m.get("age"), "operation": m.get("operation", ""),
        "dg": m.get("dg"), "admit": m.get("admit_day"), "last": last,
        "docs": [{k: d[k] for k in ("id", "type", "label", "day", "time", "text")} for d in a["docs"]],
        "series": a.get("series") or daily_series(a["docs"]),
        "evidence": [{k: e[k] for k in EV_KEYS if k in e} for e in a["evidence"]],
        "registry": reg.get(m["id"]),
        "ml": ml or [],
    }

def add_similar(cases):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    txt = [" ".join(sorted({e["quote"] for e in c["evidence"]})) or "bez nálezu" for c in cases]
    V = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(txt)
    S = cosine_similarity(V); np.fill_diagonal(S, -1)
    for i, c in enumerate(cases):
        c["similar"] = []
        if not c["evidence"]: continue
        for j in np.argsort(-S[i])[:3]:
            o = cases[j]
            c["similar"].append({"id": o["id"], "sim": round(float(S[i, j]), 2),
                                 "grade": (o["registry"] or {}).get("grade"), "text": (o["registry"] or {}).get("text")})

CALIB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib.json")

def load_calib():
    """parametry pro pravděpodobnosti stupňů naučené pomocí calibrate.py (None -> výchozí hodnoty aplikace)"""
    try: return json.load(open(CALIB_PATH, encoding="utf-8"))
    except Exception: return None

def write(cases, out):
    add_similar(cases)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("window.CASES = "); json.dump(cases, fh, ensure_ascii=False, separators=(",", ":")); fh.write(";\n")
        cal = load_calib()
        if cal: fh.write("window.CALIB = "); json.dump(cal, fh, ensure_ascii=False); fh.write(";\n")
    print("pravděpodobnosti:", "naučené parametry z calib.json" if load_calib() else "výchozí parametry (naučíte je spuštěním calibrate.py)")
    print(len(cases), "případů ->", out, round(os.path.getsize(out) / 1e6, 1), "MB")

if __name__ == "__main__":
    xmldir, labels, out = sys.argv[1], sys.argv[2], sys.argv[3]
    reg = load_registry(labels)
    model = None
    try:
        import joblib
        from treatment_model import TreatmentModel  # noqa: nutné pro načtení modelu (unpickling)
        model = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "treatment_model.joblib"))
    except Exception as e:
        print("model druhého názoru se nenačetl:", e)
    cases = []
    for f in sorted(glob.glob(os.path.join(xmldir, "*.xml"))):
        a = analyse(f)
        ml = [{k: e[k] for k in ("doc", "day", "quote", "start", "end", "step", "prob")} for e in model.evidence(a["docs"], thr=0.35)] if model else []
        cases.append(case_record(a, reg, ml))
    write(cases, out)
