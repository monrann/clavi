"""Hybridní extrakce: pravidla (vrstva 1) + české porovnání podle významu (vrstva 2) + lokální LLM (vrstva 3).
Všechny vrstvy vytvářejí jen DOKLADY (jaká léčba, jaká citace). Stupeň určuje strom Clavien–Dindo.

Použití (na notebooku):
  python hybrid.py eval   <xml_dir> <labels.csv> --train <xml_dir_pro_prototypy> [--sem MODEL] [--llm MODEL]
  python hybrid.py export <xml_dir> <labels.csv> --train <xml_dir_pro_prototypy> [--sem MODEL] [--llm MODEL] --out app/data.js
Příklady:
  python hybrid.py eval data/restyled labels.csv --train data/synthetic --sem intfloat/multilingual-e5-small
  python hybrid.py eval data/restyled labels.csv --train data/synthetic --sem intfloat/multilingual-e5-small --llm gemma3:12b
"""
import sys, os, re, glob, json, argparse, time, collections
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cdc_engine import parse_case, find_evidence, build_facts, grade_from_facts, GRADES
from treatment_model import case_sentences

TRIGGER = re.compile(r"drén|drenáž|punk|kolekc|absces|krv|transfu|erytro|sál|narkó|anest|intub|ventil|dých|"
                     r"antibiot|ATB|kultiv|výživ|parenter|embol|endosk|klip|ARO|ORIM|JIP|resusc|intenziv|šok|"
                     r"selh|zemř|skonal|exitus|úmrt|katechol|noradren|presor|dialýz|očišť|eliminač|ledvin|revi|"
                     r"reoper|operac|umrtv|znecitl|lokáln|místn|antiemet|antipyret|ion|zvrac|horeč|převaz|rán",
                     re.I)

# stavové řádky, které nikdy nedokládají léčbu: objektivní nález, vitální funkce, nadpisy, plány, údaje o odběru
ROUTINE = re.compile(r"^\s*(obj\.?\s*:|subj\.?\s*:|BT\s*\d|Pobyt\s*:|(Aerobní\s+)?kultivace\s*:|Materiál\s*:|Odebráno\s*:|"
                     r"St\.\s*p\.|OPERACE\s*:|Plán\s*:|Plíce rozvinuté|"
                     r"(Anesteziolog|Operatér|\d\.\s*asistent|Instrumentářka|Název operace|Druh operace|Datum)\s*:)", re.I)

def analgesia_only(sentence):
    from llm_layer import ANALGESIA_ONLY, GRADE1_OTHER
    return bool(ANALGESIA_ONLY.search(sentence)) and not GRADE1_OTHER.search(sentence)

def llm_candidate(sentence):
    return bool(TRIGGER.search(sentence)) and not ROUTINE.match(sentence)

def silver_sentences(xml_dir, ids=None):
    out = []
    for f in sorted(glob.glob(os.path.join(xml_dir, "*.xml"))):
        if ids is not None and os.path.basename(f).split("_")[0] not in ids: continue
        _, docs = parse_case(f)
        lab = collections.defaultdict(set)
        for e in find_evidence(docs):
            if e["kind"] == "treatment": lab[(e["doc"], e["start"])].add(e["step"])
        for s in case_sentences(docs):
            out.append((s["quote"], lab.get((s["doc"], s["start"]), set())))
    return out

_PARSED = {}
def _parsed(path):
    """načtení + pravidla jednou na případ (znovu použito, když se zkouší více prahů)"""
    if path not in _PARSED:
        meta, docs = parse_case(path)
        ev = find_evidence(docs)
        for e in ev: e["source"] = "pravidla"
        covered = {(e["doc"], e["start"]) for e in ev if e["kind"] == "treatment"}
        cands = [s for s in case_sentences(docs) if (s["doc"], s["start"]) not in covered]
        _PARSED[path] = (meta, docs, ev, cands)
    return _PARSED[path]

def analyse_hybrid(path, sem=None, llm=None, threshold=None, knowledge=None):
    meta, docs, ev0, cands = _parsed(path)
    ev = [dict(e) for e in ev0]
    stats = {"candidates": len(cands), "llm_calls": 0}
    if sem and cands:
        for s, (steps, sim, proto) in zip(cands, sem.predict([c["quote"] for c in cands], threshold)):
            if steps == {"I"} and analgesia_only(s["quote"]): continue   # FN Brno: samotná analgetika nejsou stupeň I
            for st in steps:
                ev.append(dict(s, step=st, rule="semantic", label="Významově podobná věta", kind="treatment",
                               source="význam", score=round(sim, 3), proto=proto, vote=round(sem.share(s["quote"], st), 3)))
    if llm:
        # LLM zpřesňuje významovou vrstvu větu po větě:
        #  - LLM pojmenuje léčbu  -> jeho čtení nahradí pro tuto větu čtení podle významu
        #    (rozliší místní a celkovou anestezii, což hledání nejbližšího souseda nedokáže)
        #  - LLM nic neřekne       -> čtení podle významu zůstane (na testovací polovině nemělo falešné poplachy)
        for s in cands:
            if not llm_candidate(s["quote"]): continue      # LLM jen pro klinicky relevantní věty
            steps, quote, raw = llm.steps(s["quote"]); stats["llm_calls"] += 1
            if not steps: continue
            key = (s["doc"], s["start"])
            replaced = [e for e in ev if e.get("source") == "význam" and (e["doc"], e["start"]) == key]
            if replaced:
                stats["llm_overrides"] = stats.get("llm_overrides", 0) + (set(steps) != {e["step"] for e in replaced})
                ev = [e for e in ev if not (e.get("source") == "význam" and (e["doc"], e["start"]) == key)]
            for st in steps:
                ev.append(dict(s, step=st, rule="llm", label="Lokální jazykový model", kind="treatment",
                               source="LLM", llm_cat=raw.get("treatment"), llm_quote=quote,
                               sem_steps=sorted({e["step"] for e in replaced})))
    if knowledge is not None: ev = knowledge.apply(ev, case_sentences(docs))   # verdikty lékařů z dřívějších případů
    g, path_, alts = grade_from_facts(build_facts(ev))
    return {"meta": meta, "docs": docs, "evidence": ev, "grade": g, "alternatives": alts, "stats": stats}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("xml_dir"); ap.add_argument("labels")
    ap.add_argument("--train", required=True, help="složka XML, jejíž věty označené pravidly se stanou prototypy")
    ap.add_argument("--sem", default=None, help="název embedding modelu, nebo 'tfidf' pro test napojení")
    ap.add_argument("--sem-threshold", default="auto",
                    help="číslo, nebo 'auto' = zvolí se na vývojové polovině případů (bez falešných poplachů), vyhodnotí se na druhé polovině")
    ap.add_argument("--llm", default=None, help="model Ollama, např. gemma3:12b")
    ap.add_argument("--limit", type=int, default=0, help="vyhodnotit jen prvních N případů (rychlý test)")
    ap.add_argument("--subset", default=None, choices=["hard", "mini"],
                    help="vyhodnocení jen na TESTOVACÍ polovině: hard = všechny IIIa + všechny I + 10 případů stupně 0; mini = 5 + 5 + 5 (pro pomalé LLM)")
    ap.add_argument("--out", default="app/data.js", help="pro 'export': kam zapsat data aplikace")
    a = ap.parse_args()
    lab = pd.read_csv(a.labels, sep=";"); lab["grade"] = lab["grade"].astype(str)
    if a.limit: lab = lab.head(a.limit)
    sem = llm = None
    if a.sem:
        from semantic_layer import Embedder, SemanticLayer
        emb = Embedder(a.sem, backend="tfidf" if a.sem == "tfidf" else "hf")
        sem = SemanticLayer(emb, threshold=0.8 if a.sem_threshold == "auto" else float(a.sem_threshold)).fit(silver_sentences(a.train))
        print(f"významová vrstva připravena: {len(sem.texts)} prototypů")
    if a.llm:
        from llm_layer import LLMLayer
        llm = LLMLayer(a.llm, cache_path=f"llm_cache_{a.llm.replace(':', '_')}.json")
    if a.cmd == "export":
        from export import load_registry, case_record, write
        reg, cases, t0 = load_registry(a.labels), [], time.time()
        model = None
        try:   # naučený model druhého názoru (nepovinný)
            import joblib
            from treatment_model import TreatmentModel  # noqa: nutné pro načtení modelu (unpickling)
            model = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "treatment_model.joblib"))
        except Exception as e:
            print("model druhého názoru se nenačetl:", e)
        for i, r in enumerate(lab.itertuples()):
            res = analyse_hybrid(os.path.join(a.xml_dir, f"{r.pseudonym}_documents_content.xml"), sem, llm)
            ml = [{k: e[k] for k in ("doc", "day", "quote", "start", "end", "step", "prob")}
                  for e in model.evidence(res["docs"], thr=0.35)] if model else []
            cases.append(case_record(res, reg, ml))
            if i % 25 == 24: print(f"  {i+1}/{len(lab)} případů, {time.time()-t0:.0f}s", flush=True)
        if llm: llm.save()
        write(cases, a.out); return
    from sklearn.metrics import accuracy_score, f1_score
    path = lambda pid: os.path.join(a.xml_dir, f"{pid}_documents_content.xml")
    if sem and a.sem_threshold == "auto":
        # poctivá volba prahu: ladit na sudých případech (vývoj), vyhodnotit na lichých (test)
        dev, test = lab.iloc[0::2], lab.iloc[1::2]
        best = None
        print("volím práh podobnosti na vývojové polovině ...")
        for temp in [0.01, 0.03, 0.1]:          # jak silně nejbližší příklad převáží hlasování
            sem.temp = temp
            for thr in [round(x, 3) for x in np.arange(0.40, 0.975, 0.01)]:
                pred = [analyse_hybrid(path(p), sem, None, thr)["grade"] for p in dev.pseudonym]
                fa = sum(1 for t, q in zip(dev.grade, pred) if t == "0" and q != "0")
                f1 = f1_score(dev.grade, pred, average="macro", labels=GRADES, zero_division=0)
                if fa <= 1 and (best is None or f1 > best[1]): best = (thr, f1, temp)
            print(f"   teplota {temp}: zatím nejlepší práh {best[0] if best else '-'} macroF1 {best[1] if best else 0:.3f}", flush=True)
        sem.thr, sem.temp = (best[0], best[2]) if best else (0.95, 0.02)
        print(f"zvolený práh {sem.thr:.2f}, teplota {sem.temp} (vývoj macroF1 {best[1] if best else float('nan'):.3f}); výsledky níže jsou na TESTOVACÍ half only")
        lab = test
        base = [analyse_hybrid(path(p))["grade"] for p in lab.pseudonym]
        print(f"pro srovnání, jen pravidla na stejné TESTOVACÍ polovině: acc {accuracy_score(lab.grade, base):.3f}  macroF1 "
              f"{f1_score(lab.grade, base, average='macro', labels=GRADES, zero_division=0):.3f}")
    if a.subset:
        if not (sem and a.sem_threshold == "auto"): lab = lab.iloc[1::2]        # vždy testovací polovina
        n = 5 if a.subset == "mini" else 10_000
        lab = pd.concat([lab[lab.grade == "IIIa"].head(n), lab[lab.grade == "I"].head(n),
                         lab[lab.grade == "0"].head(5 if a.subset == "mini" else 10)])
        print(f"podmnožina '{a.subset}': {len(lab)} testovacích případů ({', '.join(f'{g}: {k}' for g, k in lab.grade.value_counts().items())})")
        base = [analyse_hybrid(path(p))["grade"] for p in lab.pseudonym]
        print(f"jen pravidla na této podmnožině: acc {accuracy_score(lab.grade, base):.3f}")
        if sem:
            sp = [analyse_hybrid(path(p), sem)["grade"] for p in lab.pseudonym]
            print(f"pravidla + význam na této podmnožině: acc {accuracy_score(lab.grade, sp):.3f}")
    if llm:
        todo = {llm._key(c["quote"]) for p in lab.pseudonym for c in _parsed(path(p))[3] if llm_candidate(c["quote"])}
        print(f"LLM: {len(todo)} různých vět, {len(todo - set(llm.cache))} zatím není v cache "
              f"(at ~20 s each about {len(todo - set(llm.cache)) * 20 / 60:.0f} min on CPU). Results are cached, a rerun is instant.", flush=True)
    rows, t0, calls = [], time.time(), 0
    for i, r in enumerate(lab.itertuples()):
        res = analyse_hybrid(os.path.join(a.xml_dir, f"{r.pseudonym}_documents_content.xml"), sem, llm)
        calls += res["stats"]["llm_calls"]
        rows.append((r.pseudonym, r.grade, res["grade"]))
        if llm and i % 10 == 9:
            llm.save(); print(f"  {i+1} případů, {llm.misses} nových volání LLM ({calls} vč. cache), {time.time()-t0:.0f}s", flush=True)
        elif not llm and i % 25 == 24:
            print(f"  {i+1}/{len(lab)} případů, {time.time()-t0:.0f}s", flush=True)
    if llm: llm.save()
    df = pd.DataFrame(rows, columns=["id", "true", "pred"])
    name = "rules" + (" + semantic" if sem else "") + (" + LLM" if llm else "")
    print(f"{name}: acc {accuracy_score(df.true, df.pred):.3f}  macroF1 "
          f"{f1_score(df.true, df.pred, average='macro', labels=GRADES, zero_division=0):.3f}  ({len(df)} cases, {time.time()-t0:.0f}s)")
    print(pd.crosstab(df.true, df.pred).reindex(index=GRADES, columns=GRADES, fill_value=0).to_string())
    print("správně podle stupně:", ", ".join(f"{g} {int(((df.true == g) & (df.pred == g)).sum())}/{int((df.true == g).sum())}"
                                         for g in GRADES if (df.true == g).any()))
    df.to_csv(f"hybrid_eval_{name.replace(' + ', '_').replace(' ', '')}.csv", index=False)

if __name__ == "__main__":
    main()
