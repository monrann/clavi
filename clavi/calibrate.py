"""Poctivě naučí 7 parametrů, které převádějí nalezená fakta na pravděpodobnosti stupňů:
fit na vývojové polovině (sudé řádky labels.csv), vyhodnocení na testovací polovině (liché řádky). Zapíše calib.json,
který do aplikace vloží export.py, hybrid.py export a serve.py.

  py calibrate.py data\\restyled labels.csv --train data\\synthetic --sem intfloat/multilingual-e5-large --sem-threshold 0.4
  (s --llm qwen2.5:7b se kalibruje i vrstva LLM; LLM pak běží na obou polovinách)
"""
import sys, os, json, argparse, time
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid import analyse_hybrid, silver_sentences
import probability as pr

ap = argparse.ArgumentParser()
ap.add_argument("xml_dir"); ap.add_argument("labels")
ap.add_argument("--train", required=True)
ap.add_argument("--sem", default=None); ap.add_argument("--sem-threshold", type=float, default=0.4)
ap.add_argument("--sem-temp", type=float, default=None)
ap.add_argument("--llm", default=None)
ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib.json"))
a = ap.parse_args()

lab = pd.read_csv(a.labels, sep=";"); lab["grade"] = lab["grade"].astype(str)
sem = llm = None
if a.sem:
    from semantic_layer import Embedder, SemanticLayer
    sem = SemanticLayer(Embedder(a.sem, backend="tfidf" if a.sem == "tfidf" else "hf"), threshold=a.sem_threshold).fit(silver_sentences(a.train))
    if a.sem_temp is not None: sem.temp = a.sem_temp
if a.llm:
    from llm_layer import LLMLayer
    llm = LLMLayer(a.llm, cache_path=f"llm_cache_{a.llm.replace(':', '_')}.json")

t0 = time.time(); evs = []
for i, p in enumerate(lab.pseudonym):
    evs.append(analyse_hybrid(os.path.join(a.xml_dir, f"{p}_documents_content.xml"), sem, llm)["evidence"])
    if i % 50 == 49:
        print(f"  {i+1}/{len(lab)} případů, {time.time()-t0:.0f}s", flush=True)
        if llm: llm.save()
if llm: llm.save()
truth = list(lab.grade)
dev, test = slice(0, None, 2), slice(1, None, 2)

print("\npřed učením (ručně nastavené výchozí hodnoty):")
pr.report(evs[test], truth[test], pr.DEFAULT, "test")
P = pr.fit(evs[dev], truth[dev])
print("\nnaučeno na vývojové polovině:")
for k in pr.KEYS: print(f"   {k:9s} {P[k]:.3f}")
print("\npo učení, vyhodnoceno jen na TESTOVACÍ polovině:")
pr.report(evs[test], truth[test], P, "test")
P["fitted_on"] = f"{a.xml_dir}, dev half ({len(truth[dev])} cases), sem={a.sem}, threshold={a.sem_threshold}, llm={a.llm}"
json.dump(P, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("\nuloženo", a.out)
