"""
LLM extraktor faktů (lokální model přes OpenAI-kompatibilní API: Ollama / vLLM).

Vrací STEJNÉ schéma jako facts.py -> cd_tree.evaluate() se nemění.
Každou citaci ověříme proti zdrojovému řádku; fakt bez ověřené citace se zahodí (ochrana proti halucinacím).

Spuštění (Ollama):
  ollama pull qwen3.5:9b          # nebo jiný model
  LLM_URL=http://localhost:11434/v1 LLM_MODEL=qwen3.5:9b python src/llm_extract.py data/raw/SYN-0004_documents_content.xml

POZN.: modul zatím nebyl spuštěn proti reálnému modelu – otestovat na notebooku s Ollamou.
"""
from __future__ import annotations

import difflib
import json
import os
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from preprocess import load_case, compressed_timeline   # noqa: E402
from facts import FACT_RULES, Fact, Evidence, extract_facts   # noqa: E402

LLM_URL = os.environ.get("LLM_URL", "http://localhost:11434/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3.5:9b")

FACT_IDS = [r.fact_id for r in FACT_RULES if r.kind not in ("signal", "routine")]
FACT_HELP = "\n".join(f"- {r.fact_id}: {r.label}" for r in FACT_RULES if r.kind not in ("signal", "routine"))

SYSTEM = f"""Jsi klinický asistent. Čteš časovou osu hospitalizace po operaci (česky).
Tvým úkolem NENÍ určit stupeň Clavien–Dindo. Pouze zjistíš, které z níže uvedených FAKTŮ nastaly
PO indexové operaci, a každý doložíš doslovnou citací.

Fakty:
{FACT_HELP}

Pravidla:
- Plánovaný pooperační pobyt na ORIM/JIP k monitoraci NENÍ icu_unplanned.
- Peroperační transfuze, ATB profylaxe, preventivní somatostatin a doplňková PN se NEPOČÍTAJÍ.
- Jen indikovaný (neprovedený) výkon se nepočítá.
- Symptom bez léčby ("bez nutnosti terapie") není fakt léčby.
- Citace musí být DOSLOVNĚ zkopírovaná z textu a musí uvádět ID řádku v hranatých závorkách, např. "D026:L9".
Odpověz pouze JSON."""

SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "fact_id": {"type": "string", "enum": FACT_IDS},
                "line_id": {"type": "string"},
                "quote": {"type": "string"},
            },
            "required": ["fact_id", "line_id", "quote"]}}},
    "required": ["facts"],
}


def call_llm(timeline: str) -> dict:
    body = {
        "model": LLM_MODEL,
        "temperature": 0,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": timeline}],
        # Ollama i vLLM podporují JSON schema (vynucení validního JSON na úrovni tokenů)
        "response_format": {"type": "json_schema", "json_schema": {"name": "facts", "schema": SCHEMA}},
    }
    req = urllib.request.Request(f"{LLM_URL}/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(json.loads(r.read())["choices"][0]["message"]["content"])


def verify_quote(case: dict, line_id: str, quote: str, min_ratio: float = 0.85) -> tuple[dict, dict] | None:
    """Najde řádek podle ID (nebo kdekoli) a ověří, že citace v něm opravdu je."""
    lid = line_id.strip("[] ")
    for doc in case["documents"]:
        for line in doc["lines"]:
            if not line["line_id"].endswith(lid):
                continue
            if quote in line["text"]:
                return doc, line
            sm = difflib.SequenceMatcher(None, quote, line["text"])
            if sm.find_longest_match(0, len(quote), 0, len(line["text"])).size >= min_ratio * len(quote):
                return doc, line
    return None


def llm_facts(case: dict) -> tuple[dict[str, Fact], list[str]]:
    labels = {r.fact_id: (r.label, r.kind) for r in FACT_RULES}
    facts = {fid: Fact(fid, *labels[fid], False, source="llm") for fid in labels}
    rejected = []
    for item in call_llm(compressed_timeline(case)).get("facts", []):
        hit = verify_quote(case, item["line_id"], item["quote"])
        if not hit or item["fact_id"] not in facts:
            rejected.append(f"neověřená citace: {item}")
            continue
        doc, line = hit
        facts[item["fact_id"]].evidence.append(
            Evidence(doc["doc_id"], line["line_id"], doc["doc_type"], doc["day"], item["quote"]))
    for f in facts.values():
        f.present = bool(f.evidence)
    return facts, rejected


def merge(regex: dict[str, Fact], llm: dict[str, Fact]) -> tuple[dict[str, Fact], list[str]]:
    """Sjednocení: fakt platí, pokud ho najde kterýkoli zdroj; neshody jdou do triage."""
    disagreements, out = [], {}
    for fid, rf in regex.items():
        lf = llm.get(fid)
        if lf is None or rf.kind in ("signal", "routine"):
            out[fid] = rf
            continue
        if rf.present != lf.present:
            disagreements.append(f"{fid}: regex={rf.present}, LLM={lf.present}")
        merged = Fact(fid, rf.label, rf.kind, rf.present or lf.present,
                      rf.evidence + lf.evidence, rf.excluded, source="regex+llm")
        out[fid] = merged
    return out, disagreements


if __name__ == "__main__":
    from cd_tree import evaluate
    case = load_case(Path(sys.argv[1]))
    lf, rej = llm_facts(case)
    merged, dis = merge(extract_facts(case), lf)
    res = evaluate(merged, extra_flags=[f"Neshoda regex/LLM – {d}" for d in dis])
    print("grade:", res.grade, "| status:", res.status)
    print("neshody regex vs LLM:", dis or "žádné")
    print("odmítnuté citace:", len(rej))
