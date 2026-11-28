"""Vrstva 3: lokální LLM přes Ollama (on-prem, bez cloudu). Jen pro věty, které pravidla nevysvětlila.
LLM nikdy nevrací stupeň: říká jen, JAKOU LÉČBU věta popisuje, s přesnou citací.
Stupeň pak spočítá strom Clavien–Dindo, takže rozhodnutí zůstává transparentní.

Instalace na notebooku:  https://ollama.com  ->  ollama pull <model>   (např. gemma3:12b, qwen2.5:7b)
Model vybírejte podle českého žebříčku BenCzechMark (huggingface.co/spaces/CZLC/BenCzechMark).
"""
import json, re, os, hashlib, urllib.request

LLM_TO_STEPS = {
    "none": set(), "routine_planned_care": set(),
    "grade1_basic_measures": {"I"}, "drug_therapy": {"II"},
    "procedure_local_or_sedation": {"III:LA"}, "procedure_general_anaesthesia": {"III:CA"},
    "procedure_anaesthesia_not_stated": {"III:?"},
    "icu_organ_support": {"IV"}, "death": {"V"},
}
ORGANS = {"lungs": "IV:plíce", "kidneys": "IV:ledviny", "circulation": "IV:oběh"}

SCHEMA = {
    "type": "object",
    "properties": {
        "treatment": {"type": "string", "enum": list(LLM_TO_STEPS)},
        "organs_supported": {"type": "array", "items": {"type": "string", "enum": list(ORGANS)}},
        "evidence": {"type": "string"},
    },
    "required": ["treatment", "organs_supported", "evidence"],
}

SYSTEM = """You read ONE sentence from a Czech surgical hospital record written after an operation.
Decide whether the sentence documents a TREATMENT that was GIVEN because of a postoperative complication. Answer only with JSON.
Most sentences document no such treatment. Answer none unless the sentence says that something was actively done for a problem.
Always none:
- findings, symptoms, vital signs, laboratory values, drain output, imaging descriptions, diagnoses, conclusions, recommendations, plans, indications ("indikována drenáž" = only planned)
- normal course: wound healing, a calm wound check, stable patient, diet tolerated, bowel function restored
- removal or end of something: drain removed (drén extrahován), catheter removed, substitution finished, stitches removed at the planned time
- routine pain relief after surgery, a control CT or a control examination
treatment values:
- none: see above
- routine_planned_care: standard care after every operation: antibiotic prophylaxis, supplementary parenteral nutrition until full enteral intake, ICU stay for monitoring only, thromboprophylaxis, pancreatic enzymes, preventive somatostatin
- grade1_basic_measures: given for a problem: antiemetics, antipyretics, electrolyte correction, prokinetics, opening or partly opening a wound at the bedside, extra wound dressings for a wound problem, physiotherapy for a complication
- drug_therapy: therapeutic antibiotics, blood transfusion, full parenteral nutrition started for a complication, antiarrhythmics, other drugs beyond the basic measures
- procedure_local_or_sedation: drainage, puncture, endoscopy, embolisation or another intervention actually PERFORMED in local anaesthesia or sedation
- procedure_general_anaesthesia: reoperation or an intervention actually PERFORMED in general anaesthesia (celková anestezie, narkóza, CA)
- procedure_anaesthesia_not_stated: an intervention was actually performed but the sentence does not say which anaesthesia
- icu_organ_support: an organ failed and the patient received organ support (ventilation, dialysis, vasopressors)
- death: the patient died
organs_supported: lungs = mechanical ventilation; kidneys = dialysis or continuous renal replacement; circulation = vasopressors or catecholamines for shock. Empty list if none.
evidence: copy the exact words from the sentence that name the treatment (empty string for none)."""

# obecné příklady napsané podle definice Clavien–Dindo (nezkopírované z vyhodnocovacích vět)
FEW_SHOT = [
    ("ATB profylaxe: cefazolin 2 g i.v. při úvodu.", {"treatment": "routine_planned_care", "organs_supported": [], "evidence": "ATB profylaxe"}),
    ("Po drenáži pod CT kontrolou v LA evakuováno 450 ml hnisu.", {"treatment": "procedure_local_or_sedation", "organs_supported": [], "evidence": "drenáži pod CT kontrolou v LA"}),
    ("Relaparotomie v CA, laváž a drenáž dutiny břišní.", {"treatment": "procedure_general_anaesthesia", "organs_supported": [], "evidence": "Relaparotomie v CA"}),
    ("ORIM: na UPV, noradrenalin, CVVHDF pro AKI.", {"treatment": "icu_organ_support", "organs_supported": ["lungs", "circulation", "kidneys"], "evidence": "na UPV, noradrenalin, CVVHDF"}),
    ("Pro zvracení metoklopramid i.v., korekce kalémie.", {"treatment": "grade1_basic_measures", "organs_supported": [], "evidence": "metoklopramid i.v., korekce kalémie"}),
    ("BT 2542/1432, diuréza 1290 ml, afebrilní.", {"treatment": "none", "organs_supported": [], "evidence": ""}),
    ("Močový katétr odstraněn, močí spontánně, bolest v ráně mírná, analgezie dle schématu.", {"treatment": "none", "organs_supported": [], "evidence": ""}),
    ("Na JIP k pooperační monitoraci, bez orgánové podpory.", {"treatment": "routine_planned_care", "organs_supported": [], "evidence": "k pooperační monitoraci"}),
    ("Sonograficky tekutinová kolekce 6 cm, zvážit punkci.", {"treatment": "none", "organs_supported": [], "evidence": ""}),
]
PROMPT_VERSION = hashlib.sha1((SYSTEM + json.dumps(FEW_SHOT, ensure_ascii=False)).encode()).hexdigest()[:8]

# Klinické pravidlo potvrzené FN Brno: "Podání analgetik samo o sobě není důvodem pro stupeň 1."
ANALGESIA_ONLY = re.compile(r"analget|analgez|opioid|tlumen\w* bolest|bolest\w* tlumen", re.I)
GRADE1_OTHER = re.compile(r"antiemet|zvrac|horeč|antipyret|ion|kali|otevř|převaz|rehabil|fyzioter", re.I)

def _canon(t):
    """malá písmena, bez interpunkce, čísla jako #, jednoduché mezery; vrací text a mapu na původní pozice"""
    out, pos = [], []
    prev_space = True
    i = 0
    while i < len(t):
        ch = t[i]
        if ch.isdigit():
            j = i
            while j < len(t) and (t[j].isdigit() or (t[j] in ",." and j + 1 < len(t) and t[j + 1].isdigit())): j += 1
            out.append("#"); pos.append(i); i = j; prev_space = False; continue
        if ch.isalnum():
            out.append(ch.lower()); pos.append(i); prev_space = False
        elif not prev_space:
            out.append(" "); pos.append(i); prev_space = True
        i += 1
    return "".join(out), pos

def locate(quote, sentence, min_cover=0.8):
    """najde citaci LLM ve větě a vrátí pro ni vlastní slova věty ('' pokud ji nenajde)"""
    quote = quote.strip()
    if not quote: return ""
    if quote in sentence: return quote
    import difflib
    cq, _ = _canon(quote); cs, pos = _canon(sentence)
    cq = cq.strip()
    if not cq: return ""
    k = cs.find(cq)
    if k >= 0: a, b = k, k + len(cq)
    else:
        m = difflib.SequenceMatcher(None, cs, cq, autojunk=False)
        blocks = [x for x in m.get_matching_blocks() if x.size >= 3]
        if not blocks or sum(x.size for x in blocks) < min_cover * len(cq): return ""
        a, b = blocks[0].a, blocks[-1].a + blocks[-1].size
        if (b - a) > 1.5 * len(cq): return ""
    start, end = pos[a], (pos[b - 1] + 1 if b - 1 < len(pos) else len(sentence))
    while end < len(sentence) and sentence[end].isalnum(): end += 1
    return sentence[start:end].strip()

class LLMLayer:
    def __init__(self, model="gemma3:12b", host="http://localhost:11434", cache_path="llm_cache.json", timeout=120):
        self.model, self.host, self.timeout, self.cache_path = model, host, timeout, cache_path
        try:
            self.cache = json.load(open(cache_path, encoding="utf-8"))
        except Exception:
            self.cache = {}
        self.misses = 0   # skutečná volání LLM (věty, které nejsou v cache)
        self.errors = 0
        self.verbose = True

    def _key(self, s):
        return hashlib.sha1((self.model + "|" + PROMPT_VERSION + "|" + re.sub(r"\d+([,.]\d+)?", "#", s)).encode()).hexdigest()

    def _call(self, sentence):
        msgs = [{"role": "system", "content": SYSTEM}]
        for q, a in FEW_SHOT:
            msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(a, ensure_ascii=False)}]
        msgs.append({"role": "user", "content": sentence})
        body = json.dumps({"model": self.model, "messages": msgs, "stream": False, "format": SCHEMA,
                           "keep_alive": "30m",
                           "options": {"temperature": 0, "num_ctx": 2048, "num_predict": 120}}).encode()
        req = urllib.request.Request(self.host + "/api/chat", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(json.loads(r.read())["message"]["content"])

    def classify(self, sentence):
        k = self._key(sentence)
        if k not in self.cache:
            import time
            t0 = time.time()
            try:
                self.misses += 1
                self.cache[k] = self._call(sentence)
                if self.verbose:
                    print(f"    LLM #{self.misses}: {time.time()-t0:4.1f}s  {self.cache[k].get('treatment'):32s} {sentence[:60]}", flush=True)
            except Exception as e:
                self.errors += 1
                print(f"    CHYBA LLM po {time.time()-t0:.0f}s: {e}", flush=True)
                if self.errors >= 3:
                    raise SystemExit("LLM selhal 3×. Běží Ollama a je model stažený? Končím.")
                self.cache[k] = {"treatment": "none", "organs_supported": [], "evidence": "", "error": str(e)}
        return self.cache[k]

    def steps(self, sentence):
        """vrací (kroky, citace_dokladu, surová_odpověď). Citace je vždy doslovný úsek věty:
        citace LLM se vyhledá ve větě (toleruje velikost písmen, interpunkci a čísla, která se mezi záznamy
        liší); pokud ji nelze najít, odpověď se zahodí (správnost citací je zaručena konstrukcí)."""
        r = self.classify(sentence)
        st = set(LLM_TO_STEPS.get(r.get("treatment"), set()))
        if r.get("treatment") == "icu_organ_support":
            st |= {ORGANS[o] for o in r.get("organs_supported", []) if o in ORGANS}
        q = locate(r.get("evidence") or "", sentence) if st else ""
        if st and not q:
            if self.verbose: print(f"    citace LLM ve větě nenalezena, odpověď ignorována: {r.get('evidence')!r}", flush=True)
            st = set()
        if st == {"I"} and ANALGESIA_ONLY.search(q) and not GRADE1_OTHER.search(q):
            st, q = set(), ""          # běžná léčba bolesti sama o sobě není komplikace (potvrdil klinický tým FN Brno, 28. 11. 2026)
        return st, q, r

    def save(self):
        json.dump(self.cache, open(self.cache_path, "w", encoding="utf-8"), ensure_ascii=False)


if __name__ == "__main__":
    # rychlý test:  py llm_layer.py gemma3:4b
    import sys, time
    m = LLMLayer(sys.argv[1] if len(sys.argv) > 1 else "gemma3:4b", cache_path="llm_test_cache.json")
    for s in ["Pacient napojen na dýchací přístroj, sedován.",
              "Na sále v narkóze otevřena dutina břišní, ošetřen zdroj a zavedeny drény.",
              "Pacient afebrilní, oběhově stabilní, břicho klidné."]:
        t = time.time(); st, q, raw = m.steps(s)
        print(f"{time.time()-t:5.1f}s  steps={sorted(st)}  quote={q!r}")
