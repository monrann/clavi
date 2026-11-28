"""
Extrakce faktů pro Clavien–Dindo strom (regex vrstva).

Každý fakt = odpověď na jednu otázku stromu ("byla reoperace?", "orgánová podpora?" ...)
a nese seznam důkazů: přesná citace věty + ID dokumentu/řádku + den.
Stejné schéma bude vracet i LLM extraktor (llm_extract.py), takže strom je na zdroji faktů nezávislý.

Lexikon je oddělený od logiky (FACT_RULES) -> pro jinou specializaci stačí doplnit slovník.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

# ---------------------------------------------------------------------------
# Kontextové vylučovače – věty, které vypadají jako komplikace, ale nejsou
# ---------------------------------------------------------------------------
NEG_PERIOP = r"peroperačn"                                   # krev/kultivace během indexové operace
NEG_PROPHYLAXIS = r"profylax|preventivn"                     # ATB profylaxe, preventivní somatostatin
NEG_PLANNED = r"plánovan"                                    # plánovaná monitorace na ORIM
NEG_NOT_DONE = r"indikován|vhodn[ýá] k|zvážit|doporuč|susp\."  # zatím jen indikace / doporučení
NEG_NO_TREATMENT = r"bez nutnosti terapie|bez terapie|bez léčby|odezněl[ao]? spontánně|spontánně odezn"
NEG_ROUTINE_PN = r"doplňkov[áé] PN|do plného zatížení"       # rutinní doplňková PN, ne komplikace

# Řádky anamnézy uvnitř závěrečné zprávy (RA: matka zemřela ... ) a souhrn laboratoří
SKIP_LINE = re.compile(r"^(RA|OA|FA|PSA|FF|PL|Abusus|Operace|Úrazy|Alergie)\s*:|Vst\.\(|^Medikace:|^Dieta:|^Rehabilitace:")
# Lokální negace těsně před nálezem: "bez UPV", "bez podpory"
LOCAL_NEG = re.compile(r"\b(bez|neguje|nebyl[ao]?)\b[^,.;]{0,25}$", re.I)


@dataclass
class FactRule:
    fact_id: str
    label: str              # otázka/popis pro lékaře (UI)
    pattern: str
    exclude: list[str] = field(default_factory=list)
    doc_types: tuple[str, ...] | None = None      # None = všechny typy
    skip_doc_types: tuple[str, ...] = ("RCP.Lek", "RCP.Hlavicka", "PAC.Anamneza", "PAC.Alergie")
    kind: str = "treatment"  # treatment | organ | event | signal | routine
    exclude_prefix: list[str] = field(default_factory=list)  # vylučovač jen TĚSNĚ před nálezem (ne v celé větě)

    @property
    def flags(self) -> int:
        """Léky a léčebné úkony bez ohledu na velikost písmen (Meropenem/meropenem);
        zkratky (v CA, DIC, UPV) zůstávají citlivé na velikost, aby se nepletly s běžnými slovy."""
        return re.I if self.kind == "treatment" else 0


# Organ failure skupiny (pro IVa vs IVb)
ORGAN_RULES = [
    FactRule("organ_resp", "Respirační selhání – UPV / intubace / NIV",
             r"\bUPV\b|intubac|umělá plicní ventilace|řízená ventilace|\bNIV\b|reintubac",
             [r"spontánn"], kind="organ"),
    FactRule("organ_circ", "Oběhové selhání – vazopresory / šok",
             r"noradrenalin|vazopres|katecholamin|dobutamin|septick\w* šok|hemoragick\w* šok",
             [], kind="organ"),
    FactRule("organ_renal", "Renální selhání – eliminační metoda",
             r"CVVHDF|CVVH\b|CRRT|hemodialýz|eliminační metod|akutní renální selhání|\bAKI\b",
             [], kind="organ"),
    FactRule("organ_coag", "Koagulopatie – DIC",
             r"\bDIC\b|diseminovan\w* intravaskulární", [], kind="organ"),
    FactRule("organ_liver", "Jaterní selhání", r"jaterní selhání|hepatální selhání", [], kind="organ"),
    FactRule("organ_neuro", "Neurologické selhání", r"\bGCS\s*[3-8]\b|kóma", [], kind="organ"),
]

FACT_RULES: list[FactRule] = [
    # ---- V
    FactRule("death", "Úmrtí pacienta", r"exitus|ZEMŘEL|\bzemřel[a]?\b|úmrtí|Bezprostřední příčina smrti",
             [], kind="event"),
    # ---- IV
    FactRule("icu_unplanned", "Neplánovaný překlad na JIP/ORIM kvůli komplikaci",
             r"překlad na (ORIM|ARO|KARIM|JIP)|Příjem na (ORIM|ARO|KARIM)|(přeložen|převezen)\w* na (ORIM|ARO|KARIM)",
             [NEG_PLANNED], kind="event",
             # "zpětný překlad na JIP" vyloučit, ale "překlad na ORIM, …, zpět na chirurgii" ponechat
             exclude_prefix=[r"zpětn\w*\s*$"]),
    FactRule("mods", "Multiorgánové selhání (MODS)", r"\bMODS\b|multiorgánov", [], kind="organ"),
    # ---- III
    FactRule("reoperation", "Reoperace / revize na sále",
             r"relaparotom|reoperac|revize dutiny|revisio|resutur|převezen\w* na sál|adheziolýz|hemostáz\w* v CA",
             [NEG_NOT_DONE], kind="event"),
    FactRule("intervention_no_ga", "Intervence bez celkové anestezie (radiologická / endoskopická / punkce)",
             r"pigtail|perkutánn\w* (transhepatáln\w* )?drenáž|drenáž\w* pod (CT|UZ)|CT navigovan\w* \w*\s?drenáž|"
             r"hrudní drenáž|hrudní drén|pleurální punkc|punkce|embolizac|endoskopick\w* (hemostáz|ošetř|výkon)|"
             r"\bPTD\b|perkutánní transhepatáln|\b(akutní )?GFS\b|gastroskopi|hemostáz\w* klip|klipy|aplikace adrenalinu",
             [NEG_NOT_DONE], skip_doc_types=("RCP.Lek", "RCP.Hlavicka", "PAC.Anamneza", "RIS.Nalez"),
             kind="event"),
    FactRule("anesthesia_general", "Výkon v celkové anestezii",
             r"\bv CA\b|celkov\w* anestez|v celkové", [NEG_NOT_DONE], kind="event"),
    FactRule("anesthesia_local", "Výkon v místní anestezii / bez CA",
             r"\bv LA\b|místní anestez|lokální anestez|analgosedac", [NEG_NOT_DONE], kind="event"),
    # ---- II
    FactRule("therapeutic_atb", "Terapeutická antibiotika (ne profylaxe)",
             r"\bATB\b|antibiot|Tazocin|piperacilin|Meronem|meropenem|vankomycin|vancomycin|metronidazol|"
             r"ciprofloxacin|amoxicilin|Augmentin|cefuroxim|ceftriaxon|ceftazidim|klindamycin|gentamicin|"
             r"amikacin|tigecyklin|linezolid|flukonazol|fluconazol|kolistin",
             [NEG_PROPHYLAXIS, NEG_PERIOP, r"při úvodu"], kind="treatment"),
    FactRule("transfusion", "Transfuze krevních derivátů po operaci",
             r"TU erymas|erymas|transfuz|\bEBR\b|mražená plazma|\bMP\b|trombonáplň",
             [NEG_PERIOP], kind="treatment"),
    FactRule("parenteral_nutrition", "Terapeutická parenterální výživa",
             r"\bPN\b|parenterální výživ|SmofKabiven|Kabiven|Olimel|Nutriflex",
             [NEG_ROUTINE_PN], kind="treatment"),
    FactRule("therapeutic_somatostatin", "Terapeutický somatostatin / oktreotid",
             r"somatostatin|oktreotid|Sandostatin", [NEG_PROPHYLAXIS], kind="treatment"),
    FactRule("antiarrhythmic", "Antiarytmika / farmakologická kardioverze",
             r"amiodaron|Cordarone|kardioverz|digoxin|propafenon", [], kind="treatment"),
    FactRule("therapeutic_anticoag", "Terapeutická antikoagulace (TEN)",
             r"terapeutick\w* (dávk\w* )?(LMWH|heparin|antikoagul)|plná antikoagulace", [], kind="treatment"),
    # ---- I (povolené režimy dle CD: antiemetika, antipyretika, analgetika, diuretika, elektrolyty, RHB, rozpuštění rány u lůžka)
    FactRule("antiemetics", "Antiemetika", r"antiemetik|Degan|Torecan|ondansetron|Zofran|metoklopramid|thiethylperazin",
             [], kind="treatment"),
    FactRule("ngs_reinsertion", "Opakované zavedení NGS", r"(opětovně|opakovan\w*|znovu|re-?)\s*zaveden\w* NGS|reinzerce NGS",
             [], kind="treatment"),
    FactRule("prokinetics", "Prokinetika", r"prokinetik|itoprid|Ganaton|neostigmin|Syntostigmin", [], kind="treatment"),
    FactRule("electrolytes", "Substituce iontů", r"substituc\w* (iont|K\b|Mg|draslík|magnez|fosfát)|KCl\b|MgSO",
             [], kind="treatment"),
    FactRule("antipyretics", "Antipyretika", r"antipyretik|paracetamol|Perfalgan", [], kind="treatment"),
    FactRule("diuretics", "Diuretika", r"furosemid|Furon\b|diuretik", [r"bez odpovědi"], kind="treatment"),
    FactRule("bedside_wound", "Rozpuštění rány / převazy u lůžka",
             r"rozpuštění (kožní sutury|rány|stehů|rány u lůžka)|[Rr]ána otevřená|převazy", [], kind="treatment"),
    FactRule("prolonged_drainage", "Prodloužená drenáž / biochemický únik",
             r"biochemick\w* únik|prodloužen\w* drenáž", [], kind="treatment"),
    # ---- Signály (diagnóza bez ohledu na léčbu) – nemění stupeň, slouží k triage a vizualizaci
    FactRule("sig_fever", "Febrilie ≥ 38 °C", r"[Ff]ebrilie 3[89][,.]\d", [], kind="signal"),
    FactRule("sig_collection", "Kolekce / absces", r"absces|kolekce", [r"bez (organizovaných |reziduální )?kolekc"], kind="signal"),
    FactRule("sig_leak", "Píštěl / insuficience anastomózy",
             r"píštěl|insuficienc|únik kontrast|defekt \w*anastomóz|leak",
             [r"bez známek (píštěle|úniku)", r"bez úniku"], kind="signal"),
    FactRule("sig_bleeding", "Krvácení", r"krvácen|hemoragi|anemizac", [r"bez známek krvácení"], kind="signal"),
    FactRule("sig_infection", "Infekce (pneumonie, rána, IMC, C. diff.)",
             r"pneumoni|infekce|infekt|C\. ?difficile|S\. aureus|sepse|septick", [r"bez známek (akutní )?infekce"],
             kind="signal"),
    FactRule("sig_ileus_dge", "Ileus / porucha evakuace žaludku",
             r"\bileus|DGE|porucha evakuace|stagnační|peristaltika neslyšná|plyny neodchází", [], kind="signal"),
    FactRule("sig_nausea", "Nauzea / zvracení", r"nauze|zvrac", [], kind="signal"),
    FactRule("sig_hypotension", "Hypotenze bez vazopresorů – sama o sobě není orgánové selhání",
             r"[Hh]ypotenze \d+/\d+", [], kind="signal"),
    FactRule("sig_resp_support", "Kyslíková podpora (HFNO) – sama o sobě není orgánové selhání",
             r"HFNO|vysokoprůtokov", [], kind="signal"),
    # ---- Rutinní postupy: systém je VIDÍ, ale vědomě nepočítá (vysvětlitelnost pro lékaře)
    FactRule("routine_insulin", "Korekce glykémie inzulinem dle schématu (rutina)",
             r"korekce inzulin|inzulin\w* dle schématu", [], kind="routine"),
    FactRule("routine_fluids", "Doplnění tekutin při nižší diuréze (rutina)",
             r"po doplnění tekutin|doplnění tekutin", [], kind="routine"),
    FactRule("routine_ngs_kept", "NGS ponechána dle zvyklostí (rutina)", r"NGS ponechána", [], kind="routine"),
    FactRule("routine_supp_pn", "Doplňková PN do plného enterálního zatížení (rutina)",
             r"[Dd]oplňkov\w* PN", [], kind="routine"),
    FactRule("routine_periop_tx", "Peroperační transfuze (patří k operaci)", r"[Pp]eroperačně podán\w* .*TU", [],
             kind="routine"),
    FactRule("sig_indicated_reop", "Indikována reoperace/intervence (čeká na provedení)",
             r"[Ii]ndikován\w* (relaparotom|revize|reoperac|\w* ?\w* ?drenáž)", [], kind="signal"),
] + ORGAN_RULES

SENT_SPLIT = re.compile(r"(?<=[.;])\s+(?=[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ])")


@dataclass
class Evidence:
    doc_id: str
    line_id: str
    doc_type: str
    day: int | None
    quote: str
    negated: bool = False
    neg_reason: str | None = None


@dataclass
class Fact:
    fact_id: str
    label: str
    kind: str
    present: bool
    evidence: list[Evidence] = field(default_factory=list)       # pozitivní důkazy
    excluded: list[Evidence] = field(default_factory=list)       # vyloučené zmínky (pro UI: "proč ne")
    source: str = "regex"

    @property
    def first_day(self) -> int | None:
        days = [e.day for e in self.evidence if e.day is not None]
        return min(days) if days else None


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text) if s.strip()]


def extract_facts(case: dict) -> dict[str, Fact]:
    facts = {r.fact_id: Fact(r.fact_id, r.label, r.kind, False) for r in FACT_RULES}
    compiled = [(r, re.compile(r.pattern, r.flags), [re.compile(x, re.I) for x in r.exclude]) for r in FACT_RULES]
    global_neg = {"no_treatment": re.compile(NEG_NO_TREATMENT, re.I)}

    for doc in case["documents"]:
        if doc["phase"] in ("pre_op", "index_op"):
            continue
        for line in doc["lines"]:
            if line["boilerplate"] or SKIP_LINE.search(line["text"]):
                continue
            for sent in _sentences(line["text"]):
                for rule, rx, excl in compiled:
                    if rule.doc_types and doc["doc_type"] not in rule.doc_types:
                        continue
                    if doc["doc_type"] in rule.skip_doc_types:
                        continue
                    m = rx.search(sent)
                    if not m:
                        continue
                    ev = Evidence(doc["doc_id"], line["line_id"], doc["doc_type"], doc["day"], sent)
                    reason = next((x.pattern for x in excl if x.search(sent)), None)
                    if reason is None:
                        reason = next((x for x in rule.exclude_prefix if re.search(x, sent[:m.start()])), None)
                    if reason is None and LOCAL_NEG.search(sent[:m.start()]):
                        reason = "lokální negace (bez …)"
                    if reason is None and rule.kind == "treatment" and global_neg["no_treatment"].search(sent):
                        reason = "bez terapie"
                    if reason:
                        ev.negated, ev.neg_reason = True, reason
                        facts[rule.fact_id].excluded.append(ev)
                    else:
                        facts[rule.fact_id].evidence.append(ev)

    # Reoperace z operačního protokolu (strukturovaně) – silnější než zmínka v textu
    for doc in case["documents"]:
        if doc["doc_type"] == "OPE.Protokol" and doc["phase"] == "post_op":
            name = doc["meta"].get("OperaceNazev", "")
            finding = doc["meta"].get("OperacniNalez", "")
            ev = Evidence(doc["doc_id"], doc["lines"][0]["line_id"] if doc["lines"] else doc["doc_id"],
                          doc["doc_type"], doc["day"],
                          f"Operační protokol: {name} ({doc['meta'].get('OperaceTyp','')}). {finding[:160]}")
            facts["reoperation"].evidence.insert(0, ev)
            if re.search(r"\bv CA\b|celkov", finding + doc.get("lines", [{}])[0].get("text", "")):
                facts["anesthesia_general"].evidence.insert(0, ev)

    for f in facts.values():
        f.present = bool(f.evidence)
    return facts


def facts_to_json(facts: dict[str, Fact]) -> dict:
    return {k: {**asdict(v), "first_day": v.first_day} for k, v in facts.items()}


# ---------------------------------------------------------------------------
# Pomocné funkce pro další vrstvy (klasifikátor vět, dashboard)
# ---------------------------------------------------------------------------
def iter_sentences(case: dict):
    """Všechny informativní věty po operaci: (doc, line, sentence). Stejný filtr jako extract_facts."""
    for doc in case["documents"]:
        if doc["phase"] in ("pre_op", "index_op"):
            continue
        if doc["doc_type"] in ("RCP.Lek", "RCP.Hlavicka", "PAC.Anamneza", "PAC.Alergie"):
            continue
        for line in doc["lines"]:
            if line["boilerplate"] or SKIP_LINE.search(line["text"]):
                continue
            for sent in _sentences(line["text"]):
                yield doc, line, sent


def sentence_fact_labels(sent: str) -> set[str]:
    """Které (ne-signálové) fakty regex v této větě našel jako POZITIVNÍ – štítky pro weak supervision."""
    labels = set()
    for rule in FACT_RULES:
        if rule.kind in ("signal", "routine"):
            continue
        m = re.search(rule.pattern, sent, rule.flags)
        if not m:
            continue
        if any(re.search(x, sent, re.I) for x in rule.exclude):
            continue
        if any(re.search(x, sent[:m.start()]) for x in rule.exclude_prefix):
            continue
        if LOCAL_NEG.search(sent[:m.start()]):
            continue
        if rule.kind == "treatment" and re.search(NEG_NO_TREATMENT, sent, re.I):
            continue
        labels.add(rule.fact_id)
    return labels


def facts_from_json(d: dict) -> dict[str, Fact]:
    """Obnoví objekty Fact z JSON (pro přepočet stromu v dashboardu)."""
    out = {}
    for fid, f in d.items():
        ev = [Evidence(**{k: e[k] for k in Evidence.__dataclass_fields__}) for e in f.get("evidence", [])]
        ex = [Evidence(**{k: e[k] for k in Evidence.__dataclass_fields__}) for e in f.get("excluded", [])]
        out[fid] = Fact(fid, f["label"], f["kind"], f["present"], ev, ex, f.get("source", "regex"))
    return out


# ---------------------------------------------------------------------------
# Samostatné spuštění: načte výstupy preprocess.py (data/processed/*.json)
# a uloží fakty do data/facts/SYN-xxxx.facts.json
#   python3 src/facts.py data/processed data/facts
# ---------------------------------------------------------------------------
def main(src: str = "data/processed", dst: str = "data/facts") -> None:
    import json
    from pathlib import Path

    src_p, dst_p = Path(src), Path(dst)
    dst_p.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in src_p.glob("*.json") if not p.name.endswith(".facts.json"))
    if not files:
        raise SystemExit(f"V {src_p} nejsou žádné *.json – nejdřív spusť preprocess.py")
    for p in files:
        case = json.loads(p.read_text(encoding="utf-8"))
        facts = extract_facts(case)
        out = {"pseudonym": case["pseudonym"], "facts": facts_to_json(facts)}
        (dst_p / f"{case['pseudonym']}.facts.json").write_text(
            json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        found = [fid for fid, f in facts.items() if f.present and f.kind not in ("signal", "routine")]
        signals = [fid for fid, f in facts.items() if f.present and f.kind == "signal"]
        print(f"{case['pseudonym']}: fakty={found or '—'} | signály={signals or '—'}")
    print(f"\nHotovo: {len(files)} případů -> {dst_p}/")


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:3])
