"""
Ručně kódovaný rozhodovací strom Clavien–Dindo (Dindo 2004).

Vstup: fakty (regex nebo LLM) + volitelné opravy lékaře (overrides).
Výstup: stupeň, cesta stromem (každý uzel: otázka, odpověď, citace), příznaky nejistoty.

Strom se vyhodnocuje CELÝ (všechny uzly), stupeň = nejvyšší uzel s odpovědí ANO.
Díky tomu UI ukáže i "co by bylo, kdyby" a oprava jednoho faktu okamžitě přepočítá stupeň.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict

from facts import Fact, Evidence

GRADES = ["0", "I", "II", "IIIa", "IIIb", "IVa", "IVb", "V"]
GRADE_NUM = {g: i for i, g in enumerate(GRADES)}   # shodné s labels.csv: dindo_clavien

ORGAN_FACTS = ["organ_resp", "organ_circ", "organ_renal", "organ_coag", "organ_liver", "organ_neuro"]
GRADE_I_FACTS = ["antiemetics", "ngs_reinsertion", "prokinetics", "electrolytes", "antipyretics",
                 "diuretics", "bedside_wound", "prolonged_drainage"]
GRADE_II_FACTS = ["therapeutic_atb", "transfusion", "parenteral_nutrition", "therapeutic_somatostatin",
                  "antiarrhythmic", "therapeutic_anticoag"]

# CCI váhy (Slankamenac et al., Ann Surg 2013) – pro Comprehensive Complication Index
CCI_WEIGHTS = {"I": 300, "II": 1750, "IIIa": 4550, "IIIb": 8550, "IVa": 26000, "IVb": 52000}  # V => CCI 100


@dataclass
class Node:
    node_id: str
    grade_if_yes: str
    question: str
    answer: bool
    facts_used: list[str]
    evidence: list[dict]
    explanation: str
    overridden: bool = False


@dataclass
class TreeResult:
    grade: str
    grade_num: int
    path: list[Node]
    decisive_node: str | None
    flags: list[str]
    status: str              # "auto" | "review"
    confidence: str          # "high" | "medium" | "low"
    cci_lower_bound: float

    def to_json(self) -> dict:
        d = asdict(self)
        return d


def _ev(fact: Fact, n: int = 3) -> list[dict]:
    """Nejvýš n důkazů, preferujeme různé dny / dokumenty."""
    out, seen = [], set()
    for e in fact.evidence:
        key = (e.day, e.doc_type)
        if key in seen:
            continue
        seen.add(key)
        out.append(asdict(e))
        if len(out) >= n:
            break
    return out


def _is(facts: dict[str, Fact], fid: str, overrides: dict[str, bool]) -> bool:
    return overrides.get(fid, facts[fid].present)


def _general_anesthesia(e: Evidence) -> bool | None:
    """Anestezie z kontextu konkrétní věty: True = CA, False = LA, None = neuvedeno."""
    if re.search(r"\bv CA\b|celkov\w* anestez|v celkové", e.quote):
        return True
    if re.search(r"\bv LA\b|místní|lokální anestez|analgosedac", e.quote):
        return False
    return None


def evaluate(facts: dict[str, Fact], overrides: dict[str, bool] | None = None,
             extra_flags: list[str] | None = None) -> TreeResult:
    """extra_flags: např. neshody regex vs LLM z llm_extract.merge() -> případ jde do triage."""
    ov = overrides or {}
    path: list[Node] = []
    flags: list[str] = list(extra_flags or [])

    def node(nid, grade, q, ans, used, expl):
        ev = [x for f in used if f in facts and _is(facts, f, ov) for x in _ev(facts[f])]
        path.append(Node(nid, grade, q, ans, used, ev, expl, any(f in ov for f in used)))

    # --- N1: úmrtí
    death = _is(facts, "death", ov)
    node("N1_death", "V", "Zemřel pacient v důsledku komplikace?", death, ["death"],
         "Úmrtí = stupeň V." if death else "Žádná zmínka o úmrtí.")

    # --- N2: orgánové selhání vyžadující intenzivní péči
    organs = [f for f in ORGAN_FACTS if _is(facts, f, ov)]
    mods = _is(facts, "mods", ov)
    icu = _is(facts, "icu_unplanned", ov)
    n_organs = max(len(organs), 2 if mods else 0)
    iv = n_organs >= 1 or icu
    node("N2_icu", "IVa", "Život ohrožující komplikace vyžadující JIP/ORIM (orgánová podpora)?", iv,
         ["icu_unplanned"] + organs + (["mods"] if mods else []),
         (f"Neplánovaná intenzivní péče, selhávající orgány: {n_organs} "
          f"({', '.join(o.replace('organ_', '') for o in organs) or '—'})." if iv
          else "Bez neplánovaného překladu na JIP/ORIM a bez orgánové podpory. "
               "Plánovaná pooperační monitorace se nepočítá."))
    node("N2b_multi", "IVb", "Selhává více než jeden orgán (MODS)?", iv and n_organs >= 2,
         organs + (["mods"] if mods else []),
         f"Počet orgánových selhání: {n_organs}." if iv else "—")
    if icu and n_organs == 0:
        flags.append("Neplánovaná JIP/ORIM bez doložené orgánové podpory – ověřit IVa vs. nižší stupeň.")
    if n_organs >= 1 and not icu:
        flags.append("Orgánová podpora bez doloženého překladu na JIP/ORIM – ověřit.")

    # --- N3: intervence (chirurgická / endoskopická / radiologická)
    reop = _is(facts, "reoperation", ov)
    interv = _is(facts, "intervention_no_ga", ov)
    ga_votes = [_general_anesthesia(e) for f in ("reoperation", "intervention_no_ga")
                if _is(facts, f, ov) for e in facts[f].evidence]
    # Override pro anestezii má přednost před kontextem vět
    if "anesthesia_general" in ov:
        under_ga = ov["anesthesia_general"] and (reop or interv)
    else:
        under_ga = (reop and not (True not in ga_votes and False in ga_votes)) or (True in ga_votes)
    node("N3_intervention", "IIIa", "Vyžádala si komplikace chirurgický, endoskopický nebo radiologický výkon?",
         reop or interv, ["reoperation", "intervention_no_ga"],
         "Doložen výkon (reoperace / drenáž / embolizace / endoskopie)." if (reop or interv)
         else "Žádný výkon po indexové operaci.")
    node("N3b_ga", "IIIb", "Byl výkon proveden v celkové anestezii?", (reop or interv) and under_ga,
         ["reoperation", "anesthesia_general"] if under_ga else ["intervention_no_ga", "anesthesia_local"],
         ("Reoperace / výkon v CA." if under_ga else "Výkon v LA / bez CA (např. pigtail pod CT).")
         if (reop or interv) else "—")
    if reop and None in ga_votes and True not in ga_votes and False not in ga_votes:
        flags.append("Reoperace bez uvedené anestezie – předpokládána CA, ověřit (IIIa vs IIIb).")
    if _is(facts, "sig_indicated_reop", ov) and not (reop or interv):
        flags.append("Výkon byl indikován, ale jeho provedení není v dokumentaci doloženo.")

    # --- N4: farmakoterapie nad rámec povolené (stupeň II)
    ii = [f for f in GRADE_II_FACTS if _is(facts, f, ov)]
    node("N4_drugs", "II", "Byla nutná farmakoterapie nad rámec povolených léků (ATB, transfuze, PN, ...)?",
         bool(ii), ii or GRADE_II_FACTS[:3],
         ("Doloženo: " + ", ".join(facts[f].label for f in ii)) if ii else
         "Bez terapeutických ATB, pooperačních transfuzí ani terapeutické PN. "
         "Peroperační transfuze, ATB profylaxe a doplňková PN se nepočítají.")

    # --- N5: odchylka řešená povoleným režimem (stupeň I)
    i = [f for f in GRADE_I_FACTS if _is(facts, f, ov)]
    node("N5_minor", "I", "Odchylka od normálního průběhu řešená povoleným režimem (antiemetika, ionty, prokinetika…)?",
         bool(i), i or GRADE_I_FACTS[:3],
         ("Doloženo: " + ", ".join(facts[f].label for f in i)) if i else
         "Žádný zásah. Symptomy bez terapie (např. nauzea bez léčby) se nepočítají.")

    # --- stupeň = nejvyšší ANO
    yes = [n for n in path if n.answer]
    grade = max((n.grade_if_yes for n in yes), key=lambda g: GRADE_NUM[g], default="0")
    decisive = next((n.node_id for n in path if n.answer and n.grade_if_yes == grade), None)

    # --- signály bez léčby -> triage
    serious = {"sig_collection": "kolekce/absces", "sig_leak": "píštěl/insuficience",
               "sig_bleeding": "krvácení", "sig_infection": "infekce"}
    if GRADE_NUM[grade] <= GRADE_NUM["I"]:
        for sid, name in serious.items():
            if _is(facts, sid, ov):
                flags.append(f"Zmínka o komplikaci ({name}) bez doložené léčby – ověřit, zda byl stupeň podhodnocen.")

    # --- důvěryhodnost rozhodujícího uzlu
    dec_node = next((n for n in path if n.node_id == decisive), None)
    # počet všech dokladů (vět) u faktů rozhodujícího uzlu; úmrtí/op. protokol jsou samy o sobě silné
    n_ev = sum(len(facts[f].evidence) for f in dec_node.facts_used if f in facts) if dec_node else 0
    if decisive in ("N1_death", "N3b_ga") and n_ev >= 1:
        n_ev = max(n_ev, 2)
    if flags:
        confidence = "low" if len(flags) > 1 else "medium"
    elif grade != "0" and n_ev < 2:
        confidence = "medium"
        flags.append("Rozhodující uzel podložen jen jedním dokladem.")
    else:
        confidence = "high"

    # CCI – dolní odhad: každá "vrstva" stromu s ANO = aspoň jedna komplikace daného stupně
    ans = {n.node_id: n.answer for n in path}
    tiers = []
    if ans["N2_icu"]:
        tiers.append("IVb" if ans["N2b_multi"] else "IVa")
    if ans["N3_intervention"]:
        tiers.append("IIIb" if ans["N3b_ga"] else "IIIa")
    if ans["N4_drugs"]:
        tiers.append("II")
    if ans["N5_minor"]:
        tiers.append("I")
    cci = 100.0 if grade == "V" else round(min(100.0, sum(CCI_WEIGHTS[t] for t in tiers) ** 0.5 / 2), 1)

    return TreeResult(grade, GRADE_NUM[grade], path, decisive, flags,
                      "auto" if confidence == "high" else "review", confidence, cci)
