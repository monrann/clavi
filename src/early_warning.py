"""
Včasné varování: jak by systém viděl pacienta DEN PO DNI.

Dokumentace přibývá postupně. Tento modul přehraje hospitalizaci tak, jako by
systém běžel každý den jen nad tím, co už bylo zapsáno:

  grade_by_day()   stupeň CD vypočtený jen z důkazů s datem <= den D
  lab_values()     CRP a leukocyty z denních epikríz
  alerts()         varovné signály: horečka, kolekce, únik, krvácení, CRP/leukocyty
  summary()        kdy se poprvé objevil signál, kdy byla zapsána léčba,
                   kdy je komplikace v propouštěcí zprávě -> o kolik dní dřív varování

Nic se zde neučí – stejná pravidla a stejný strom, jen omezené na čas.
"""
from __future__ import annotations

import re

from common import GRADES
from facts import facts_from_json
from cd_tree import evaluate

CRP_HIGH = 150          # mg/l – po pankreatické operaci je CRP do 2.–3. dne vysoké i bez komplikace
CRP_FROM_DAY = 3
LEU_HIGH = 15.0         # ×10^9/l
RETROSPECTIVE = {"INP.ZaverecnaZprava"}


def lab_values(case: dict) -> list[dict]:
    rows = []
    for d in case["documents"]:
        if d["phase"] != "post_op" or d["doc_type"] != "INP.Epikriza" or d["day"] is None:
            continue
        txt = " ".join(l["text"] for l in d["lines"])
        m = re.search(r"CRP (\d+)", txt)
        if m:
            rows.append({"den": d["day"], "lab": "CRP", "hodnota": float(m.group(1)), "doc_type": d["doc_type"]})
        m = re.search(r"leu (\d+[,.]?\d*)", txt)
        if m:
            rows.append({"den": d["day"], "lab": "Leukocyty", "hodnota": float(m.group(1).replace(",", ".")),
                         "doc_type": d["doc_type"]})
    return rows


def grade_by_day(facts_json: dict, last_day: int | None) -> list[dict]:
    """Stupeň, který by strom dal, kdyby běžel na konci dne D."""
    days = [e["day"] for f in facts_json.values() for e in f["evidence"] if e["day"] is not None]
    end = max([d for d in days if d >= 0] + [last_day or 0])
    out = []
    for D in range(0, end + 1):
        fj = {}
        for fid, f in facts_json.items():
            ev = [e for e in f["evidence"] if e["day"] is not None and e["day"] <= D]
            fj[fid] = {**f, "evidence": ev, "present": bool(f["present"] and ev)}
        t = evaluate(facts_from_json(fj))
        out.append({"den": D, "stupeň": t.grade, "úroveň": GRADES.index(t.grade)})
    return out


def alerts(facts_json: dict, case: dict) -> list[dict]:
    """Všechny varovné události (první výskyt každého typu za den)."""
    items, seen = [], set()
    for fid, f in facts_json.items():
        if f["kind"] != "signal" or not f["present"]:
            continue
        for e in f["evidence"]:
            if e["day"] is None or e["day"] < 0 or (fid, e["day"]) in seen:
                continue
            if e["doc_type"] in RETROSPECTIVE:      # shrnutí při propuštění není varování
                continue
            seen.add((fid, e["day"]))
            items.append({"den": e["day"], "signál": f["label"], "zdroj": e["doc_type"], "citace": e["quote"][:180]})
    labs = lab_values(case)
    for r in labs:
        if r["lab"] == "CRP" and r["den"] >= CRP_FROM_DAY and r["hodnota"] >= CRP_HIGH:
            items.append({"den": r["den"], "signál": f"CRP {r['hodnota']:.0f} mg/l (≥ {CRP_HIGH} od {CRP_FROM_DAY}. dne)",
                          "zdroj": r["doc_type"], "citace": f"CRP {r['hodnota']:.0f}"})
        if r["lab"] == "Leukocyty" and r["den"] >= 1 and r["hodnota"] >= LEU_HIGH:
            items.append({"den": r["den"], "signál": f"Leukocyty {r['hodnota']:.1f} (≥ {LEU_HIGH})",
                          "zdroj": r["doc_type"], "citace": f"leu {r['hodnota']}"})
    # vzestup CRP po předchozím poklesu = typický časný znak komplikace
    crp = sorted((r["den"], r["hodnota"]) for r in labs if r["lab"] == "CRP")
    for (d0, v0), (d1, v1) in zip(crp, crp[1:]):
        if d1 >= CRP_FROM_DAY and v1 > v0 * 1.3 and v1 >= 80:
            items.append({"den": d1, "signál": f"Vzestup CRP {v0:.0f} → {v1:.0f}", "zdroj": "INP.Epikriza",
                          "citace": f"CRP {v1:.0f}"})
    return sorted(items, key=lambda x: x["den"])


def summary(facts_json: dict, case: dict, final_grade: str) -> dict:
    disc = case.get("discharge_day")
    timeline = grade_by_day(facts_json, disc)
    al = alerts(facts_json, case)
    first_alert = al[0]["den"] if al else None
    final_lvl = GRADES.index(final_grade)
    first_final = next((r["den"] for r in timeline if r["úroveň"] >= final_lvl), None) if final_lvl > 0 else None
    first_any = next((r["den"] for r in timeline if r["úroveň"] > 0), None)
    return {
        "timeline": timeline,
        "alerts": al,
        "first_alert_day": first_alert,
        "first_complication_day": first_any,          # první den, kdy byla zapsána jakákoli léčba komplikace
        "final_grade_day": first_final,               # první den, kdy strom dosáhl konečného stupně
        "discharge_day": disc,
        "lead_vs_treatment": (first_any - first_alert) if (first_alert is not None and first_any is not None) else None,
        "lead_vs_discharge": (disc - first_alert) if (first_alert is not None and disc is not None
                                                      and final_lvl > 0) else None,
        "false_alarm": bool(al) and final_lvl == 0,
    }
