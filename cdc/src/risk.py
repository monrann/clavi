"""
Rizikový profil při příjmu – z předoperační dokumentace (anamnéza, ambulantní záznam, přijímací zpráva).

Nejde o skóre ani o predikci – jen o přehled známých rizikových faktorů s citací,
aby lékař viděl kontext pacienta bez čtení celé anamnézy.
Řádky rodinné anamnézy (RA:) a negace ("bez ikteru") se nepočítají.
"""
from __future__ import annotations

import re

# (id, popisek, regex, funkce -> (hodnota, zvýšené riziko?))
RULES = [
    ("age", "Věk", r"\b(\d{2}) let\b", lambda m: (f"{m.group(1)} let", int(m.group(1)) >= 70)),
    ("asa", "ASA", r"ASA:\s*(\d)", lambda m: (m.group(1), int(m.group(1)) >= 3)),
    ("bmi", "BMI", r"BMI:\s*(\d+[,.]?\d*)",
     lambda m: (m.group(1), float(m.group(1).replace(",", ".")) >= 30)),
    ("diabetes", "Diabetes", r"Diabetes mellitus[^,;.]*|DM ?2\.? typu[^,;.]*",
     lambda m: (m.group(0).replace("Diabetes mellitus", "DM").strip(), True)),
    ("smoker", "Kouření", r"(bývalý |)kuřák", lambda m: ("bývalý kuřák" if m.group(1) else "kuřák", not m.group(1))),
    ("ichs", "ICHS", r"\bICHS\b[^,;]*", lambda m: (m.group(0).strip(), True)),
    ("copd", "CHOPN", r"\bCHOPN\b", lambda m: ("ano", True)),
    ("af", "Fibrilace síní", r"Fibrilace síní[^,;]*", lambda m: (m.group(0).strip(), True)),
    ("anticoag", "Antikoagulace", r"Eliquis|Xarelto|Warfarin|Pradaxa|Lixiana|Clexane",
     lambda m: (m.group(0), True)),
    ("hypertension", "Hypertenze", r"[Hh]ypertenz", lambda m: ("ano", False)),
    ("neoadj", "Neoadjuvantní CHT", r"neoadjuvant\w*\s+CHT[^,;.]*", lambda m: (m.group(0).strip(), False)),
    ("stent", "Biliární stent", r"[Bb]iliární stent", lambda m: ("ano", False)),
    ("jaundice", "Ikterus", r"obstrukční ikterus|subikterus", lambda m: (m.group(0), False)),
]
SKIP = re.compile(r"^\s*RA:|bez ikteru|alkohol neguje", re.I)


def risk_profile(case: dict) -> list[dict]:
    found = {}
    for d in case["documents"]:
        if d["phase"] != "pre_op":
            continue
        for l in d["lines"]:
            t = l["text"]
            if SKIP.search(t) and not re.search(r"kuřák|ASA|BMI", t):
                continue
            for rid, label, rx, fn in RULES:
                if rid in found:
                    continue
                m = re.search(rx, t)
                if not m:
                    continue
                if rid == "age" and not re.search(r"Pacient", t):
                    continue
                value, high = fn(m)
                found[rid] = {"id": rid, "faktor": label, "hodnota": value, "zvýšené riziko": high,
                              "zdroj": d["doc_type"], "citace": t[:160]}
    order = [r[0] for r in RULES]
    return sorted(found.values(), key=lambda x: order.index(x["id"]))
