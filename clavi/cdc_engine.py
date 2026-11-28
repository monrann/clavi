"""CDC engine: transparent Clavien-Dindo grading from hospitalisation XML.

Every decision is a FACT with verbatim evidence (document, day, quote).
The grade is a deterministic function of the facts, so a doctor can
correct a fact and the grade follows. No cloud, no GPU.
"""
import re, os, glob, json
import xml.etree.ElementTree as ET

GRADES = ["0", "I", "II", "IIIa", "IIIb", "IVa", "IVb", "V"]

DOC_LABELS = {
    "INP.Epikriza": "Denní epikríza", "INP.PrijmaciZprava": "Přijímací zpráva",
    "INP.ZaverecnaZprava": "Propouštěcí zpráva", "OPE.Protokol": "Operační protokol",
    "RIS.Nalez": "Zobrazovací nález", "LAB.Metoda": "Laboratoř / mikrobiologie",
    "AMB.Zaznam": "Ambulantní záznam", "PAC.Anamneza": "Anamnéza", "PAC.Alergie": "Alergie",
}

# ---------------------------------------------------------------- lexicon
# Each rule: id, step, label shown to the doctor, regex, optional negative regex
RULES = [
    # V - death
    ("death", "V", "Úmrtí pacienta", r"exitus letalis|Nemocný ZEMŘEL|příčina smrti"),
    # IV - organ support on ICU (organ system in 4th field)
    ("icu_admit", "IV", "Překlad / příjem na ORIM (ARO)", r"(příjem|překlad|předán|převezen)[^.]{0,30}\b(na )?(ORIM|ARO|anesteziologick)"),
    ("org_resp", "IV:plíce", "Umělá plicní ventilace", r"\bUPV\b|intubac|ventilátor|řízen[áé] ventilac", r"spontánní ventilace"),
    ("org_kidney", "IV:ledviny", "Eliminační metoda (CVVHDF / dialýza)", r"CVVHDF|CVVH|hemodialýz|dialýz|eliminační metod", r"CVVHDF ukončena|ukončena eliminační"),
    ("org_circ", "IV:oběh", "Vazopresory / šok", r"noradrenalin|vazopresor[ya]? (?!.*bez)|hemoragický šok|septický šok", r"bez vazopresorů|vysazeny vazopresory"),
    ("mods", "IV:MODS", "Multiorgánové selhání (MODS)", r"\bMODS\b|multiorgánov"),
    # III - procedures
    ("reop", "III:CA", "Reoperace v celkové anestezii", r"relaparotomi[ea]|resutur[ay]|revize rány|v CA revize|relaparotomia|Typ operace : akutní|reoperac|reoperován|znovu operován|v celkové anestezi"),
    ("proc_la", "III:LA", "Výkon v místní anestezii / analgosedaci", r"v LA\b|v analgosedaci|coily v LA|drenáž[^.]{0,40}v LA|v místní(m)? (anestezi|znecitlivění)|v lokální anestezi"),
    ("proc_endo", "III:?", "Endoskopický / intervenční výkon", r"endoskopick[áéý] (hemostáz|ošetřen)|akutní GFS|gastrofibroskopi|hemostáza klip|angiografi[ea][^.]{0,40}embolizac|zavedena PTD|perkutánní drenáž", r"vhodný k"),
    # II - pharmacological treatment beyond Clavien-Dindo grade I list
    ("atb", "II", "Antibiotická léčba", r"zahájena ATB|ATB terapie|ATB dle (citlivosti|kultivace)|ATB eskalace|pokračuje (somatostatin a )?ATB|vankomycin|Tazocin|Unasyn|Meronem|antibiotick[áéý] (léčb|terapi)|zahájen[ay]? antibiotik", r"ATB profylaxe"),
    ("transf", "II", "Transfuze krevních přípravků", r"TU erymasy|transfuz|erytrocyt[ůy]", r"peroperačně"),
    ("pn", "II", "Parenterální výživa (terapeutická)", r"\bPN\b|parenterální výživ|SmofKabiven", r"doplňkov"),
    ("antiarr", "II", "Antiarytmika", r"amiodaron|Cordarone"),
    ("somato", "II", "Terapeutický somatostatin / oktreotid", r"pokračuje somatostatin|oktreotid", r"preventivní dávka somatostatinu"),
    # I - deviation managed with grade-I measures only
    ("antiemet", "I", "Antiemetika", r"antiemetik"),
    ("antipyr", "I", "Antipyretika", r"antipyretik"),
    ("ions", "I", "Substituce iontů", r"substituc[ea] (KCl|iontů)|zahájena substituce"),
    ("prokin", "I", "Prokinetika", r"prokinetik", r"Zahájena PN"),
    ("bedside", "I", "Ošetření rány u lůžka", r"u lůžka|rozpuštěna kožní sutura|převazy #?x? ?denně"),
    ("bl_drain", "I", "Biochemický únik, drén ponechán", r"biochemický únik|drén ponechán"),
]
FINDINGS = [  # what happened (shown in timeline, not used for the grade itself)
    ("absces", "Absces", r"absces"), ("pistel", "Pankreatická píštěl", r"píštěl"),
    ("insuf", "Insuficience anastomózy", r"insuficience"), ("krvaceni", "Krvácení", r"krvácení|meléna|hemoperitoneum|anemizace"),
    ("pneumonie", "Pneumonie", r"bronchopneumoni|pneumoni"), ("fluidothorax", "Fluidothorax", r"fluidothorax"),
    ("ileus", "Ileus", r"ileus|hladinky"), ("dge", "Porucha evakuace žaludku", r"evakuace žaludku|perorálně jen čaj"),
    ("fis", "Fibrilace síní", r"\bFiS\b|fibrilace síní"), ("cdiff", "Kolitida C. difficile", r"difficile"),
    ("imc", "Infekce močových cest", r"dysuri|nitrity"), ("rana", "Komplikace rány", r"hnisav|serom|dehiscence"),
    ("ledviny", "Akutní renální selhání", r"oligurie"), ("ionty", "Iontová dysbalance", r"hypokalémie"),
    ("teplota", "Subfebrilie / febrilie", r"subfebrilie \d|febrilie \d|večer subfebrilie"),
    ("nauzea", "Nauzea / zvracení", r"nauzea|zvracen"), ("leak", "Únik z drénu", r"biochemický únik|biliární leak"),
    ("sok", "Šok", r"šok"),
]

def day_of(s):
    m = re.match(r"D([+-]\d+)", s or "")
    return int(m.group(1)) if m else None

SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁČĎÉĚÍŇÓŘŠŤÚŮÝŽ0-9])")

def sentences(text):
    """Split into sentences without breaking abbreviations such as 'i.v.' or 'p.o.'; yields (offset, sentence)."""
    for line in re.finditer(r"[^\n]+", text):
        base, chunk, pos = line.start(), line.group(), 0
        for part in SENT_SPLIT.split(chunk):
            i = chunk.find(part, pos)
            s = part.strip()
            if len(s) > 3:
                yield base + i + (len(part) - len(part.lstrip())), s
            pos = i + len(part)

# ---------------------------------------------------------------- parsing
def parse_case(path):
    root = ET.parse(path).getroot()
    op = root.find("Operation")
    pid = os.path.basename(path).split("_")[0]
    docs = []
    for i, d in enumerate(op.findall("Document")):
        text = (d.findtext("Content") or "").strip()
        if not text:
            continue
        ds = d.get("DateStart") or ""
        docs.append({"id": f"d{i}", "type": d.get("TypDokumentu"),
                     "label": DOC_LABELS.get(d.get("TypDokumentu"), d.get("TypDokumentu")),
                     "day": day_of(ds), "time": ds.split(" ")[-1][:5] if " " in ds else "", "text": text})
    docs.sort(key=lambda x: (x["day"] if x["day"] is not None else -999, x["time"]))
    meta = {"id": pid, "op_day": 0, "admit_day": day_of(op.get("DTPrijeti")),
            "discharge_day": day_of(op.get("DTPropusteni")), "dg": op.find("REDCap").get("dg")}
    for d in docs:
        if d["type"] == "OPE.Protokol" and "operation" not in meta:
            m = re.search(r"Název operace :\s*\n(.+)", d["text"]); meta["operation"] = m.group(1).strip() if m else ""
            m = re.search(r"\[(muž|žena), (\d+) let\]", d["text"])
            if m: meta["sex"], meta["age"] = m.group(1), int(m.group(2))
    return meta, docs

def daily_series(docs):
    out = {}
    for d in docs:
        if d["type"] != "INP.Epikriza" or d["day"] is None:
            continue
        t, row = d["text"], {"day": d["day"]}
        for k, p in [("crp", r"CRP (\d+)"), ("leu", r"leu (\d+[,.]?\d*)"), ("hb", r"Hb (\d+)")]:
            m = re.search(p, t)
            if m: row[k] = float(m.group(1).replace(",", "."))
        m = re.search(r"\b(afebrilní|subfebrilní|febrilní)", t); row["temp"] = m.group(1) if m else None
        m = re.search(r"Pobyt: ([^.]+)\.", t); row["ward"] = m.group(1).strip() if m else None
        out[d["day"]] = row
    return [out[k] for k in sorted(out)]

# ---------------------------------------------------------------- evidence
def find_evidence(docs, op_day=0):
    ev = []
    for d in docs:
        if d["day"] is None or d["day"] < op_day:
            continue
        is_index_op = d["type"] == "OPE.Protokol" and d["day"] == op_day and "akutní" not in d["text"]
        text = d["text"]
        if d["type"] == "INP.ZaverecnaZprava":   # use only the course section, not family history
            text = text.split("[ Ostatní údaje")[0]
        for off, s in sentences(text):
            for rid, step, label, pat, *neg in RULES:
                if is_index_op and step != "V":
                    continue  # the planned operation itself is not a complication
                m = re.search(pat, s, re.I)
                if m and not (neg and re.search(neg[0], s, re.I)):
                    ev.append({"rule": rid, "step": step, "label": label, "doc": d["id"], "doc_label": d["label"],
                               "day": d["day"], "quote": s, "start": off, "end": off + len(s), "kind": "treatment",
                               "match": m.group(0), "source": "pravidla"})
            for fid, label, pat in FINDINGS:
                if re.search(pat, s, re.I) and not is_index_op and d["type"] != "INP.ZaverecnaZprava":
                    ev.append({"rule": fid, "step": "finding", "label": label, "doc": d["id"], "doc_label": d["label"],
                               "day": d["day"], "quote": s, "start": off, "end": off + len(s), "kind": "finding"})
    # verify every quote really exists in its document (citation correctness by construction)
    by_id = {d["id"]: d["text"] for d in docs}
    ev = [e for e in ev if by_id[e["doc"]][e["start"]:e["end"]] == e["quote"]]
    # deduplicate identical rule+quote
    seen, out = set(), []
    for e in ev:
        k = (e["rule"], e["doc"], e["start"])
        if k not in seen:
            seen.add(k); out.append(e)
    return out

# ---------------------------------------------------------------- facts -> grade
def build_facts(ev):
    """Facts = the questions of the Clavien-Dindo decision tree, each with evidence and a state."""
    has = lambda pred: [e for e in ev if e["kind"] == "treatment" and pred(e)]
    organs = sorted({e["step"].split(":")[1] for e in ev if e["step"].startswith("IV:") and e["step"] != "IV:MODS"})
    mods = has(lambda e: e["step"] == "IV:MODS")
    icu = has(lambda e: e["rule"] == "icu_admit")
    facts = [
        {"id": "death", "q": "Zemřel pacient během hospitalizace?", "value": bool(has(lambda e: e["step"] == "V")),
         "evidence": has(lambda e: e["step"] == "V")},
        {"id": "organ_failure", "q": "Selhání orgánu s orgánovou podporou na JIP/ORIM?",
         "value": bool(organs or mods), "evidence": icu + has(lambda e: e["step"].startswith("IV:"))},
        {"id": "multi_organ", "q": "Selhává více než jeden orgán?",
         "value": len(organs) >= 2 or bool(mods), "detail": organs, "evidence": mods + has(lambda e: e["step"].startswith("IV:") and e["step"] != "IV:MODS")},
        {"id": "procedure", "q": "Byl nutný chirurgický, endoskopický nebo radiologický zákrok?",
         "value": bool(has(lambda e: e["step"].startswith("III"))), "evidence": has(lambda e: e["step"].startswith("III"))},
        {"id": "general_anaesthesia", "q": "Proběhl zákrok v celkové anestezii?",
         "value": True if has(lambda e: e["step"] == "III:CA") else (False if has(lambda e: e["step"] == "III:LA") else None),
         "evidence": has(lambda e: e["step"] in ("III:CA", "III:LA"))},
        {"id": "drugs", "q": "Byla nutná léčba nad rámec stupně I (ATB, transfuze, PN, …)?",
         "value": bool(has(lambda e: e["step"] == "II")), "evidence": has(lambda e: e["step"] == "II")},
        {"id": "deviation", "q": "Odchylka od běžného průběhu řešená jen základními opatřeními?",
         "value": bool(has(lambda e: e["step"] == "I")), "evidence": has(lambda e: e["step"] == "I")},
    ]
    return facts

def grade_from_facts(facts):
    """Deterministic Clavien-Dindo tree. Returns (grade, path, uncertain_alternatives)."""
    f = {x["id"]: x["value"] for x in facts}
    path = []
    if f["death"]:
        return "V", ["death"], []
    path.append("death")
    if f["organ_failure"]:
        path.append("organ_failure")
        return ("IVb" if f["multi_organ"] else "IVa"), path + ["multi_organ"], []
    path.append("organ_failure")
    if f["procedure"]:
        path += ["procedure", "general_anaesthesia"]
        if f["general_anaesthesia"] is None:
            return "IIIa", path, ["IIIb"]          # anaesthesia not documented -> ask the doctor
        return ("IIIb" if f["general_anaesthesia"] else "IIIa"), path, []
    path.append("procedure")
    if f["drugs"]:
        return "II", path + ["drugs"], []
    path.append("drugs")
    if f["deviation"]:
        return "I", path + ["deviation"], []
    return "0", path + ["deviation"], []

def analyse(path):
    meta, docs = parse_case(path)
    ev = find_evidence(docs)
    facts = build_facts(ev)
    grade, decided_by, alts = grade_from_facts(facts)
    return {"meta": meta, "docs": docs, "series": daily_series(docs), "evidence": ev,
            "facts": facts, "grade": grade, "path": decided_by, "alternatives": alts}

if __name__ == "__main__":
    import sys
    r = analyse(sys.argv[1])
    print(r["meta"]); print("GRADE", r["grade"], "alts", r["alternatives"])
    for f in r["facts"]:
        print(f" {f['id']:20s} {f['value']}  ({len(f['evidence'])} ev)")
        for e in f["evidence"][:3]: print(f"      D{e['day']:+d} {e['doc_label']}: {e['quote'][:110]}")