"""
Preprocessing: XML export z NIS -> čistá časová osa hospitalizace (JSON).

Co dělá:
  1. Načte všechny <Document> a převede relativní datum ("D+7 06:49:00", "D+9T10:02:00")
     na den a minutu vůči operaci.
  2. Zahodí prázdné dokumenty, ale zachová metadata (léky z receptů, příjmy na ORIM ...).
  3. Odstraní duplicitní dokumenty (stejný typ + stejný text).
  4. Přiřadí fázi: pre_op / index_op / post_op / follow_up.
  5. Rozdělí text na řádky, každý řádek má stabilní ID (pro citace) a příznak
     `boilerplate` = šablonový řádek bez informační hodnoty (Subj./Obj./BT/Dg. souhrn ...).
     Informativní jsou jen "nové" řádky -> výrazně kratší vstup pro LLM a čistší regexy.

Použití:
  python preprocess.py data/raw data/processed
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path
import xml.etree.ElementTree as ET

DATE_RE = re.compile(r"D([+-]\d+)[ T](\d{1,2}):(\d{2})")

# Typy dokumentů, které popisují stav PŘED operací (jen kontext, ne komplikace)
CONTEXT_TYPES = {"PAC.Anamneza", "PAC.Alergie"}

# Šablonové řádky denních záznamů – nesou jen rutinní stav, ne události.
# Držíme je zvlášť (nemažeme), aby šly zobrazit v UI, ale nejsou zdrojem faktů.
BOILERPLATE_PATTERNS = [
    r"^EPIKRÍZA:\s*D[+-]\d+\s*$",
    r"^Zákl\. dg:",
    r"^Dg\. souhrn:?\s*$",
    r"^Epikríza:\s*$",
    r"^Subj\..*Obj\.:",                 # "Subj. bez obtíží. Obj.: afebrilní, ..."
    r"^BT \d+/\d+, diuréza \d+ ml\.?$",  # bilance bez dalších údajů
    r"^EPIKRÍZA: D\+0 .*Pobyt:",         # kopírovaný řádek s pobytem/plánem (často zastaralý)
    r"^MUDr\.?\s*$",
    r"^PharmDr\.?\s*$",
    r"^S pozdravem\s*$",
    r"^-{10,}$",
]
BOILERPLATE_RE = [re.compile(p) for p in BOILERPLATE_PATTERNS]


def parse_date(s: str | None) -> tuple[int | None, int | None]:
    """'D+7 06:49:00' -> (7, 7*1440+409). Vrací (den, minuta od D+0 00:00)."""
    if not s:
        return None, None
    m = DATE_RE.search(s)
    if not m:
        return None, None
    day, hh, mm = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return day, day * 1440 + hh * 60 + mm


@dataclass
class Line:
    line_id: str
    text: str
    boilerplate: bool


@dataclass
class Doc:
    doc_id: str
    doc_type: str
    reason: str
    day: int | None
    minute: int | None
    phase: str
    note: str
    meta: dict
    lines: list[Line] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(l.text for l in self.lines)


def split_lines(doc_id: str, text: str, diag_lines: set[str]) -> list[Line]:
    out = []
    n = 0
    for raw in text.splitlines():
        t = raw.strip()
        if not t:
            continue
        n += 1
        bp = any(r.search(t) for r in BOILERPLATE_RE) or t in diag_lines
        out.append(Line(f"{doc_id}:L{n}", t, bp))
    return out


def text_from_meta(doc_type: str, meta: dict) -> str:
    """U dokumentů bez textu vyrobíme krátký čitelný popis z metadat."""
    if doc_type == "RCP.Lek":
        return f"Recept: {meta.get('LekNazev','?')} ({meta.get('ATC','')}) {meta.get('Davkovani','')}".strip()
    if doc_type == "INP.HospZprava":
        return (f"Hospitalizační případ: příjem {meta.get('DTPrijeti','?')}, "
                f"propuštění {meta.get('DTPropusteni','?')}, DG {meta.get('DGH','')}")
    if doc_type == "LAB.Zadanka":
        return f"Laboratorní žádanka, odběr {meta.get('DTOdberu','?')}"
    return ""


def phase_of(doc_type: str, day: int | None, is_index_op: bool, discharge_day: int | None) -> str:
    if is_index_op:
        return "index_op"
    if doc_type in CONTEXT_TYPES or day is None or day < 0:
        return "pre_op"
    if discharge_day is not None and day > discharge_day and doc_type.startswith("AMB."):
        return "follow_up"
    return "post_op"


def load_case(path: Path) -> dict:
    root = ET.parse(path).getroot()
    op = root.find("Operation")
    redcap = op.find("REDCap")
    pseudonym = re.search(r"(SYN-\d+)", path.name)
    pseudonym = pseudonym.group(1) if pseudonym else path.stem

    adm_day, _ = parse_date(op.get("DTPrijeti"))
    dis_day, _ = parse_date(op.get("DTPropusteni"))
    # Skutečné propuštění = konec poslední hospitalizační epizody. Hlavička XML uvádí jen první
    # epizodu; při překladu na ORIM vzniká další INP.HospZprava se stejným CisloPripadu.
    for d in op.findall("Document"):
        if d.get("TypDokumentu") == "INP.HospZprava":
            ep_end, _ = parse_date(next((it.text for it in d.findall("Metadata/Item")
                                         if it.get("Key") == "DTPropusteni"), None))
            if ep_end is not None and (dis_day is None or ep_end > dis_day):
                dis_day = ep_end

    # Diagnózy ze "Dg. souhrn" se opakují v každém záznamu -> boilerplate
    raw_docs = op.findall("Document")
    diag_counter: Counter[str] = Counter()
    for d in raw_docs:
        c = (d.findtext("Content") or "")
        if "Dg. souhrn" in c:
            block = c.split("Dg. souhrn:")[1].split("Epikríza:")[0]
            for l in block.splitlines():
                if l.strip():
                    diag_counter[l.strip()] += 1
    diag_lines = {l for l, n in diag_counter.items() if n >= 2}

    docs: list[Doc] = []
    seen: set[tuple[str, str]] = set()
    index_op_found = False
    for i, d in enumerate(raw_docs):
        doc_type = d.get("TypDokumentu", "")
        meta = {it.get("Key"): (it.text or "") for it in d.findall("Metadata/Item")}
        content = (d.findtext("Content") or "").strip()
        note = d.findtext("Note") or ""
        day, minute = parse_date(d.get("DateStart"))

        if not content:
            content = text_from_meta(doc_type, meta)
        if not content:
            continue  # AMB.Karta bez přílohy apod. – nic neříká
        key = (doc_type, re.sub(r"\s+", " ", content))
        if key in seen:
            continue
        seen.add(key)

        # Indexová operace = první operační protokol v den 0
        is_index = doc_type == "OPE.Protokol" and day == 0 and not index_op_found
        if is_index:
            index_op_found = True

        doc_id = f"{pseudonym}/D{i:03d}"
        doc = Doc(doc_id, doc_type, d.get("Reason", ""), day, minute,
                  phase_of(doc_type, day, is_index, dis_day), note, meta)
        doc.lines = split_lines(doc_id, content, diag_lines)
        docs.append(doc)

    docs.sort(key=lambda x: (x.minute if x.minute is not None else -10**9))

    # Hospitalizační epizody: překlady na ORIM vytvářejí nový INP.HospZprava se stejným CisloPripadu
    episodes = [
        {"doc_id": d.doc_id, "from_day": parse_date(d.meta.get("DTPrijeti"))[0],
         "to_day": parse_date(d.meta.get("DTPropusteni"))[0], "reason": d.reason}
        for d in docs if d.doc_type == "INP.HospZprava"
    ]
    last_discharge = dis_day

    return {
        "pseudonym": pseudonym,
        "diagnosis": redcap.get("dg") if redcap is not None else None,
        "admission_day": adm_day,
        "discharge_day": last_discharge,
        "episodes": episodes,
        "documents": [
            {**{k: v for k, v in asdict(d).items() if k != "lines"},
             "lines": [asdict(l) for l in d.lines]}
            for d in docs
        ],
    }


def compressed_timeline(case: dict, include_boilerplate: bool = False) -> str:
    """Krátký textový přehled hospitalizace – vstup pro LLM i 'čtení za 30 s' v UI."""
    out = [f"# {case['pseudonym']}  DG {case['diagnosis']}  hospitalizace D{case['admission_day']}..D+{case['discharge_day']}"]
    for d in case["documents"]:
        if d["phase"] == "pre_op" and d["doc_type"] not in ("AMB.Zaznam",):
            continue
        lines = [l for l in d["lines"] if include_boilerplate or not l["boilerplate"]]
        if not lines:
            continue
        out.append(f"\n## D{d['day']:+d} [{d['doc_type']}] ({d['phase']})")
        out.extend(f"[{l['line_id'].split('/')[-1]}] {l['text']}" for l in lines)
    return "\n".join(out)


def main(src: str, dst: str) -> None:
    src_p, dst_p = Path(src), Path(dst)
    dst_p.mkdir(parents=True, exist_ok=True)
    for f in sorted(src_p.glob("*.xml")):
        case = load_case(f)
        (dst_p / f"{case['pseudonym']}.json").write_text(
            json.dumps(case, ensure_ascii=False, indent=1), encoding="utf-8")
        (dst_p / f"{case['pseudonym']}.timeline.txt").write_text(
            compressed_timeline(case), encoding="utf-8")
        n_lines = sum(len(d["lines"]) for d in case["documents"])
        n_info = sum(1 for d in case["documents"] for l in d["lines"] if not l["boilerplate"])
        print(f"{case['pseudonym']}: {len(case['documents'])} docs, {n_lines} lines, {n_info} informative")


if __name__ == "__main__":
    main(*(sys.argv[1:3] if len(sys.argv) >= 3 else ("data/raw", "data/processed")))
