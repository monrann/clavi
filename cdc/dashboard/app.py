"""
Clavi – webová aplikace pro lékaře, přístup 1 (pravidla + rozhodovací strom + ML modely).

    streamlit run dashboard/app.py

Postup:  nahrát XML pacienta  ->  Zpracovat  ->  výsledek + mezivýsledky + grafy + včasné varování
Lékař může měnit parametry hodnocení (okno sledování, zdroj dokumentace) a opravovat fakta;
stupeň se okamžitě přepočítá a oprava se uloží do audit logu.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import load_config, GRADES  # noqa: E402
from analyze import analyze, recompute  # noqa: E402
from cd_tree import ORGAN_FACTS, GRADE_I_FACTS, GRADE_II_FACTS  # noqa: E402
from early_warning import summary as ew_summary, lab_values  # noqa: E402
from risk import risk_profile  # noqa: E402
import registry as REG  # noqa: E402

st.set_page_config(page_title="Clavi", page_icon="🩺", layout="wide")
CFG_PATH = Path(os.environ.get("CDC_CONFIG", ROOT / "config.yaml"))
cfg = load_config(CFG_PATH)
UPLOADS = Path(cfg["paths"]["work"]) / "uploads"
CORR = Path(cfg["paths"]["corrections"])

GRADE_COLOR = {"0": "#2e7d32", "I": "#7cb342", "II": "#fbc02d", "IIIa": "#fb8c00", "IIIb": "#e65100",
               "IVa": "#d32f2f", "IVb": "#8e0000", "V": "#212121"}
GRADE_INK = {"0": "#2b8a3e", "I": "#5c940d", "II": "#a87a00", "IIIa": "#d9480f", "IIIb": "#c2410c",
             "IVa": "#c92a2a", "IVb": "#8e0000", "V": "#212529"}           # tmavší odstín pro text
GRADE_TEXT = {"0": "Bez komplikací", "I": "Povolená léčba (antiemetika, ionty…)", "II": "Léky navíc (ATB, transfuze, PN)",
              "IIIa": "Výkon bez celkové anestezie", "IIIb": "Výkon v celkové anestezii",
              "IVa": "Selhání 1 orgánu, JIP", "IVb": "Selhání více orgánů", "V": "Úmrtí"}
LANES = [("V – úmrtí", ["death"]),
         ("IV – JIP / orgány", ["icu_unplanned", "mods"] + ORGAN_FACTS),
         ("III – výkony", ["reoperation", "intervention_no_ga"]),
         ("II – léky navíc", GRADE_II_FACTS),
         ("I – povolená léčba", GRADE_I_FACTS)]
FACT_GROUPS = {"V – úmrtí": ["death"],
               "IV – intenzivní péče a orgány": ["icu_unplanned", "mods"] + ORGAN_FACTS,
               "III – výkony a anestezie": ["reoperation", "intervention_no_ga", "anesthesia_general", "anesthesia_local"],
               "II – léky nad rámec": GRADE_II_FACTS,
               "I – povolené režimy": GRADE_I_FACTS}
REASONS = ["Chybná citace / fakt v textu není", "Fakt v textu je, systém ho minul",
           "Plánovaný pobyt / rutinní postup", "Událost peroperačně nebo před operací",
           "Anestezie byla jiná", "Jiný důvod (viz poznámka)"]

st.markdown("""
<style>
:root{--blue:#1c7ed6;--blue-d:#1864ab;--blue-l:#e7f5ff;--line:#dee2e6;--muted:#868e96}
/* úvodní pruh */
.hero{background:linear-gradient(120deg,#1c6fc0 0%,#3b8fe0 60%,#74b9f5 100%);color:white;border-radius:16px;
      padding:22px 28px;margin:0 0 18px;box-shadow:none}
.hero .ht{font-size:28px;font-weight:800;letter-spacing:-.3px}
.hero .hs{font-size:15px;opacity:.92;margin-top:4px}
/* kroky */
.steps{display:flex;gap:10px;margin:0 0 18px}
.step{flex:1;padding:12px 16px;border-radius:12px;background:#f1f3f5;color:var(--muted);font-weight:600;
      display:flex;align-items:center;gap:10px}
.step .n{width:26px;height:26px;border-radius:50%;background:#dee2e6;color:white;display:flex;align-items:center;
         justify-content:center;font-size:13px;flex:none}
.step.on{background:var(--blue-l);color:var(--blue-d);border:1px solid #a5d8ff}.step.on .n{background:var(--blue);color:white}
.step.done{background:#d0ebff;color:var(--blue-d)}.step.done .n{background:var(--blue-d)}
/* hotovo */
.done-box{border:1px solid #b2f2bb;background:#ebfbee;border-radius:14px;padding:16px 20px;margin-bottom:10px}
.done-box .dt{font-size:20px;font-weight:700;color:#2b8a3e}
.done-box .ds{color:#495057;font-size:14px;margin-top:4px}
/* výsledek */
.gradecard{border-radius:16px;padding:18px 22px;border:1px solid var(--line);border-left:8px solid;background:white}
.gradecard .g{font-size:60px;font-weight:800;line-height:1.05}
.gradecard .t{font-size:15px;color:#495057}
.scale{display:flex;gap:4px;margin-top:8px}
.scale div{flex:1;text-align:center;padding:8px 0;border-radius:6px;font-weight:700;font-size:14px;
           background:#e9ecef;color:#adb5bd}
.badge{display:inline-block;padding:6px 14px;border-radius:20px;font-weight:700;font-size:15px}
.quote{border-left:4px solid var(--blue);padding:8px 12px;background:#f8f9fa;margin:6px 0;font-size:14px;border-radius:0 8px 8px 0}
.chip{display:inline-block;padding:4px 10px;margin:3px 4px 3px 0;border-radius:16px;font-size:14px;background:#f1f3f5;color:#495057}
.chip.hi{background:#ffe3e3;color:#c92a2a;font-weight:600}
div[data-testid="stMetric"]{background:white;border:1px solid var(--line);border-radius:12px;padding:10px 14px}
div[data-testid="stFileUploader"] section{border:2px dashed #74c0fc;background:var(--blue-l);border-radius:14px;padding:22px}

/* záložky jako tlačítka */
div[data-testid="stTabs"] [role="tablist"]{gap:8px;flex-wrap:wrap;padding:6px 0 10px;border:none;box-shadow:none}
div[data-testid="stTabs"] [role="tablist"]::after,div[data-testid="stTabs"] [role="tablist"]::before{display:none}
div[data-testid="stTabs"] .react-aria-SelectionIndicator{display:none}
div[data-testid="stTab"]{background:#f1f3f5;border:1px solid var(--line);border-radius:10px;padding:10px 18px;
      cursor:pointer;transition:all .15s}
div[data-testid="stTab"] p{font-size:15px;font-weight:600;color:#343a40}
div[data-testid="stTab"]:hover{background:var(--blue-l);border-color:#74c0fc;transform:translateY(-1px)}
div[data-testid="stTab"][aria-selected="true"]{background:var(--blue);border-color:var(--blue);
      box-shadow:0 3px 10px rgba(28,126,214,.3)}
div[data-testid="stTab"][aria-selected="true"] p{color:white}

/* navigace v postranním panelu jako velká tlačítka */
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has([data-testid="stRadio"]),section[data-testid="stSidebar"] [data-testid="stRadio"],section[data-testid="stSidebar"] [data-testid="stRadio"] > div{width:100% !important}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"]{gap:8px;width:100%;display:flex;flex-direction:column}
section[data-testid="stSidebar"] [data-testid="stRadioGroup"] > div{width:100%}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]{width:100%;margin:0;padding:13px 16px;border-radius:12px;
      background:white;border:1px solid var(--line);cursor:pointer;transition:all .15s;box-sizing:border-box}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child{display:none}
section[data-testid="stSidebar"] [data-testid="stRadioOption"] p{font-size:16px;font-weight:600}
section[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover{border-color:#74c0fc;background:var(--blue-l)}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"]{background:var(--blue);border-color:var(--blue);
      box-shadow:0 3px 10px rgba(28,126,214,.3)}
section[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p{color:white}

/* oprava stupně jedním klikem – tlačítka */
[data-testid="stMain"] [data-testid="stRadioGroup"]{gap:6px;flex-wrap:wrap}
[data-testid="stMain"] [data-testid="stRadioOption"]{margin:0;padding:6px 0;border-radius:8px;background:white;
      border:1px solid var(--line);cursor:pointer;min-width:46px;justify-content:center;transition:all .15s}
[data-testid="stMain"] [data-testid="stRadioOption"] > div > div:first-child{display:none}
[data-testid="stMain"] [data-testid="stRadioOption"] > div{width:100%;justify-content:center}
[data-testid="stMain"] [data-testid="stRadioOption"] p{font-weight:700;margin:0 auto;text-align:center}
[data-testid="stMain"] [data-testid="stRadioOption"]:hover{border-color:#74c0fc;background:var(--blue-l)}
[data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"]{background:#343a40;border-color:#343a40}
[data-testid="stMain"] [data-testid="stRadioOption"][data-selected="true"] p{color:white}

/* panel rozhodnutí */
.st-key-decision_box{border:1px solid #d0ebff !important;background:#fbfdff;border-radius:16px !important}
.sec{font-size:22px;font-weight:800;color:#1864ab;margin:4px 0 6px}
.confcard{border-radius:14px;padding:16px 20px;background:white;border:1px solid var(--line)}
.confcard .lab{font-size:14px;color:#495057;font-weight:600}
.confcard .val{font-size:52px;font-weight:800;line-height:1.1}
.confbar{height:12px;border-radius:6px;background:#e9ecef;margin:8px 0 10px;overflow:hidden}
.confbar div{height:100%;border-radius:6px}
.lvl{display:inline-block;padding:3px 12px;border-radius:14px;font-weight:700;font-size:14px;border:1px solid}
.confcard .sm{font-size:14px;color:#495057;margin-top:6px}
div[class*="st-key-confirm_"] button{background:#2f9e44 !important;border:2px solid #2f9e44 !important;color:white !important;
      min-height:64px;width:100%;border-radius:14px !important;box-shadow:0 6px 16px rgba(47,158,68,.35);transition:all .15s}
div[class*="st-key-confirm_"] button p{font-size:20px !important;font-weight:800 !important;color:white !important}
div[class*="st-key-confirm_"] button:hover{background:#37b24d !important;transform:translateY(-1px)}
.confirmed{border-radius:14px;padding:14px 18px;background:#ebfbee;border:2px solid #2f9e44;color:#2b8a3e;font-weight:700;font-size:18px}
</style>""", unsafe_allow_html=True)


# =========================================================================== helpers
def steps_bar(active: int):
    names = ["Nahrát dokumentaci", "Zpracovat", "Výsledek a vysvětlení"]
    html = "".join(f'<div class="step {"on" if i == active else "done" if i < active else ""}">'
                   f'<span class="n">{"✓" if i < active else i + 1}</span>{n}</div>' for i, n in enumerate(names))
    st.markdown(f'<div class="steps">{html}</div>', unsafe_allow_html=True)


def grade_scale(g: str) -> str:
    cells = "".join(
        f'<div style="background:{GRADE_COLOR[x]};color:white">{x}</div>' if x == g else f"<div>{x}</div>"
        for x in GRADES)
    return f'<div class="scale">{cells}</div>'


def tree_dot(tree: dict) -> str:
    """Rozhodovací strom jako diagram; zvýrazněná cesta k výslednému stupni."""
    a = {n["node_id"]: n["answer"] for n in tree["path"]}
    g = tree["grade"]
    chain = [("N1_death", "Zemřel pacient?", "V", None),
             ("N2_icu", "JIP/ORIM s orgánovou\\npodporou?", None, ("N2b_multi", "Selhává více\\nnež 1 orgán?", "IVb", "IVa")),
             ("N3_intervention", "Chirurgický, endoskopický\\nnebo radiologický výkon?", None,
              ("N3b_ga", "V celkové\\nanestezii?", "IIIb", "IIIa")),
             ("N4_drugs", "Léky nad rámec\\n(ATB, transfuze, PN…)?", "II", None),
             ("N5_minor", "Povolená léčba\\n(antiemetika, ionty…)?", "I", None)]
    out = ['digraph{rankdir=TB;bgcolor="transparent";node[fontname="Helvetica",fontsize=11];edge[fontname="Helvetica",fontsize=10];']
    on_path, reached = True, True
    prev = None
    for nid, q, leaf, sub in chain:
        yes = a.get(nid, False)
        fill = "#d3f9d8" if yes else "#f1f3f5"
        pen = "3" if (on_path and reached) else "1"
        out.append(f'{nid}[label="{q}",shape=box,style="rounded,filled",fillcolor="{fill}",penwidth={pen}];')
        if prev:
            col = "#1c7ed6" if on_path else "#ced4da"
            out.append(f'{prev}->{nid}[label="NE",color="{col}",penwidth={3 if on_path else 1}];')
        take_yes = on_path and yes
        if sub:
            sid, sq, ly, ln = sub
            syes = a.get(sid, False)
            out.append(f'{sid}[label="{sq}",shape=box,style="rounded,filled",fillcolor="{"#d3f9d8" if syes else "#f1f3f5"}"];')
            out.append(f'{nid}->{sid}[label="ANO",color="{"#1c7ed6" if take_yes else "#ced4da"}",penwidth={3 if take_yes else 1}];')
            for lg, lab, cond in ((ly, "ANO", syes), (ln, "NE", not syes)):
                hit = take_yes and cond
                out.append(f'L{lg}[label="{lg}",shape=circle,style=filled,fillcolor="{GRADE_COLOR[lg] if hit else "#e9ecef"}",'
                           f'fontcolor="{"white" if hit else "#868e96"}",width=0.6,fixedsize=true];')
                out.append(f'{sid}->L{lg}[label="{lab}",color="{"#1c7ed6" if hit else "#ced4da"}",penwidth={3 if hit else 1}];')
        else:
            hit = take_yes
            out.append(f'L{leaf}[label="{leaf}",shape=circle,style=filled,fillcolor="{GRADE_COLOR[leaf] if hit else "#e9ecef"}",'
                       f'fontcolor="{"white" if hit else "#868e96"}",width=0.6,fixedsize=true];')
            out.append(f'{nid}->L{leaf}[label="ANO",color="{"#1c7ed6" if hit else "#ced4da"}",penwidth={3 if hit else 1}];')
        if take_yes:
            on_path = False
        prev = nid
    hit0 = g == "0"
    out.append(f'L0[label="0",shape=circle,style=filled,fillcolor="{GRADE_COLOR["0"] if hit0 else "#e9ecef"}",'
               f'fontcolor="{"white" if hit0 else "#868e96"}",width=0.6,fixedsize=true];')
    out.append(f'N5_minor->L0[label="NE",color="{"#1c7ed6" if hit0 else "#ced4da"}",penwidth={3 if hit0 else 1}];')
    out.append("}")
    return "".join(out)


def timeline_df(res: dict) -> pd.DataFrame:
    rows = []
    for lane, fids in LANES:
        for fid in fids:
            f = res["facts"].get(fid, {})
            if not f.get("present"):
                continue
            seen = set()
            for e in f["evidence"]:
                if e["day"] is None or (fid, e["day"]) in seen:
                    continue
                seen.add((fid, e["day"]))
                rows.append({"den": e["day"], "vrstva": lane, "událost": f["label"], "citace": e["quote"][:160]})
    for fid, f in res["facts"].items():
        if f["present"] and f["kind"] in ("signal", "routine"):
            lane = "Signály (bez vlivu na stupeň)" if f["kind"] == "signal" else "Rutina (nepočítá se)"
            for e in f["evidence"][:4]:
                rows.append({"den": e["day"], "vrstva": lane, "událost": f["label"], "citace": e["quote"][:160]})
    return pd.DataFrame(rows)


def labs_df(case: dict) -> pd.DataFrame:
    rows = [{"den": r["den"], "hodnota": r["hodnota"] * (10 if r["lab"] == "Leukocyty" else 1),
             "lab": "CRP (mg/l)" if r["lab"] == "CRP" else "Leukocyty ×10"} for r in lab_values(case)]
    return pd.DataFrame(rows)


def risk_chips(risks: list[dict]) -> str:
    return "".join(f'<span class="chip{" hi" if r["zvýšené riziko"] else ""}" title="{r["citace"]}">'
                   f'{r["faktor"]}: {r["hodnota"]}</span>' for r in risks)


def episodes_df(case: dict) -> pd.DataFrame:
    rows = []
    icu_days = {d["day"] for d in case["documents"] if d["doc_type"] == "INP.PrijmaciZprava"
                and any("ORIM" in l["text"] for l in d["lines"])}
    for ep in case["episodes"]:
        if ep["from_day"] is None or ep["to_day"] is None:
            continue
        kind = "ORIM" if ep["from_day"] in icu_days and ep["from_day"] >= 0 else "oddělení / JIP"
        rows.append({"od": max(ep["from_day"], -1), "do": ep["to_day"], "pobyt": kind})
    return pd.DataFrame(rows)


def chart(c):
    try:
        st.altair_chart(c, width="stretch")
    except TypeError:
        st.altair_chart(c, use_container_width=True)


def append_correction(entry: dict):
    CORR.parent.mkdir(parents=True, exist_ok=True)
    with open(CORR, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


def text_report(res: dict) -> str:
    t, d = res["tree"], res["decision"]
    L = [f"Pacient: {res['pseudonym']}", f"Stupeň Clavien–Dindo: {t['grade']} ({GRADE_TEXT[t['grade']]})",
         f"Stav: {d['status']}", f"CCI (dolní odhad): {t['cci_lower_bound']}"]
    c = res.get("confidence")
    if c:
        L += [f"Odhad správnosti: {c['p_correct']:.0%} (jistota {c['level']}), souhlasí {c['n_agree']} z {c['n_models']} modelů",
              f"  {c['basis']}"] + [f"  - {m['název']}: {m['stupeň']}  (P({t['grade']}) = {m['p_navrhu']:.0%})"
                                    for m in c["per_model"]]
    L += ["", "Cesta stromem:"]
    for n in t["path"]:
        L.append(f"  [{'ANO' if n['answer'] else 'ne '}] {n['grade_if_yes']:>4}  {n['question']}")
        for e in (n["evidence"] if n["answer"] else [])[:2]:
            L.append(f"         D{e['day']:+d} {e['doc_type']}: {e['quote']}")
    if d["reasons"]:
        L += ["", "Důvody k posouzení lékařem:"] + [f"  - {r}" for r in d["reasons"]]
    risks = risk_profile(res["case"])
    if risks:
        L += ["", "Rizika při příjmu: " + ", ".join(f"{r['faktor']} {r['hodnota']}" for r in risks)]
    ew = ew_summary(res["facts"], res["case"], t["grade"])
    if ew["alerts"]:
        L += ["", "Včasné varování:"] + [f"  D{a['den']:+d} {a['signál']}" for a in ew["alerts"][:8]]
        if ew["lead_vs_discharge"] is not None:
            L.append(f"  První signál {ew['lead_vs_discharge']} dní před propouštěcí zprávou.")
    return "\n".join(L)


# =========================================================================== sidebar
st.sidebar.title("🩺 Clavi")
# „Jak to funguje“ a „Nastavení modelu“ se přesunuly do dokumentace; jejich funkce zůstávají níže, v menu se nepoužívají
PAGES = ["Analýza pacienta", "Zpracovaní pacienti"]
if st.session_state.get("nav") not in (None, *PAGES):
    st.session_state.nav = PAGES[0]
page = st.sidebar.radio("Stránka", PAGES, label_visibility="collapsed", key="nav")
st.sidebar.markdown("---")
st.sidebar.subheader("Parametry hodnocení")
use_dz = st.sidebar.checkbox("Použít závěrečnou zprávu", value=True,
                             help="Vypnuto = stupeň se odvodí jen z průběžné dokumentace (dekurzy, protokoly, nálezy). "
                                  "Test, zda systém nespoléhá na shrnutí v propouštěcí zprávě.")
show_label = st.sidebar.checkbox("Ukázat expertní štítek (jen pro vyhodnocení)", value=False)
if "doctor_name" not in st.session_state:
    st.session_state.doctor_name = "MUDr. "
user = st.sidebar.text_input("Jméno lékaře (audit log)", key="doctor_name",
                             help="Zapisuje se ke každému potvrzení a opravě v obou režimech.")
OPTIONS = {"window_end_day": None, "use_discharge_summary": use_dz}     # hodnotí se celá hospitalizace


# =========================================================================== PAGE: analysis
LEVEL_COLOR = {"vysoká": "#2f9e44", "střední": "#f08c00", "nízká": "#e03131"}


def decision_panel(res: dict, pid: str, g: str, doc_grade: str | None, overrides: dict, user: str):
    """Jistota výsledku (srovnání modelů) + potvrzení / změna stupně lékařem."""
    conf = res["confidence"]
    ss = st.session_state
    with st.container(border=True, key="decision_box"):
        st.markdown('<div class="sec">Jak jistý je výsledek</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1, 1.25, 1.25])
        with c1:
            col = LEVEL_COLOR[conf["level"]]
            st.markdown(
                f'<div class="confcard"><div class="lab">Odhad správnosti stupně {g}</div>'
                f'<div class="val" style="color:{col}">{conf["p_correct"]:.0%}</div>'
                f'<div class="confbar"><div style="width:{conf["p_correct"] * 100:.0f}%;background:{col}"></div></div>'
                f'<span class="lvl" style="color:{col};border-color:{col};background:{col}14">jistota {conf["level"]}</span>'
                f'<div class="sm">Souhlasí <b>{conf["n_agree"]} z {conf["n_models"]}</b> modelů. '
                f'{"Druhá nejpravděpodobnější možnost: <b>" + conf["alternative"] + "</b>." if conf["alternative"] else ""}</div>'
                f'<div class="sm">{conf["basis"]}</div></div>', unsafe_allow_html=True)
        with c2:
            pm = pd.DataFrame(conf["per_model"])
            pm["výsledek"] = np.where(pm["souhlasí"], "souhlasí", "jiný stupeň")
            pm["popisek"] = pm["stupeň"]
            bars = alt.Chart(pm).mark_bar(cornerRadiusEnd=4, height=18).encode(
                y=alt.Y("název:N", sort=None, title=None, axis=alt.Axis(labelLimit=220, labelFontSize=12)),
                x=alt.X("p_navrhu:Q", title=f"pravděpodobnost stupně {g}", scale=alt.Scale(domain=[0, 1]),
                        axis=alt.Axis(format="%")),
                color=alt.Color("výsledek:N", scale=alt.Scale(domain=["souhlasí", "jiný stupeň"],
                                                               range=["#2f9e44", "#f08c00"]),
                                legend=None),
                tooltip=["název", alt.Tooltip("stupeň", title="stupeň modelu"),
                         alt.Tooltip("p_navrhu", title=f"P({g})", format=".0%"),
                         alt.Tooltip("váha", title="váha (přesnost)", format=".2f")])
            text = alt.Chart(pm).mark_text(align="left", dx=4, fontWeight="bold").encode(
                y=alt.Y("název:N", sort=None), x="p_navrhu:Q", text="popisek:N")
            st.markdown("**Co říká každý model**")
            chart((bars + text).properties(height=34 * len(pm) + 40))
            st.caption("Zelená = model souhlasí se stupněm, oranžová = model navrhuje jiný stupeň (písmeno u sloupce).")
        with c3:
            dist = pd.DataFrame({"stupeň": GRADES, "p": conf["distribution"]})
            dist["navrženo"] = np.where(dist["stupeň"] == g, "navržený stupeň", "ostatní")
            st.markdown("**Všechny modely dohromady**")
            chart(alt.Chart(dist).mark_bar(cornerRadiusEnd=4).encode(
                x=alt.X("stupeň:N", sort=GRADES, title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("p:Q", title="pravděpodobnost", axis=alt.Axis(format="%")),
                color=alt.Color("navrženo:N", scale=alt.Scale(domain=["navržený stupeň", "ostatní"],
                                                               range=["#1c7ed6", "#ced4da"]), legend=None),
                tooltip=["stupeň", alt.Tooltip("p", format=".0%")]).properties(height=230))
            st.caption("Vážený průměr modelů; lepší model (vyšší přesnost na trénovacích datech) má větší váhu.")

        st.markdown('<div class="sec">Rozhodnutí lékaře</div>', unsafe_allow_html=True)
        dec_node = next((n for n in res["tree"]["path"] if n["node_id"] == res["tree"]["decisive_node"]), None)
        st.markdown(f"Systém navrhuje **{g}** – " + (dec_node["explanation"] if dec_node else
                    "v pooperační dokumentaci nebyla nalezena léčba komplikace.")
                    + " Podrobnosti a citace jsou v záložce **Rozhodovací strom**.")
        st.caption("Potvrzení i změna se ukládají do registru pacientů (stránka **Zpracovaní pacienti**) "
                   "a do audit logu, ze kterého se systém učí.")
        a1, a2 = st.columns([1, 1.6])
        with a1:
            if doc_grade:
                st.markdown(f'<div class="confirmed" style="background:#e7f5ff;border-color:#1c7ed6;color:#1864ab">'
                            f'Lékař určil stupeň {doc_grade}</div>', unsafe_allow_html=True)
                if st.button("Vrátit návrh systému", key=f"gr_undo_{pid}"):
                    ss.pop(f"gov_{pid}", None)
                    REG.record_decision(cfg, pid, "undone", None, user.strip())
                    st.rerun()
            elif ss.get(f"ok_{pid}") == g:
                st.markdown(f'<div class="confirmed">✓ Stupeň {g} potvrzen lékařem</div>', unsafe_allow_html=True)
                if st.button("Zrušit potvrzení", key=f"ok_undo_{pid}"):
                    ss.pop(f"ok_{pid}", None)
                    REG.record_decision(cfg, pid, "undone", None, user.strip())
                    st.rerun()
            elif st.button(f"✓ Potvrdit stupeň {g}", key=f"confirm_{pid}"):
                append_correction({"pseudonym": pid, "user": user.strip(),
                                   "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                                   "grade_before": g, "grade_after": g, "overrides": overrides,
                                   "reason": "Potvrzeno", "note": "", "confidence": conf["p_correct"]})
                ss[f"ok_{pid}"] = g
                REG.record_decision(cfg, pid, "confirmed", g, user.strip(), "Potvrzeno", overrides=overrides)
                st.rerun()
        with a2:
            gd = doc_grade or g
            sel = st.radio("…nebo změňte stupeň jedním klikem:", GRADES, index=GRADES.index(gd), horizontal=True,
                           key=f"gr_{pid}_{g}_{doc_grade}")
            if sel != gd:
                r1, r2 = st.columns(2)
                reason_g = r1.selectbox("Proč?", REASONS, key=f"gr_rs_{pid}")
                note_g = r2.text_input("Poznámka", key=f"gr_nt_{pid}")
                if st.button(f"Uložit stupeň {sel}", type="primary", key=f"gr_sv_{pid}"):
                    append_correction({"pseudonym": pid, "user": user.strip(),
                                       "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                                       "grade_before": g, "grade_after": sel, "grade_override": sel,
                                       "overrides": overrides, "reason": reason_g, "note": note_g,
                                       "confidence": conf["p_correct"]})
                    ss[f"gov_{pid}"] = sel
                    ss.pop(f"ok_{pid}", None)
                    REG.record_decision(cfg, pid, "changed", sel, user.strip(), reason_g, note_g, overrides)
                    st.rerun()


def page_analysis():
    st.markdown('<div class="hero"><div class="ht">Klasifikace pooperačních komplikací</div>'
                '<div class="hs">Nahrajte dokumentaci hospitalizace (XML). Systém najde fakta, projde rozhodovací strom '
                'Clavien–Dindo a ukáže, proč došel k danému stupni.</div></div>', unsafe_allow_html=True)
    ss = st.session_state
    ss.setdefault("results", {})
    ss.setdefault("up_n", 0)
    results = ss.results
    adding = ss.get("add_more", False)
    steps_bar(2 if results and not adding else 0)

    # ---- hotovo: shrnutí posledního zpracování + možnost nahrát další soubor
    if results and not adding:
        done = ss.get("last_done", [])
        if done:
            txt = " · ".join(f"{x['pid']} → stupeň {x['grade']}" for x in done)
            tm = sum(x["ms"] for x in done)
            st.markdown(f'<div class="done-box"><div class="dt">✓ Hotovo</div>'
                        f'<div class="ds">Zpracováno: {txt} &nbsp;·&nbsp; {tm:.0f} ms</div></div>',
                        unsafe_allow_html=True)
        for e in ss.get("last_errors", []):
            st.error(e)
        if st.button("+ Nahrát další soubor", type="primary"):
            ss.add_more = True
            st.rerun()
        files = []
    else:
        files = st.file_uploader("Nahrajte XML soubor(y) pacienta", type=["xml"], accept_multiple_files=True,
                                 key=f"up_{ss.up_n}")

    paths = []
    UPLOADS.mkdir(parents=True, exist_ok=True)
    for f in files or []:
        p = UPLOADS / Path(f.name).name
        p.write_bytes(f.getvalue())
        paths.append(p)

    # ---- zpracování
    go = False
    if not results or adding:
        b1, b2, _ = st.columns([1.2, 0.8, 4])
        go = b1.button(f"▶ Zpracovat ({len(paths)} soubor{'ů' if len(paths) != 1 else ''})",
                       type="primary", disabled=not paths)
        if results and b2.button("Zrušit"):
            ss.add_more = False
            st.rerun()
    if go:
        ss.last_done, ss.last_errors = [], []
        with st.status("Zpracovávám…", expanded=True) as status:
            for p in paths:
                st.write(f"**{p.name}**")
                try:
                    r = analyze(p, cfg, options=OPTIONS)
                except Exception as e:
                    st.error(f"Soubor nelze zpracovat: {e}")
                    ss.last_errors.append(f"{p.name}: soubor nelze zpracovat ({e})")
                    continue
                for k, label in (("1_preprocessing", "Předzpracování dokumentace"), ("2_fakty", "Hledání faktů s citacemi"),
                                 ("3_strom", "Rozhodovací strom Clavien–Dindo"), ("4_druhe_nazory", "Nezávislé modely a nejistota")):
                    st.write(f"✓ {label} — {r['timings'][k] * 1000:.0f} ms")
                results[r["pseudonym"]] = {"path": str(p), "result": r, "options": dict(OPTIONS)}
                st.session_state["current"] = r["pseudonym"]
                REG.save_result(cfg, r, str(p))            # trvalé uložení do registru
                restore_doctor_state(r["pseudonym"], r["tree"]["grade"])
                ss.last_done.append({"pid": r["pseudonym"], "grade": r["tree"]["grade"],
                                     "ms": sum(r["timings"].values()) * 1000})
            status.update(label="Hotovo", state="complete", expanded=False)
        ss.up_n += 1                       # nový klíč = prázdné okno pro další soubor
        ss.add_more = False
        st.rerun()

    if not results:
        st.info("Zatím nic nezpracováno. Nahrajte XML soubor a stiskněte **Zpracovat**.")
        return

    # ---- výsledek
    ids = list(results)
    cur = st.session_state.get("current", ids[-1])
    if len(ids) > 1:
        pid = st.selectbox("Výsledek pro pacienta", ids, index=ids.index(cur) if cur in ids else 0)
    else:
        pid = ids[0]
    entry = results[pid]
    if entry["options"] != OPTIONS:                    # lékař změnil parametry -> přepočet
        entry["result"] = analyze(entry["path"], cfg, options=OPTIONS)
        entry["options"] = dict(OPTIONS)
    base = entry["result"]

    # opravy faktů (session)
    okey = f"ov_{pid}"
    st.session_state.setdefault(okey, {})
    overrides = st.session_state[okey]
    res = recompute(base, overrides, cfg) if overrides else base
    t, d = res["tree"], res["decision"]
    g = t["grade"]                                     # stupeň podle stromu (po případných opravách faktů)
    gkey = f"gov_{pid}"
    doc_grade = st.session_state.get(gkey)             # stupeň přímo zvolený lékařem
    gd = doc_grade or g

    # hlavička
    h1, h2 = st.columns([1, 2])
    with h1:
        st.markdown(f'<div class="gradecard" style="border-left-color:{GRADE_COLOR[gd]};background:{GRADE_COLOR[gd]}10">'
                    f'<div class="t">Stupeň Clavien–Dindo{" (lékař)" if doc_grade else ""}</div>'
                    f'<div class="g" style="color:{GRADE_INK[gd]}">{gd}</div>'
                    f'<div class="t">{GRADE_TEXT[gd]}</div></div>', unsafe_allow_html=True)
        if doc_grade:
            st.caption(f"Systém navrhl **{g}**, lékař určil **{doc_grade}**.")
    with h2:
        confirmed = st.session_state.get(f"ok_{pid}") == g and not doc_grade
        status = "corrected" if doc_grade else "confirmed" if confirmed else d["status"]
        badge = {"auto": ("#d3f9d8", "#2b8a3e", "Systém si je jistý"),
                 "review": ("#fff3bf", "#e67700", "Doporučeno posouzení lékařem"),
                 "confirmed": ("#d3f9d8", "#2b8a3e", "✓ Potvrzeno lékařem"),
                 "corrected": ("#d0ebff", "#1864ab", "Upraveno lékařem")}[status]
        st.markdown(f'<span class="badge" style="background:{badge[0]};color:{badge[1]}">{badge[2]}</span>',
                    unsafe_allow_html=True)
        dec = next((n for n in t["path"] if n["node_id"] == t["decisive_node"]), None)
        if dec:
            st.markdown(f"**Proč {g}:** {dec['explanation']}")
            for e in dec["evidence"][:2]:
                st.markdown(f'<div class="quote">D{e["day"]:+d} · {e["doc_type"]} — „{e["quote"]}“</div>',
                            unsafe_allow_html=True)
        else:
            st.markdown("**Proč 0:** v pooperační dokumentaci nebyla nalezena žádná léčba odchylky od normálního průběhu.")
        risks = risk_profile(res["case"])
        if risks:
            st.markdown("**Rizika při příjmu:** " + risk_chips(risks), unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.metric("CCI (dolní odhad)", t["cci_lower_bound"])
        m2.metric("Odhad správnosti", f"{res['confidence']['p_correct']:.0%}")
        m3.metric("Možné stupně (conformal)", ", ".join(res["conformal_set"]) if res["conformal_set"] else "—")
        for r in d["reasons"]:
            st.warning(r, icon="⚠️")
        if show_label and res["label"]:
            ok = "✅ shoda" if res["label"]["grade"] == g else "❌ neshoda"
            st.caption(f"Expertní štítek: **{res['label']['grade']}** ({ok}) — {res['label']['raw']}")

    decision_panel(res, pid, g, doc_grade, overrides, user)

    tabs = st.tabs(["Rozhodovací strom", "Časová osa", "Včasné varování", "Nalezená fakta", "Předzpracování",
                    "Nezávislé modely", "Dokumenty", "Export"])

    # --- strom + opravy
    with tabs[0]:
        left, right = st.columns([1.3, 1])
        with left:
            st.graphviz_chart(tree_dot(t))
            st.caption("Modrá cesta = jak strom došel ke stupni. Zelené uzly = odpověď ANO (i když nejsou na cestě, "
                       "znamená to, že pacient měl i komplikace nižšího stupně).")
            for n in t["path"]:
                if n["answer"] and n["evidence"]:
                    with st.expander(f"{'(upraveno) ' if n['overridden'] else ''}{n['grade_if_yes']} · {n['question']}"):
                        st.caption(n["explanation"])
                        for e in n["evidence"]:
                            st.markdown(f'<div class="quote">D{e["day"]:+d} · {e["doc_type"]} — „{e["quote"]}“</div>',
                                        unsafe_allow_html=True)
        with right:
            st.subheader("Upravit fakta")
            st.caption("Lékař mění **fakt**, ne stupeň. Strom se okamžitě přepočítá.")
            facts = base["facts"]
            new_ov = {}
            for gname, fids in FACT_GROUPS.items():
                with st.expander(gname, expanded=any(facts[f]["present"] or f in overrides for f in fids)):
                    for fid in fids:
                        f = facts[fid]
                        cur_val = overrides.get(fid, f["present"])
                        v = st.checkbox(f"{f['label']}  ·  _{'nalezeno' if f['present'] else 'nenalezeno'}_",
                                        value=cur_val, key=f"cb_{pid}_{fid}")
                        if v != f["present"]:
                            new_ov[fid] = v
            if res["candidates"]:
                st.markdown("**Model navrhuje fakta, která pravidla nenašla:**")
                for c in res["candidates"]:
                    st.markdown(f"• {facts[c['fact_id']]['label']} ({c['prob']:.0%}) — _{c['quote']}_")
            if new_ov != overrides:
                st.session_state[okey] = new_ov
                st.rerun()
            if overrides:
                st.info(f"Původně **{base['tree']['grade']}** → po úpravě **{g}**")
                reason = st.selectbox("Důvod úpravy", REASONS, key=f"rs_{pid}")
                note = st.text_input("Poznámka", key=f"nt_{pid}")
                b1, b2 = st.columns(2)
                if b1.button("💾 Uložit do audit logu", type="primary", key=f"sv_{pid}"):
                    append_correction({"pseudonym": pid, "user": user.strip(),
                                       "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                                       "grade_before": base["tree"]["grade"], "grade_after": g,
                                       "overrides": overrides, "reason": reason, "note": note})
                    REG.record_decision(cfg, pid, "facts_edited", g, user.strip(), reason, note, overrides)
                    st.success("Uloženo do audit logu a registru pacientů.")
                if b2.button("↩ Zrušit úpravy", key=f"rv_{pid}"):
                    st.session_state[okey] = {}
                    for fid in facts:
                        st.session_state.pop(f"cb_{pid}_{fid}", None)
                    st.rerun()
            else:
                st.caption("Pokud fakta sedí, potvrďte stupeň zeleným tlačítkem v panelu **Rozhodnutí lékaře** výše.")

    # --- časová osa
    with tabs[1]:
        df = timeline_df(res)
        ep = episodes_df(res["case"])
        disc = res["case"]["discharge_day"]
        layers = []
        if not ep.empty:
            layers.append(alt.Chart(ep).mark_rect(opacity=0.12).encode(
                x="od:Q", x2="do:Q", color=alt.Color("pobyt:N", scale=alt.Scale(domain=["oddělení / JIP", "ORIM"],
                                                                                 range=["#74c0fc", "#ff6b6b"]),
                                                    legend=alt.Legend(title="Pobyt"))))
        if not df.empty:
            order = [l for l, _ in LANES] + ["Signály (bez vlivu na stupeň)", "Rutina (nepočítá se)"]
            layers.append(alt.Chart(df).mark_circle(size=180, opacity=0.9).encode(
                x=alt.X("den:Q", title="Den po operaci"),
                y=alt.Y("vrstva:N", sort=order, title=None),
                color=alt.Color("vrstva:N", sort=order, legend=None,
                                scale=alt.Scale(domain=order, range=["#212121", "#d32f2f", "#fb8c00", "#fbc02d",
                                                                     "#7cb342", "#868e96", "#ced4da"])),
                tooltip=["den", "událost", "citace"]))
        rules = pd.DataFrame([{"den": 0, "co": "operace"}] + ([{"den": disc, "co": "propuštění"}] if disc else []))
        layers.append(alt.Chart(rules).mark_rule(strokeDash=[4, 4], color="#495057").encode(x="den:Q", tooltip=["co"]))
        if layers:
            st.subheader("Události hospitalizace")
            chart(alt.layer(*layers).properties(height=320))
            st.caption("Každý bod = doložená událost (najeďte myší pro citaci). Barevné pásy = pobyt na oddělení / ORIM.")
        lab = labs_df(res["case"])
        if not lab.empty:
            st.subheader("Laboratoř")
            chart(alt.Chart(lab).mark_line(point=True).encode(
                x=alt.X("den:Q", title="Den po operaci"), y=alt.Y("hodnota:Q", title=None),
                color=alt.Color("lab:N", title=None), tooltip=["den", "lab", "hodnota"]).properties(height=220))
        with st.expander("Celá hospitalizace v kostce (komprimovaný text)"):
            st.text(res["timeline_text"])

    # --- včasné varování
    with tabs[2]:
        ew = ew_summary(res["facts"], res["case"], g)
        st.subheader("Kdy by se rozsvítil alert")
        st.caption("Systém přehraje hospitalizaci den po dni: každý den vidí jen dokumenty, které už byly zapsány.")
        fmt = lambda x: f"D+{x}" if x is not None else "—"
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("První varovný signál", fmt(ew["first_alert_day"]))
        a2.metric("První zapsaná léčba komplikace", fmt(ew["first_complication_day"]))
        a3.metric("Propouštěcí zpráva", fmt(ew["discharge_day"]))
        a4.metric("Varování před propouštěcí zprávou",
                  f"{ew['lead_vs_discharge']} dní" if ew["lead_vs_discharge"] is not None else "—")
        if ew["false_alarm"]:
            st.info("Objevily se signály, ale žádná léčba komplikace nebyla zapsána (stupeň 0). "
                    "Takové případy pomáhají nastavit prahy varování.")
        elif not ew["alerts"] and g != "0":
            st.warning("Komplikace byla zjištěna jen z léčby – v textu nebyl nalezen žádný předchozí varovný signál.")

        tl = pd.DataFrame(ew["timeline"])
        if not tl.empty:
            lbl = "['" + "','".join(GRADES) + "'][datum.value]"
            layers = [alt.Chart(tl).mark_line(interpolate="step-after", strokeWidth=3, color="#1c7ed6").encode(
                x=alt.X("den:Q", title="Den po operaci"),
                y=alt.Y("úroveň:Q", title="Stupeň CD", scale=alt.Scale(domain=[0, 7]),
                        axis=alt.Axis(values=list(range(8)), labelExpr=lbl)),
                tooltip=["den", "stupeň"])]
            if ew["alerts"]:
                al = pd.DataFrame(ew["alerts"]).assign(y=0)
                layers.append(alt.Chart(al).mark_point(shape="triangle-up", size=160, filled=True, color="#e03131")
                              .encode(x="den:Q", y="y:Q", tooltip=["den", "signál", "zdroj", "citace"]))
            if ew["discharge_day"] is not None:
                layers.append(alt.Chart(pd.DataFrame([{"den": ew["discharge_day"], "co": "propouštěcí zpráva"}]))
                              .mark_rule(strokeDash=[4, 4], color="#495057").encode(x="den:Q", tooltip=["co"]))
            chart(alt.layer(*layers).properties(height=260))
            st.caption("Modrá čára = stupeň, který by systém hlásil na konci daného dne. "
                       "Červené trojúhelníky = varovné signály (najeďte myší pro citaci).")

            day = st.slider("Přehrát hospitalizaci: stav na konci dne", 0, int(tl["den"].max()), 0, key=f"ew_d_{pid}")
            row = tl[tl["den"] == day].iloc[0]
            so_far = [a for a in ew["alerts"] if a["den"] <= day]
            st.markdown(f"**D+{day}:** systém by hlásil stupeň **{row['stupeň']}**"
                        + (f" a {len(so_far)} varovných signálů." if so_far else ", bez varovných signálů."))
            for a in so_far[-5:]:
                st.markdown(f'<div class="quote">D+{a["den"]} · {a["signál"]} — „{a["citace"]}“</div>',
                            unsafe_allow_html=True)

        st.subheader("Rizika při příjmu")
        risks = risk_profile(res["case"])
        if risks:
            st.markdown(risk_chips(risks), unsafe_allow_html=True)
            st.caption("Červeně = zvýšené riziko (věk ≥ 70, ASA ≥ 3, BMI ≥ 30, diabetes, kouření, ICHS, CHOPN, "
                       "antikoagulace). Nejde o skóre, jen o přehled s citací z anamnézy.")
            st.dataframe(pd.DataFrame(risks)[["faktor", "hodnota", "zdroj", "citace"]], hide_index=True, width="stretch")
        else:
            st.caption("V předoperační dokumentaci nebyly nalezeny rizikové faktory.")

    # --- fakta
    with tabs[3]:
        rows = []
        for fid, f in res["facts"].items():
            if f["present"] or f["excluded"]:
                rows.append({"fakt": f["label"],
                             "typ": {"signal": "signál", "routine": "rutina"}.get(f["kind"], "léčba / událost"),
                             "nalezeno": "✅" if f["present"] else "—", "citací": len(f["evidence"]),
                             "vyloučeno zmínek": len(f["excluded"]), "první den": f["first_day"]})
        st.subheader("Co systém v dokumentaci našel")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        exc = [{"fakt": f["label"], "den": e["day"], "citace": e["quote"][:150], "proč vyloučeno": e["neg_reason"]}
               for f in res["facts"].values() for e in f["excluded"]]
        if exc:
            st.subheader("Vyloučené zmínky (pasti)")
            st.caption("Text vypadá jako komplikace, ale podle pravidel Clavien–Dindo se nepočítá – např. peroperační "
                       "transfuze, plánovaná monitorace na ORIM, ATB profylaxe.")
            st.dataframe(pd.DataFrame(exc), hide_index=True, width="stretch")

    # --- předzpracování
    with tabs[4]:
        s = res["stats"]
        a, b, c, e = st.columns(4)
        a.metric("Velikost XML", f"{s['raw_bytes'] / 1024:.0f} kB")
        b.metric("Komprimovaná osa", f"{s['timeline_bytes'] / 1024:.0f} kB",
                 f"-{100 - 100 * s['timeline_bytes'] / max(s['raw_bytes'], 1):.0f} %")
        c.metric("Dokumentů s obsahem", s["n_documents"])
        e.metric("Informativní řádky", f"{s['n_informative']} / {s['n_lines']}")
        funnel = pd.DataFrame({"krok": ["všechny řádky", "informativní", "po operaci (hodnoceno)"],
                               "počet": [s["n_lines"], s["n_informative"],
                                         sum(1 for dd in res["case"]["documents"] if dd["phase"] == "post_op"
                                             for l in dd["lines"] if not l["boilerplate"])]})
        chart(alt.Chart(funnel).mark_bar().encode(x="počet:Q", y=alt.Y("krok:N", sort=None, title=None),
                                                   color=alt.value("#1c7ed6")).properties(height=140))
        dt_ = pd.DataFrame([{"typ dokumentu": k, "počet": v} for k, v in s["doc_types"].items()])
        chart(alt.Chart(dt_).mark_bar().encode(x="počet:Q", y=alt.Y("typ dokumentu:N", sort="-x"),
                                                color=alt.value("#74c0fc")).properties(height=260))
        st.caption("Šablonové řádky (Subj./Obj./bilance, kopírované diagnózy) se nezahazují, ale nejsou zdrojem faktů.")

    # --- modely
    with tabs[5]:
        if not res["models_available"]:
            st.info("Nezávislé modely zatím nejsou natrénované. Spusťte jednou `python src/run_all.py` "
                    "(nebo na stránce Nastavení modelu tlačítko Přetrénovat). Strom funguje i bez nich.")
        else:
            op = pd.DataFrame([{"model": n, "stupeň": v, "shoda se stromem": "✅" if v == g else "❌",
                                "jistota": max(res["probabilities"][n])} for n, v in res["opinions"].items()])
            st.subheader("Druhé názory")
            chart(alt.Chart(op).mark_bar().encode(
                x=alt.X("jistota:Q", scale=alt.Scale(domain=[0, 1]), title="jistota modelu"),
                y=alt.Y("model:N", title=None),
                color=alt.Color("stupeň:N", scale=alt.Scale(domain=GRADES, range=[GRADE_COLOR[x] for x in GRADES])),
                tooltip=["model", "stupeň", "jistota"]).properties(height=200))
            prob = pd.DataFrame([{"model": n, "stupeň": GRADES[i], "p": p}
                                 for n, ps in res["probabilities"].items() for i, p in enumerate(ps)])
            chart(alt.Chart(prob).mark_rect().encode(
                x=alt.X("stupeň:N", sort=GRADES), y=alt.Y("model:N", title=None),
                color=alt.Color("p:Q", scale=alt.Scale(scheme="blues"), title="pravděpodobnost"),
                tooltip=["model", "stupeň", alt.Tooltip("p:Q", format=".2f")]).properties(height=200))
            if res["neighbors"]:
                st.subheader("Podobní pacienti z archivu")
                st.dataframe(pd.DataFrame(res["neighbors"]).rename(columns={
                    "pseudonym": "pacient", "grade": "stupeň", "similarity": "podobnost", "label_raw": "komplikace"}),
                    hide_index=True, width="stretch")

    # --- dokumenty
    with tabs[6]:
        ev = {e["line_id"] for f in res["facts"].values() if f["present"] for e in f["evidence"]}
        only = st.checkbox("Jen dokumenty s důkazem", value=True)
        for dd in res["case"]["documents"]:
            if dd["phase"] != "post_op":
                continue
            has = any(l["line_id"] in ev for l in dd["lines"])
            if only and not has:
                continue
            with st.expander(f"D{dd['day']:+d} · {dd['doc_type']}" + (" · důkaz" if has else "")):
                for l in dd["lines"]:
                    if l["boilerplate"]:
                        continue
                    txt = l["text"].replace("[", "(").replace("]", ")")
                    st.markdown(f":orange-background[{txt}]" if l["line_id"] in ev else txt)

    # --- export
    with tabs[7]:
        st.download_button("⬇ Textová zpráva (.txt)", text_report(res), file_name=f"{pid}_clavien_dindo.txt")
        st.download_button("⬇ Kompletní výsledek (.json)",
                           json.dumps({k: v for k, v in res.items() if k != "case"}, ensure_ascii=False, indent=1),
                           file_name=f"{pid}_result.json")
        st.code(text_report(res), language=None)


# =========================================================================== PAGE: how it works
def restore_doctor_state(pid: str, system_grade: str):
    """Po načtení pacienta obnoví z registru, zda ho lékař už potvrdil / změnil."""
    e = REG.load(cfg, pid)
    d = (e or {}).get("doctor")
    ss = st.session_state
    ss.pop(f"ok_{pid}", None)
    ss.pop(f"gov_{pid}", None)
    if not d:
        return
    if d["action"] == "confirmed" and d["grade"] == system_grade:
        ss[f"ok_{pid}"] = d["grade"]
    elif d["action"] == "changed":
        ss[f"gov_{pid}"] = d["grade"]


def open_in_analysis(pid: str):
    """Callback: načte pacienta z registru do analýzy a přepne stránku."""
    e = REG.load(cfg, pid)
    src = Path(e["source"])
    ss = st.session_state
    ss.setdefault("results", {})
    if src.exists():
        r = analyze(src, cfg, options=OPTIONS)
    else:                                   # XML už není k dispozici -> uložený výsledek
        r = e["result"]
    ss.results[pid] = {"path": str(src), "result": r, "options": dict(OPTIONS)}
    ss.current = pid
    ss.add_more = False
    ss.last_done = []
    restore_doctor_state(pid, r["tree"]["grade"])
    ss.nav = "Analýza pacienta"


ACTION_TXT = {"confirmed": "potvrdil", "changed": "změnil na", "facts_edited": "upravil fakta →",
              "undone": "zrušil rozhodnutí"}
M1, M2 = "Pravidla + strom + ML", "Slovník + embeddingy + LLM"          # krátké názvy obou režimů (jako na horních tlačítkách)
VIA_TXT = {"clavi": M2, None: M1}
CLAVI_SRC = {"pravidla": "slovník", "význam": "podle významu (e5)", "LLM": "lokální jazykový model", "lékař": "ověřeno lékařem"}


def _via(item: dict | None) -> str:
    """kde lékař rozhodl: Clavi nebo přístup 1 (starší záznamy z Clavi mají jméno „Clavi …“)"""
    if not item:
        return ""
    return M2 if item.get("via") == "clavi" or str(item.get("user") or "").startswith("Clavi") else M1


def _step_grade(step: str | None) -> str:
    s = step or ""
    return ("V" if s == "V" else "IVa" if s.startswith("IV") else "IIIb" if s == "III:CA" else
            "IIIa" if s.startswith("III") else s if s in ("I", "II") else "?")


def _pill(g: str | None) -> str:
    if not g or g not in GRADE_COLOR:
        return "—"
    fg = "#212529" if g == "II" else "#fff"
    return (f'<span style="display:inline-block;min-width:46px;text-align:center;padding:2px 10px;border-radius:999px;'
            f'background:{GRADE_COLOR[g]};color:{fg};font-weight:700">{g}</span>')


def open_in_clavi(pid: str):
    """Callback: přepne společnou aplikaci do režimu Clavi a otevře tam tohoto pacienta (rámec se znovu nenačítá)."""
    ss = st.session_state
    ss.mode = "clavi"
    ss.clavi_case = pid
    ss.clavi_case_n = ss.get("clavi_case_n", 0) + 1


def page_patients():
    st.markdown('<div class="hero"><div class="ht">Zpracovaní pacienti</div>'
                '<div class="hs">Všichni pacienti zpracovaní v systému, s návrhem systému a rozhodnutím lékaře. '
                'Klikněte na řádek pro detail.</div></div>', unsafe_allow_html=True)
    entries = REG.list_all(cfg)
    if not entries:
        st.info("Zatím nebyl zpracován žádný pacient. Nahrajte XML na stránce **Analýza pacienta**.")
        return

    rows = []
    for e in entries:
        sysg, d = e["system"], e.get("doctor")
        final = d["grade"] if d and d["action"] in ("changed", "facts_edited") else sysg["grade"]
        stav = ("Upraveno lékařem" if d and d["action"] in ("changed", "facts_edited") else
                "Potvrzeno lékařem" if d and d["action"] == "confirmed" else
                "Čeká na posouzení" if sysg["status"] == "review" else "Automaticky")
        cg = (e.get("clavi") or {}).get("grade")            # názor přístupu 2 (Clavi) ze společného registru
        rows.append({"Pacient": e["pseudonym"], "Nahráno v": VIA_TXT.get(e.get("uploaded_via"), M1),
                     "Zpracováno": e["processed_at"].replace("T", " ")[:16],
                     M1: sysg["grade"],
                     M2: cg or "—", "Shoda modelů": ("✓" if cg == sysg["grade"] else "≠") if cg else "",
                     "Odhad správnosti": round(sysg["p_correct"] * 100) if sysg["p_correct"] is not None else None,
                     "Konečný stupeň": final, "Stav": stav,
                     "Lékař": (d["user"] or "").strip() if d else "",
                     "Rozhodnuto v": _via(d) if d else "",
                     "Rozhodnuto": d["timestamp"].replace("T", " ")[:16] if d else ""})
    df = pd.DataFrame(rows)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Pacientů", len(df))
    k2.metric("Potvrzeno lékařem", int((df["Stav"] == "Potvrzeno lékařem").sum()))
    k3.metric("Upraveno lékařem", int((df["Stav"] == "Upraveno lékařem").sum()))
    k4.metric("Čeká na posouzení", int((df["Stav"] == "Čeká na posouzení").sum()))

    f1, f2 = st.columns([2, 1])
    q = f1.text_input("Hledat pacienta", placeholder="např. SYN-0025")
    stav = f2.selectbox("Stav", ["všechny"] + sorted(df["Stav"].unique()))
    view = df
    if q:
        view = view[view["Pacient"].str.contains(q.strip(), case=False)]
    if stav != "všechny":
        view = view[view["Stav"] == stav]

    ev = st.dataframe(
        view, hide_index=True, width="stretch", on_select="rerun", selection_mode="single-row", key="reg_table",
        column_config={"Odhad správnosti": st.column_config.ProgressColumn(
                           f"Odhad správnosti ({M1})", format="%d %%", min_value=0, max_value=100),
                       M1: st.column_config.TextColumn(
                           help="Návrh: pravidla, rozhodovací strom Clavien–Dindo a soubor ML modelů"),
                       M2: st.column_config.TextColumn(
                           help="Návrh: slovník, české embeddingy (multilingual-e5) a lokální jazykový model Qwen 2.5"),
                       "Nahráno v": st.column_config.TextColumn(help="Ve kterém režimu byl soubor nahrán"),
                       "Rozhodnuto v": st.column_config.TextColumn(help="Ve kterém režimu lékař rozhodl")})
    sel = ev.selection.rows if ev and hasattr(ev, "selection") else []
    if not sel:
        st.caption("Vyberte řádek (klikněte na políčko vlevo) a zobrazí se detail analýzy.")
        return

    pid = view.iloc[sel[0]]["Pacient"]
    e = REG.load(cfg, pid)
    r, sysg = e["result"], e["system"]
    st.markdown(f'<div class="sec">Detail: {pid}</div>', unsafe_allow_html=True)
    g = sysg["grade"]
    cl = e.get("clavi") or {}
    cg = cl.get("grade")
    d = e.get("doctor")
    final = d["grade"] if d and d["action"] in ("changed", "facts_edited") else g
    with st.container(border=True):
        # --- shrnutí: konečný stupeň, kdo a kde rozhodl, návrhy obou přístupů
        h1, h2 = st.columns([1, 2.2])
        with h1:
            st.markdown(f'<div class="gradecard" style="border-left-color:{GRADE_COLOR[final]};background:{GRADE_COLOR[final]}10">'
                        f'<div class="t">{"Konečný stupeň (lékař)" if d else "Návrh, čeká na lékaře"}</div>'
                        f'<div class="g" style="color:{GRADE_INK[final]}">{final}</div>'
                        f'<div class="t">{GRADE_TEXT[final]}</div></div>', unsafe_allow_html=True)
        with h2:
            if d:
                who = (d.get("user") or "").strip() or "lékař bez jména"
                st.markdown(f"**{who}** {ACTION_TXT.get(d['action'], d['action'])}"
                            f"{' **' + d['grade'] + '**' if d.get('grade') else ''} · "
                            f"v režimu **{_via(d)}** · {d['timestamp'].replace('T', ' ')[:16]}")
            else:
                st.markdown("Lékař zatím nerozhodl.")
            agree = "✓ oba modely se shodují" if cg == g else "≠ modely se liší, rozhoduje lékař" if cg else f"{M2} případ ještě čte"
            st.markdown(f'<div style="display:flex;gap:18px;flex-wrap:wrap;align-items:center;margin-top:6px">'
                        f'<span>{M1} {_pill(g)}</span><span>{M2} {_pill(cg)}</span>'
                        f'<span style="color:#868e96">{agree}</span></div>', unsafe_allow_html=True)
            st.caption(f"Soubor nahrán v režimu {VIA_TXT.get(e.get('uploaded_via'), M1)}")

        # --- přístup 1: rozbalitelný detail
        with st.expander(f"Pravidla + strom Clavien–Dindo + ML modely — návrh {g}", expanded=True):
            c1, c2 = st.columns([1, 2])
            with c1:
                st.markdown(f'<div class="gradecard" style="border-left-color:{GRADE_COLOR[g]};background:{GRADE_COLOR[g]}10">'
                            f'<div class="t">Návrh {M1}</div><div class="g" style="color:{GRADE_INK[g]}">{g}</div>'
                            f'<div class="t">{GRADE_TEXT[g]}</div></div>', unsafe_allow_html=True)
                if sysg["p_correct"] is not None:
                    st.metric("Odhad správnosti", f"{sysg['p_correct']:.0%}")
            with c2:
                t = r["tree"]
                dn = next((n for n in t["path"] if n["node_id"] == t["decisive_node"]), None)
                st.markdown(f"**Proč {g}:** " + (dn["explanation"] if dn else
                            "v pooperační dokumentaci nebyla nalezena léčba komplikace."))
                for ev_ in (dn["evidence"][:3] if dn else []):
                    st.markdown(f'<div class="quote">D{ev_["day"]:+d} · {ev_["doc_type"]} — „{ev_["quote"]}“</div>',
                                unsafe_allow_html=True)
                found = [f["label"] for f in r["facts"].values() if f["present"] and f["kind"] in ("treatment", "organ", "event")]
                if found:
                    st.markdown("**Nalezená léčba / události:** " + ", ".join(found))
                for reason in sysg["reasons"]:
                    st.caption(f"⚠ {reason}")
                conf = r.get("confidence")
                if conf:
                    st.markdown("**Modely:** " + " · ".join(f"{m['název']} {m['stupeň']}" for m in conf["per_model"]))

        # --- přístup 2 (Clavi): rozbalitelný detail ze společného registru
        with st.expander(f"Slovník + české embeddingy + lokální LLM — návrh {cg}" if cg else "Slovník + české embeddingy + lokální LLM — ještě nezpracováno",
                         expanded=bool(cg) and cg != g):
            if not cg:
                st.caption("Tento model případ zatím nepřečetl. Pokud server běží, doplní se do několika sekund.")
            else:
                ev2 = [x for x in cl.get("evidence", []) if x.get("quote")]
                top = max(ev2, key=lambda x: GRADES.index(_step_grade(x.get("step"))) if _step_grade(x.get("step")) in GRADES else -1,
                          default=None)
                st.markdown(f"**Proč {cg}:** " + (f"nejzávažnější léčba odpovídá stupni {_step_grade(top.get('step'))}."
                                                  if top else "v textu nenašel léčbu komplikace."))
                for q in sorted(ev2, key=lambda x: -(GRADES.index(_step_grade(x.get("step"))) if _step_grade(x.get("step")) in GRADES else -1))[:6]:
                    day = "D%+d · " % q["day"] if isinstance(q.get("day"), int) else ""
                    st.markdown(f'<div class="quote">{day}stupeň {_step_grade(q.get("step"))} · '
                                f'{CLAVI_SRC.get(q.get("source"), q.get("source") or "")} — „{q["quote"]}“</div>',
                                unsafe_allow_html=True)
                if cl.get("analysed_at"):
                    st.caption(f"Přečteno {cl['analysed_at'].replace('T', ' ')[:16]} · slovník + české embeddingy + lokální jazykový model")
            if st.session_state.get("_combined"):
                st.button(f"Otevřít v režimu {M2}", key=f"clavi_{pid}", on_click=open_in_clavi, args=(pid,))

        st.markdown("**Historie rozhodnutí lékaře**")
        if e["history"]:
            for h in reversed(e["history"]):
                txt = f"{h['timestamp'].replace('T', ' ')[:16]} · {(h['user'] or '').strip() or '—'} {ACTION_TXT.get(h['action'], h['action'])}"
                txt += f" **{h['grade']}**" if h["grade"] else ""
                txt += f" — {h['reason']}" if h["reason"] and h["reason"] not in ("Potvrzeno", "Rozhodnuto v Clavi") else ""
                txt += f" ({h['note']})" if h.get("note") else ""
                txt += f" · _v režimu {_via(h)}_"
                st.markdown("• " + txt)
        else:
            st.caption("Lékař zatím nerozhodl.")

        b1, b2, _ = st.columns([1.3, 1, 3])
        b1.button("Otevřít celou analýzu", type="primary", key=f"open_{pid}", on_click=open_in_analysis, args=(pid,))
        b2.download_button("Stáhnout JSON", json.dumps(e, ensure_ascii=False, indent=1),
                           file_name=f"{pid}_registr.json", key=f"dl_{pid}")
        st.caption(f"Uloženo v `{Path(cfg['paths'].get('registry', 'data/registry')) / (pid + '.json')}` · "
                   f"zdrojový soubor `{e['source']}`")


def page_how():
    st.title("Jak to funguje")
    st.graphviz_chart("""digraph{rankdir=LR;bgcolor="transparent";node[shape=box,style="rounded,filled",fontname="Helvetica",fillcolor="#e7f5ff"];
      x[label="XML\\ndokumentace"];p[label="① Předzpracování\\nčasová osa, šablony pryč"];f[label="② Fakta\\ns citacemi"];
      t[label="③ Strom\\nClavien–Dindo",fillcolor="#d3f9d8"];m[label="④ Nezávislé modely\\n+ nejistota"];
      a[label="⑤ Rozhodnutí\\nauto / k posouzení"];d[label="Lékař\\nopraví fakt",fillcolor="#fff3bf"];
      x->p->f->t->a;f->m->a;a->d;d->t[style=dashed,label="přepočet"]}""")
    st.markdown("""
**① Předzpracování** — z XML se sestaví časová osa hospitalizace po dnech. Šablonové řádky (Subj./Obj., bilance,
kopírované diagnózy) se označí, aby z nich nevznikaly falešné komplikace.

**② Fakta** — systém hledá, *jak* byl pacient léčen: reoperace, drenáž, ORIM s orgánovou podporou, ATB, transfuze…
Každý fakt má **doslovnou citaci** a den. Zmínky, které se nepočítají (peroperační transfuze, plánovaná monitorace,
profylaxe), jsou viditelně vyloučené s důvodem.

**③ Rozhodovací strom** — ručně zakódovaná pravidla Clavien–Dindo. Stupeň určuje *nejzávažnější léčba*, ne diagnóza.

**Jistota výsledku** — všechny modely (strom + strojové učení) dají pravděpodobnost každého stupně.
Zprůměrují se s vahami podle přesnosti na trénovacích datech a výsledek se porovná s minulými případy:
„při podobné shodě modelů měl systém pravdu v k z n“. Z toho je **odhad správnosti v %**.
Lékař pak stupeň jedním klikem **potvrdí** (zelené tlačítko) nebo **změní** – vše se zapíše do audit logu.

**Včasné varování** — stejná pravidla se přehrají den po dni: kdy se v textu poprvé objevil varovný signál
(horečka, kolekce, únik, krvácení, vzestup CRP), kdy byla zapsána léčba a o kolik dní dřív by to systém hlásil
než propouštěcí zpráva. K tomu rizika při příjmu (věk, ASA, BMI, diabetes…) s citací z anamnézy.

**④ Nezávislé modely** — strojové učení (pořadová regrese, Random Forest, textový model, podobní pacienti)
dává *druhý názor*. Stupeň nemění, ale když nesouhlasí, případ jde k lékaři.

**⑤ Rozhodnutí** — pokud vše souhlasí, stupeň se přiřadí automaticky. Jinak systém stupeň jen **navrhne**
a ukáže důvod nejistoty.

**Lékař** opravuje fakta (ne stupeň) → strom přepočítá → oprava se uloží do audit logu.
Parametry hodnocení (okno sledování, použití závěrečné zprávy) mění v levém panelu.
""")


# =========================================================================== PAGE: model settings
def page_model():
    st.title("Nastavení modelu")
    st.caption("Pro výzkumný tým. Lékař mění jen parametry hodnocení v levém panelu a fakta u pacienta.")
    research = st.toggle("Jsem z výzkumného týmu (povolit úpravy)", value=False)
    text = CFG_PATH.read_text(encoding="utf-8")
    if research:
        new = st.text_area("config.yaml", text, height=420)
        c1, c2 = st.columns(2)
        if c1.button("💾 Uložit konfiguraci"):
            try:
                yaml.safe_load(new)
                CFG_PATH.write_text(new, encoding="utf-8")
                st.success("Uloženo.")
            except yaml.YAMLError as e:
                st.error(f"Chyba v YAML: {e}")
        if c2.button("🔁 Přetrénovat modely (run_all.py)"):
            with st.spinner("Trénuji…"):
                p = subprocess.run([sys.executable, str(ROOT / "src" / "run_all.py"), "--config", str(CFG_PATH)],
                                   capture_output=True, text=True, cwd=ROOT,
                                   env={**os.environ, "PYTHONUTF8": "1"})
            st.code((p.stdout + p.stderr)[-5000:])
    else:
        st.code(text, language="yaml")
    rep = Path(cfg["paths"]["results"]) / "report.md"
    if rep.exists():
        st.subheader("Poslední vyhodnocení")
        st.markdown(rep.read_text(encoding="utf-8"))


{"Analýza pacienta": page_analysis, "Zpracovaní pacienti": page_patients, "Jak to funguje": page_how,
 "Nastavení modelu": page_model}[page]()