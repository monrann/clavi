"""
Dashboard pro lékaře – Komplikace mezi řádky.

  streamlit run dashboard/app.py
  (jiná konfigurace:  CDC_CONFIG=/cesta/config.yaml streamlit run dashboard/app.py)

Role "Lékař": prohlíží případy, opravuje FAKTA (stupeň se přepočítá), přijímá návrhy modelu, potvrzuje.
Role "Výzkumný tým": navíc mění parametry v config.yaml, spouští pipeline znovu, vidí metriky a naučené modely.
Každá oprava se zapisuje do audit logu (corrections.jsonl).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from common import load_config, GRADES  # noqa: E402
from facts import facts_from_json  # noqa: E402
from cd_tree import evaluate as tree_evaluate, ORGAN_FACTS, GRADE_I_FACTS, GRADE_II_FACTS  # noqa: E402
from agreement import decide  # noqa: E402

st.set_page_config(page_title="Komplikace mezi řádky", page_icon="🩺", layout="wide")

CFG_PATH = Path(os.environ.get("CDC_CONFIG", ROOT / "config.yaml"))
cfg = load_config(CFG_PATH)
RES = Path(cfg["paths"]["results"])
CORR = Path(cfg["paths"]["corrections"])

FACT_GROUPS = {
    "V – úmrtí": ["death"],
    "IV – intenzivní péče a orgánová selhání": ["icu_unplanned", "mods"] + ORGAN_FACTS,
    "III – výkony a anestezie": ["reoperation", "intervention_no_ga", "anesthesia_general", "anesthesia_local"],
    "II – farmakoterapie nad rámec": GRADE_II_FACTS,
    "I – povolené režimy": GRADE_I_FACTS,
}
REASONS = ["Chybná citace / fakt v textu není", "Fakt v textu je, systém ho minul",
           "Plánovaný pobyt / rutinní postup, ne komplikace", "Událost před operací nebo peroperačně",
           "Anestezie byla jiná, než systém odvodil", "Jiný důvod (viz poznámka)"]
STATUS_BADGE = {"auto": "🟢 automaticky", "review": "🟠 k posouzení", "corrected": "🔵 opraveno lékařem",
                "confirmed": "🔵 potvrzeno lékařem"}


# --------------------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_results(stamp: float) -> dict[str, dict]:
    return {p.name.split(".")[0]: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(RES.glob("*.result.json"))}


def corrections_log() -> list[dict]:
    if not CORR.exists():
        return []
    return [json.loads(l) for l in CORR.read_text(encoding="utf-8").splitlines() if l.strip()]


def latest_correction(pid: str) -> dict | None:
    c = [x for x in corrections_log() if x["pseudonym"] == pid]
    return c[-1] if c else None


def append_correction(entry: dict) -> None:
    CORR.parent.mkdir(parents=True, exist_ok=True)
    with open(CORR, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")


stamp = max([p.stat().st_mtime for p in RES.glob("*.result.json")] + [0])
results = load_results(stamp)

# --------------------------------------------------------------------------- sidebar
st.sidebar.title("🩺 Komplikace mezi řádky")
role = st.sidebar.radio("Role", ["Lékař", "Výzkumný tým"], horizontal=True)
user = st.sidebar.text_input("Jméno (do audit logu)", value="MUDr. ")
view = st.sidebar.radio("Pohled", ["Případ", "Oddělení", "Nastavení a modely"])

if not results:
    st.warning(f"Ve složce {RES} nejsou výsledky. Nejdřív spusťte:  `python3 src/run_all.py`")
    st.stop()


def live_status(r: dict) -> str:
    c = latest_correction(r["pseudonym"])
    if c:
        return "corrected" if c["overrides"] else "confirmed"
    return r["decision"]["status"]


# =========================================================================== CASE
def render_case():
    st.sidebar.markdown("---")
    f_status = st.sidebar.multiselect("Filtr stavu", list(STATUS_BADGE), default=list(STATUS_BADGE))
    f_split = st.sidebar.multiselect("Sada", ["train", "test", "unlabeled"], default=["train", "test", "unlabeled"])
    ids = [p for p, r in results.items() if live_status(r) in f_status and r["split"] in f_split]
    ids.sort(key=lambda p: (live_status(results[p]) != "review",
                            results[p]["decision"]["priority"] != "high", p))
    if not ids:
        st.info("Žádný případ neodpovídá filtru.")
        return
    pid = st.sidebar.selectbox(
        f"Případ ({len(ids)})", ids,
        format_func=lambda p: f"{p} · {results[p]['tree']['grade']} · {STATUS_BADGE[live_status(results[p])]}"
                              + (" ❗" if results[p]["decision"]["priority"] == "high" else ""))
    r = results[pid]
    facts = facts_from_json(r["facts"])

    # --- aktuální opravy (session > uložená oprava > nic)
    saved = latest_correction(pid)
    base_ov = saved["overrides"] if saved else {}
    for grp in FACT_GROUPS.values():
        for fid in grp:
            k = f"{pid}__{fid}"
            if k not in st.session_state:
                st.session_state[k] = base_ov.get(fid, facts[fid].present)
    overrides = {fid: st.session_state[f"{pid}__{fid}"] for grp in FACT_GROUPS.values() for fid in grp
                 if st.session_state[f"{pid}__{fid}"] != facts[fid].present}
    accepted = {fid for fid, v in overrides.items() if v}
    cands = [c for c in r["candidates"] if c["fact_id"] not in accepted]
    tree = tree_evaluate(facts, overrides).to_json()
    dec = decide(tree, r["opinions"], r["conformal_set"], cands, cfg)

    # --- hlavička
    c1, c2, c3, c4 = st.columns([1.2, 1.4, 1, 1.4])
    shown = dec["final_grade"] or f"? (návrh {dec['suggested_grade']})"
    c1.metric("Stupeň Clavien–Dindo", tree["grade"] if overrides or saved else shown)
    status = ("corrected" if overrides else "confirmed") if (overrides or saved) else dec["status"]
    c2.metric("Stav", STATUS_BADGE[status])
    c3.metric("CCI (dolní odhad)", tree["cci_lower_bound"])
    age = f"{r['label']['sex']}, {r['label']['age']} let" if r.get("label") and r["label"].get("age") else ""
    c4.metric("Pacient", f"{pid}", age)
    if role == "Výzkumný tým" and r.get("label"):
        ok = "✅" if r["label"]["grade"] == tree["grade"] else "❌"
        st.caption(f"Expertní štítek: **{r['label']['grade']}** {ok} — {r['label']['raw']}  ·  sada: {r['split']}")
    if overrides:
        st.info(f"Neuložené opravy: původně **{r['tree_original']['grade']}** → nyní **{tree['grade']}**")
    for reason in dec["reasons"]:
        st.warning(reason, icon="⚠️")

    t_tree, t_time, t_ops, t_docs, t_hist = st.tabs(
        ["🌳 Rozhodovací strom", "📅 Časová osa", "🧠 Druhé názory", "📄 Dokumenty", "🕘 Historie oprav"])

    # --- STROM
    with t_tree:
        left, right = st.columns([1.35, 1])
        with left:
            st.subheader("Cesta stromem")
            st.caption("Vyhodnocují se všechny uzly; stupeň = nejvyšší uzel s odpovědí ANO.")
            for n in tree["path"]:
                icon = "✅" if n["answer"] else "▫️"
                star = " ⭐" if n["node_id"] == tree["decisive_node"] else ""
                edited = " ✏️ (opraveno)" if n["overridden"] else ""
                st.markdown(f"{icon} **{n['grade_if_yes']}** · {n['question']}{star}{edited}")
                st.caption(n["explanation"])
                if n["answer"] and n["evidence"]:
                    with st.expander(f"Citace ({len(n['evidence'])})"):
                        for e in n["evidence"]:
                            st.markdown(f"**D{e['day']:+d}** · `{e['doc_type']}` — {e['quote']}")
        with right:
            st.subheader("Opravit fakta")
            st.caption("Změňte fakt, ne stupeň – stupeň se přepočítá a důvod se uloží.")
            for gname, fids in FACT_GROUPS.items():
                any_on = any(st.session_state[f"{pid}__{f}"] for f in fids)
                with st.expander(gname, expanded=any_on):
                    for fid in fids:
                        f = facts[fid]
                        src = "z textu: ANO" if f.present else "z textu: NE"
                        st.checkbox(f"{f.label}  ·  _{src}_", key=f"{pid}__{fid}")
                        if f.excluded and not f.present:
                            st.caption("Vyloučené zmínky: " + " | ".join(
                                f"D{e.day:+d} „{e.quote[:70]}…“ ({e.neg_reason})" for e in f.excluded[:2]))
            if cands:
                st.markdown("**Návrhy klasifikátoru vět** (fakty, které pravidla nenašla)")
                for c in cands:
                    st.markdown(f"• **{facts[c['fact_id']].label}** ({c['prob']:.0%}) — D{c['day']:+d}: _{c['quote']}_")
                    st.button("Přijmout jako fakt", key=f"acc_{pid}_{c['fact_id']}",
                              on_click=lambda k=f"{pid}__{c['fact_id']}": st.session_state.__setitem__(k, True))
            st.markdown("---")
            reason = st.selectbox("Důvod opravy", REASONS, key=f"reason_{pid}")
            note = st.text_input("Poznámka", key=f"note_{pid}")
            b1, b2 = st.columns(2)
            entry = {"pseudonym": pid, "user": user.strip(), "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
                     "grade_before": r["tree_original"]["grade"], "grade_after": tree["grade"]}
            if b1.button("💾 Uložit opravu", disabled=not overrides, type="primary", key=f"save_{pid}"):
                append_correction({**entry, "overrides": overrides, "reason": reason, "note": note})
                st.success(f"Uloženo do audit logu: {r['tree_original']['grade']} → {tree['grade']}")
            if b2.button("✔️ Potvrdit stupeň bez změn", disabled=bool(overrides), key=f"confirm_{pid}"):
                append_correction({**entry, "overrides": {}, "reason": "Potvrzeno lékařem", "note": note})
                st.success("Stupeň potvrzen.")

    # --- ČASOVÁ OSA
    with t_time:
        case = r["case"]
        st.subheader("Klíčové události")
        ev = []
        for fid, f in r["facts"].items():
            if f["present"]:
                e = f["evidence"][0]
                ev.append({"den": f["first_day"], "událost": f["label"],
                           "typ": {"signal": "signál", "routine": "rutina – nepočítá se"}.get(f["kind"], "léčba / událost"),
                           "citace": e["quote"][:140]})
        for ep in case["episodes"]:
            ev.append({"den": ep["from_day"], "událost": f"Hospitalizační epizoda D{ep['from_day']}–D{ep['to_day']}",
                       "typ": "pobyt", "citace": ep["reason"]})
        if ev:
            st.dataframe(pd.DataFrame(ev).sort_values("den"), hide_index=True, width="stretch")
        labs = []
        for d in case["documents"]:
            if d["phase"] != "post_op":
                continue
            txt = " ".join(l["text"] for l in d["lines"])
            for name, rx in (("CRP", r"CRP (\d+)"), ("Leu", r"leu (\d+[,.]?\d*)")):
                m = re.search(rx, txt)
                if m and d["doc_type"] == "INP.Epikriza":
                    labs.append({"den": d["day"], "hodnota": float(m.group(1).replace(",", ".")), "lab": name})
        if labs:
            df = pd.DataFrame(labs).pivot_table(index="den", columns="lab", values="hodnota")
            st.subheader("Laboratoř v čase")
            st.line_chart(df)
        with st.expander("Hospitalizace za 30 sekund (komprimovaný text)"):
            st.text(r["timeline_text"])

    # --- DRUHÉ NÁZORY
    with t_ops:
        g = tree["grade"]
        rows = [{"metoda": n, "stupeň": v, "souhlasí se stromem": "✅" if v == g else "❌",
                 "jistota": f"{max(r['probabilities'][n]):.0%}"} for n, v in r["opinions"].items()]
        st.subheader("Nezávislé modely")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.markdown(f"**Conformal množina** ({1 - cfg['conformal']['alpha']:.0%} pokrytí): "
                    f"`{r['conformal_set']}`" if r["conformal_set"] else "Conformal vypnuto.")
        sel = st.selectbox("Rozložení pravděpodobností", list(r["probabilities"]))
        st.bar_chart(pd.DataFrame({"pravděpodobnost": r["probabilities"][sel]}, index=GRADES))
        st.subheader("Podobné případy z archivu")
        if r["neighbors"]:
            st.dataframe(pd.DataFrame(r["neighbors"]).rename(columns={
                "pseudonym": "případ", "grade": "stupeň", "similarity": "podobnost", "label_raw": "popis komplikace"}),
                hide_index=True, width="stretch")

    # --- DOKUMENTY
    with t_docs:
        ev_lines = {e["line_id"] for f in r["facts"].values() if f["present"] for e in f["evidence"]}
        phases = st.multiselect("Fáze", ["pre_op", "index_op", "post_op", "follow_up"], default=["post_op"])
        hide_bp = st.checkbox("Skrýt šablonové řádky", value=True)
        for d in case["documents"]:
            if d["phase"] not in phases:
                continue
            has_ev = any(l["line_id"] in ev_lines for l in d["lines"])
            with st.expander(f"D{d['day']:+d} · {d['doc_type']}" + (" · 🔶 obsahuje důkaz" if has_ev else "")):
                for l in d["lines"]:
                    if l["boilerplate"] and hide_bp:
                        continue
                    t = l["text"].replace("[", "(").replace("]", ")")
                    if l["line_id"] in ev_lines:
                        st.markdown(f":orange-background[{t}]")
                    elif l["boilerplate"]:
                        st.caption(t)
                    else:
                        st.markdown(t)

    # --- HISTORIE
    with t_hist:
        h = [x for x in corrections_log() if x["pseudonym"] == pid]
        if h:
            st.dataframe(pd.DataFrame(h), hide_index=True, width="stretch")
        else:
            st.caption("Zatím žádné opravy.")


# =========================================================================== DEPARTMENT
def render_department():
    st.header("Přehled oddělení")
    rs = list(results.values())
    stat = Counter(live_status(r) for r in rs)
    cols = st.columns(4)
    for c, k in zip(cols, STATUS_BADGE):
        c.metric(STATUS_BADGE[k], stat.get(k, 0))
    left, right = st.columns(2)
    with left:
        st.subheader("Rozložení stupňů")
        st.bar_chart(pd.DataFrame({"počet": [sum(1 for r in rs if r["tree"]["grade"] == g) for g in GRADES]},
                                  index=GRADES))
    with right:
        st.subheader("Fronta k posouzení")
        q = [{"případ": r["pseudonym"], "návrh": r["decision"]["suggested_grade"],
              "priorita": "❗ vysoká" if r["decision"]["priority"] == "high" else "běžná",
              "důvod": (r["decision"]["reasons"] or [""])[0][:90]}
             for r in rs if live_status(r) == "review"]
        if q:
            st.dataframe(pd.DataFrame(q).sort_values("priorita"), hide_index=True, width="stretch")
        else:
            st.caption("Fronta je prázdná.")
    log = corrections_log()
    st.subheader("Zpětná vazba lékařů")
    if log:
        cnt = Counter(fid for x in log for fid in x["overrides"])
        st.caption("Které fakty systém nejčastěji extrahuje chybně → kde zlepšit pravidla / LLM")
        st.dataframe(pd.DataFrame([{"fakt": k, "počet oprav": v} for k, v in cnt.most_common()]),
                     hide_index=True)
        st.caption(f"Celkem záznamů v audit logu: {len(log)}")
    else:
        st.caption("Zatím žádné opravy.")
    mp = RES / "metrics.json"
    if mp.exists() and role == "Výzkumný tým":
        st.subheader("Metriky na testovací sadě")
        m = json.loads(mp.read_text(encoding="utf-8")).get("test", {})
        rows = [{"metoda": k, **{x: v[x] for x in ("n", "accuracy", "macro_f1", "quadratic_kappa", "mae_steps")}}
                for k, v in m.items() if isinstance(v, dict) and "accuracy" in v]
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        if "triage" in m:
            st.json(m["triage"])
        if "conformal" in m:
            st.json(m["conformal"])


# =========================================================================== SETTINGS
def render_settings():
    st.header("Nastavení a modely")
    text = CFG_PATH.read_text(encoding="utf-8")
    if role != "Výzkumný tým":
        st.info("Parametry algoritmů mění výzkumný tým. Lékař opravuje fakta u jednotlivých případů.")
        st.code(text, language="yaml")
    else:
        new = st.text_area("config.yaml", text, height=480)
        c1, c2 = st.columns(2)
        if c1.button("💾 Uložit konfiguraci"):
            try:
                yaml.safe_load(new)
                CFG_PATH.write_text(new, encoding="utf-8")
                st.success("Uloženo. Pro projevení změn spusťte pipeline znovu.")
            except yaml.YAMLError as e:
                st.error(f"Chyba v YAML: {e}")
        if c2.button("▶️ Spustit pipeline znovu"):
            with st.spinner("Běží prepare → split → train → predict → evaluate …"):
                p = subprocess.run([sys.executable, str(ROOT / "src" / "run_all.py"), "--config", str(CFG_PATH)],
                                   capture_output=True, text=True, cwd=ROOT)
            st.code((p.stdout + p.stderr)[-6000:])
            st.cache_data.clear()
    ins = RES / "model_insights.json"
    if ins.exists():
        i = json.loads(ins.read_text(encoding="utf-8"))
        st.subheader("Naučený rozhodovací strom (z dat) – pro srovnání s klinickým")
        st.code(i["learned_tree_rules"])
        st.subheader("Nejdůležitější příznaky LightGBM")
        if i["lightgbm_importance"]:
            st.dataframe(pd.DataFrame(i["lightgbm_importance"], columns=["příznak", "důležitost"]), hide_index=True)


{"Případ": render_case, "Oddělení": render_department, "Nastavení a modely": render_settings}[view]()
