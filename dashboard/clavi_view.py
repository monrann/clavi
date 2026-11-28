"""
Model B (Clavi) – stránka výsledku a přehled oddělení se SOUČÁSTMI PŮVODNÍ APLIKACE CLAVI
(clavi/app/index.html), ve vizuálním stylu této aplikace.

Výsledek pacienta:  hlavička případu (pacient, operace, kdy by systém upozornil) · verdikt + potvrzení / oprava ·
                    pravděpodobnost stupňů · průběh hospitalizace s přehráváním · „Proč tento stupeň“ (schody
                    Clavien–Dindo s odpověďmi Ano/Ne/Nevím a doklady) · dokumentace se zvýrazněním ·
                    podobné případy z registru · druhý názor modelu
Přehled:            fronta případů s filtry · ukazatele · co se systém naučil · historie rozhodnutí · věty k ověření ·
                    rozložení stupňů · co lékaři opravují · shoda s registrem · návrhy na úpravu slovníku · export CSV
"""
from __future__ import annotations

import datetime as dt
import html
import io
import csv
import json
import time

import altair as alt
import pandas as pd
import streamlit as st

import clavi_logic as CL

GRADES = CL.GRADES
WARD_COL = {"ORIM": "#1864ab", "JIP": "#74c0fc", "oddělení": "#d0ebff"}

CSS = """
<style>
.cv-head h1{font-size:30px;font-weight:800;margin:0 0 4px}
.cv-meta{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 8px}
.cv-meta span{background:#f1f3f5;border-radius:12px;padding:3px 10px;font-size:13.5px;color:#495057}
.cv-flag{font-size:14.5px;color:#343a40;background:#fff9db;border-left:4px solid #fab005;padding:8px 12px;border-radius:0 8px 8px 0}
.cv-why{font-size:15px;color:#343a40;margin-top:8px}
.cv-saved{border:1px solid #b2f2bb;background:#ebfbee;border-radius:12px;padding:10px 14px;color:#2b8a3e;font-weight:700}
.cv-saved span{display:block;font-weight:400;color:#495057;font-size:13px}
.cv-probs{border:1px solid #dee2e6;border-radius:14px;padding:14px 18px;background:white;margin:10px 0 6px}
.cv-probs .ph{display:flex;gap:14px;align-items:baseline;flex-wrap:wrap}
.cv-probs .ph b{font-size:17px}.cv-probs .ph span{color:#495057;font-size:14px}
.cv-pbar{display:flex;height:22px;border-radius:8px;overflow:hidden;margin:10px 0 8px;background:#f1f3f5}
.cv-pleg{display:flex;flex-wrap:wrap;gap:12px;font-size:14px}
.cv-pill{display:inline-block;min-width:34px;text-align:center;padding:2px 8px;border-radius:7px;color:white;font-weight:800;font-size:13px}
.cv-pill.unsure{outline:2px dashed #495057;outline-offset:1px}
.cv-sec{font-size:21px;font-weight:800;color:#1864ab;margin:18px 0 8px}
.cv-step{border:1px solid #dee2e6;border-radius:12px;padding:10px 12px;margin:0 0 8px;background:white}
.cv-step.decisive{border:2px solid var(--c);box-shadow:0 2px 10px rgba(0,0,0,.06)}
.cv-step.skipped{opacity:.55}
.cv-tread{display:flex;align-items:center;justify-content:center;height:44px;border-radius:8px;color:white;font-weight:800;font-size:17px}
.cv-q{font-weight:700;font-size:15px}
.cv-role{display:inline-block;margin-left:8px;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:700;background:#1864ab;color:white}
.cv-role.sup{background:#e7f5ff;color:#1864ab}
.cv-state{font-size:13.5px;color:#495057;margin:2px 0}
.cv-cert{display:inline-block;margin-left:6px;padding:0 8px;border-radius:10px;background:#f1f3f5;font-weight:700}
.cv-ask{font-size:13.5px;background:#fff4e6;color:#d9480f;border-radius:8px;padding:6px 10px;margin:4px 0}
.cv-ev{border-left:3px solid #1c7ed6;background:#f8f9fa;border-radius:0 8px 8px 0;padding:6px 10px;margin:6px 0 2px;font-size:13.5px}
.cv-ev.model{border-left-color:#f08c00}.cv-ev.ok{border-left-color:#2f9e44}
.cv-ev .d{font-weight:800;margin-right:6px}.cv-ev .s{color:#868e96;margin-right:6px}
.cv-badge{display:inline-block;padding:1px 8px;border-radius:10px;font-size:12px;font-weight:700;background:#e9ecef;color:#495057;margin-right:4px}
.cv-badge.vyznam{background:#fff4e6;color:#d9480f}.cv-badge.llm{background:#f3f0ff;color:#6741d9}
.cv-badge.lekar,.cv-badge.okb{background:#ebfbee;color:#2b8a3e}
.cv-doc{max-height:560px;overflow:auto;white-space:pre-wrap;font-size:13.5px;line-height:1.55;background:white;
        border:1px solid #dee2e6;border-radius:10px;padding:12px 14px}
.cv-doc mark{background:#fff3bf;padding:0 2px;border-radius:3px}
.cv-doc mark.mm{background:#ffe8cc}.cv-doc mark.dm{background:#d3f9d8}
.cv-doc mark.focus{background:#ffd43b;outline:2px solid #f08c00}
.cv-box{border:1px solid #dee2e6;border-radius:12px;padding:12px 14px;background:white;height:100%}
.cv-box h4{margin:0 0 6px;font-size:16px}
.cv-sim{display:flex;gap:8px;align-items:center;margin:4px 0;font-size:14px}
.cv-rej{font-size:13.5px;color:#868e96}
.cv-kpi{border:1px solid #dee2e6;border-radius:12px;padding:12px 14px;background:white}
.cv-kpi b{display:block;font-size:26px;font-weight:800;color:#1864ab}.cv-kpi span{font-size:13.5px;color:#495057}
.cv-dist{display:flex;height:34px;border-radius:8px;overflow:hidden;margin:6px 0}
.cv-dist div{display:flex;align-items:center;justify-content:center;font-weight:800;font-size:13px;color:white}
.cv-legend{font-size:13px;color:#495057;margin-top:4px}
.cv-legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin:0 4px -1px 10px}
</style>
"""


def esc(s):
    return html.escape(str(s if s is not None else ""))


def pill(g, colors, unsure=False):
    return f'<span class="cv-pill{" unsure" if unsure else ""}" style="background:{colors[g]}">{g}</span>'


def _now():
    return dt.datetime.now().isoformat(timespec="seconds")


def when(ts):
    return (ts or "").replace("T", " ")[:16]


# ------------------------------------------------------------------ stav (uložený v registru Modelu B)
def _state(ctx, pid):
    e = ctx["REG"].load(ctx["ECFG"], pid) or {}
    rec = e.get("clavi_rec") or {"overrides": {}}
    rec.setdefault("overrides", {})
    return rec


def _save(ctx, pid, rec):
    ctx["REG"].update(ctx["ECFG"], pid, "clavi_rec", rec)


def _all_recs(ctx):
    return {e["pseudonym"]: (e.get("clavi_rec") or {"overrides": {}}) for e in ctx["REG"].list_all(ctx["ECFG"])}


def _lex(ctx):
    return CL.Lex(ctx["REG"].load_global(ctx["ECFG"]), _all_recs(ctx))


def _case_with_added(c, rec):
    if not rec.get("added"):
        return c
    return {**c, "evidence": c["evidence"] + rec["added"]}


def _teach(ctx, e, verdict, pid):
    """stejně jako serve.py /api/feedback: rozhodnutí o větě -> knowledge.json (platí pro všechny případy)"""
    K = ctx["CLAVI"].resources(ctx["cfg"])
    try:
        if K["knowledge"].record(e["quote"], e["step"], verdict, case=pid, source=e.get("source") or "pravidla",
                                 by=ctx["user"] or None) and K["sem"] is not None:
            K["sem"].set_extra(K["knowledge"].prototypes())
    except Exception:
        pass


# ------------------------------------------------------------------ výsledek pacienta
def render_case(res: dict, pid: str, ctx: dict):
    st.markdown(CSS, unsafe_allow_html=True)
    colors, ss = ctx["GRADE_COLOR"], st.session_state
    c0 = ctx["CLAVI"].clavi_case(res, ctx["cfg"])
    rec = _state(ctx, pid)
    c = _case_with_added(c0, rec)
    lex = _lex(ctx)
    P = c0["calib"]
    rkey = f"cv_rp_{pid}"
    last = c["last"]
    rp = ss.get(rkey, last)
    replay = None if rp is None or rp >= last else rp
    r = CL.evaluate(c, rec, lex, replay)
    full = CL.evaluate(c, rec, lex)
    g = r["grade"]
    changed = bool(rec.get("overrides"))
    done = rec.get("status") in ("confirmed", "corrected")
    flag = CL.first_flag_day(c)

    # ---------- hlavička případu + verdikt
    with st.container(border=True):
        h1, h2 = st.columns([1.35, 1])
        with h1:
            st.markdown(
                f'<div class="cv-head"><h1>{esc(c["id"])}</h1><div class="cv-meta">'
                f'<span>{esc(c.get("sex") or "")}, {esc(c.get("age") or "?")} let</span>'
                f'<span>{esc(CL.short_op(c.get("operation")))}</span><span>Dg. {esc(c.get("dg") or "")}</span>'
                f'<span>Hospitalizace {CL.D(c.get("admit"))} až {CL.D(last)}</span></div>'
                + (f'<div class="cv-flag">Systém by na komplikaci upozornil <b>{CL.D(flag)}</b>, '
                   f'propouštěcí zpráva vznikla {CL.D(last)}.</div>' if flag is not None else
                   '<div class="cv-flag">Během hospitalizace systém neupozornil na žádnou komplikaci.</div>')
                + '</div>', unsafe_allow_html=True)
        with h2:
            if r["alts"]:
                why = f"Chybí údaj o anestezii. Pokud byl zákrok v celkové anestezii, jde o {r['alts'][0]}."
            elif r["modelOnly"]:
                why = (f"{CL.WHY[g]} Rozhodující údaj ale našel jen model, ne slovník, a jen v jedné větě. "
                       "Ověřte ho prosím.")
            elif r["modelBacked"]:
                why = (f"{CL.WHY[g]} Rozhodující údaj našel model, ne slovník. Potvrzují ho dvě různé věty nebo "
                       "nezávislý druhý model.")
            else:
                why = CL.WHY[g]
            if replay is not None:
                title = f"Stav ke dni {CL.D(replay)}: " + ("bez komplikace" if g == "0" else f"stupeň {g}")
            elif done:
                title = "Bez komplikace" if g == "0" else f"Stupeň {g}"
            else:
                title = "Bez komplikace" if g == "0" else f"Navržený stupeň {g}"
            if r["alts"]:
                title += " nebo " + ", ".join(r["alts"])
            st.markdown(f'<div class="gradecard" style="border-left-color:{colors[g]};background:{colors[g]}10">'
                        f'<div class="t">{esc(title)}</div><div class="g" style="color:{ctx["GRADE_INK"][g]}">{g}</div>'
                        f'</div><div class="cv-why">{esc(why)}</div>', unsafe_allow_html=True)
            if done and replay is None:
                st.markdown(f'<div class="cv-saved">✓ {"Opraveno lékařem" if rec["status"] == "corrected" else "Potvrzeno lékařem"}'
                            f'<span>{when(rec.get("ts"))} · zapsáno do registru ({ctx["ECFG"]["paths"]["registry"].split("/")[-1]})'
                            f'{" · " + esc(rec.get("reason")) if rec.get("reason") else ""}</span></div>',
                            unsafe_allow_html=True)
                if st.button("Vrátit ke kontrole", key=f"cv_reopen_{pid}"):
                    rec.update(status="todo")
                    _save(ctx, pid, rec)
                    ctx["REG"].record_decision(ctx["ECFG"], pid, "undone", None, ctx["user"])
                    st.rerun()
            else:
                b1, b2 = st.columns([1.6, 1])
                lab = f"✓ Uložit opravu na {full['grade']}" if changed else f"✓ Potvrdit stupeň {full['grade']}"
                if b1.button(lab, key=f"confirm_cv_{pid}", disabled=replay is not None):
                    if changed:
                        ss[f"cv_corr_{pid}"] = True
                    else:
                        rec.update(status="confirmed", grade=full["grade"], ts=_now())
                        _save(ctx, pid, rec)
                        ctx["REG"].record_decision(ctx["ECFG"], pid, "confirmed", full["grade"], ctx["user"], "Potvrzeno")
                        ctx["append_correction"]({"pseudonym": pid, "user": ctx["user"], "timestamp": _now(),
                                                  "grade_before": full["autoGrade"], "grade_after": full["grade"],
                                                  "overrides": {}, "reason": "Potvrzeno", "note": ""})
                        st.toast(f"{pid}: stupeň {full['grade']} potvrzen")
                    st.rerun()
                if changed and b2.button("Vrátit návrh systému", key=f"cv_reset_{pid}"):
                    rec["overrides"] = {}
                    _save(ctx, pid, rec)
                    st.rerun()

        if ss.get(f"cv_corr_{pid}") and changed:
            with st.container(border=True):
                st.markdown("**Proč jste fakt změnili?**")
                reason = st.selectbox("Důvod", ["Vyberte důvod"] + CL.REASONS, key=f"cv_reason_{pid}",
                                      label_visibility="collapsed")
                note = st.text_area("Poznámka pro tým (nepovinné)", key=f"cv_note_{pid}", height=70)
                x1, x2, _ = st.columns([1, 1.2, 3])
                if x1.button("Zpět", key=f"cv_back_{pid}"):
                    ss[f"cv_corr_{pid}"] = False
                    st.rerun()
                if x2.button("Uložit opravu", type="primary", key=f"cv_savecorr_{pid}"):
                    rec.update(status="corrected", grade=full["grade"], ts=_now(),
                               reason="" if reason == "Vyberte důvod" else reason, note=note)
                    _save(ctx, pid, rec)
                    ctx["REG"].record_decision(ctx["ECFG"], pid, "changed", full["grade"], ctx["user"],
                                               rec["reason"], note, rec["overrides"])
                    ctx["append_correction"]({"pseudonym": pid, "user": ctx["user"], "timestamp": _now(),
                                              "grade_before": full["autoGrade"], "grade_after": full["grade"],
                                              "grade_override": full["grade"], "overrides": rec["overrides"],
                                              "reason": rec["reason"], "note": note})
                    ss[f"cv_corr_{pid}"] = False
                    st.toast(f"{pid}: oprava na {full['grade']} uložena")
                    st.rerun()

    # ---------- pravděpodobnost stupňů
    Pg = CL.grade_probs(c, rec, lex, P, replay)
    sure = done and replay is None
    note = CL.uncertainty_note(c, rec, lex, P, replay)
    shown = sorted([x for x in GRADES if Pg[x] >= 0.01], key=lambda x: -Pg[x])
    bar = "".join(f'<div style="flex:{Pg[x]};background:{colors[x]}" title="{x}: {CL.pct(Pg[x])}"></div>'
                  for x in GRADES if Pg[x] >= 0.005)
    st.markdown(f'<div class="cv-probs"><div class="ph"><b>Pravděpodobnost stupňů</b><span>{esc(note)}</span></div>'
                f'<div class="cv-pbar">{bar}</div><div class="cv-pleg">'
                + "".join(f'<span>{pill(x, colors)} {CL.pct(Pg[x], sure)}</span>' for x in shown)
                + '</div></div>', unsafe_allow_html=True)

    # ---------- průběh hospitalizace
    st.markdown('<div class="cv-sec">Průběh hospitalizace</div>', unsafe_allow_html=True)
    with st.container(border=True):
        ph = st.empty()
        ph.altair_chart(timeline_chart(c, replay, colors), use_container_width=True)
        st.markdown('<div class="cv-legend"><i style="background:#1864ab"></i>ORIM<i style="background:#74c0fc"></i>JIP'
                    '<i style="background:#d0ebff"></i>standardní oddělení<i style="background:#0b7285"></i>CRP'
                    '<i style="background:#f59f00"></i>teplota zvýšená &nbsp; Kroužek: co se stalo. '
                    'Kosočtverec: jaká léčba, barva podle stupně.</div>', unsafe_allow_html=True)
        p1, p2 = st.columns([1, 5])
        play = p1.button("Přehrát hospitalizaci", key=f"cv_play_{pid}")
        p2.slider("Den hospitalizace", min_value=int(c.get("admit") or 0), max_value=int(last), key=rkey,
                  value=int(rp if rp is not None else last),
                  help="Posuňte na konkrétní den: stupeň, pravděpodobnosti a schody se přepočítají jen z toho, "
                       "co bylo zapsáno do tohoto dne. Úplně vpravo = celá hospitalizace.")
        st.caption("Celá hospitalizace" if replay is None else f"Den {CL.D(replay)}")
        if play:
            info = st.empty()
            for d in range(int(c.get("admit") or 0), int(last) + 1):
                rr = CL.evaluate(c, rec, lex, d)
                ph.altair_chart(timeline_chart(c, d, colors), use_container_width=True)
                info.markdown(f"**{CL.D(d)}** · " + ("bez komplikace" if rr["grade"] == "0" else
                                                    f"stupeň {pill(rr['grade'], colors)}"), unsafe_allow_html=True)
                time.sleep(0.35)
            info.empty()

    # ---------- proč tento stupeň + dokumentace
    left, right = st.columns([1.1, 1])
    with left:
        st.markdown('<div class="cv-sec">Proč tento stupeň</div>', unsafe_allow_html=True)
        render_stairs(c, rec, lex, P, r, replay, pid, ctx)
    with right:
        st.markdown('<div class="cv-sec">Dokumentace</div>', unsafe_allow_html=True)
        render_docs(c, rec, lex, pid, ctx)

    # ---------- podobné případy + druhý názor
    s1, s2 = st.columns(2)
    with s1:
        sim = c0.get("similar") or []
        if not sim:
            body = "<p>Pro případ bez nálezu se podobné případy nezobrazují.</p>"
        else:
            low = sim[0]["sim"] < 0.5
            body = ("<p>" + ("Žádný dřívější případ není výrazně podobný. Posuďte případ zvlášť pečlivě." if low else
                             "Takto byly ohodnoceny nejpodobnější dřívější případy.") + "</p>"
                    + "".join(f'<div class="cv-sim">{pill(s["grade"], colors) if s.get("grade") in colors else ""}'
                              f'<span>{esc(s.get("text") or "")}</span><b style="margin-left:auto">{esc(s["id"])}</b>'
                              f'<span style="color:#868e96">({s["sim"]:.2f})</span></div>' for s in sim))
        st.markdown(f'<div class="cv-box"><h4>Podobné případy z registru</h4>{body}</div>', unsafe_allow_html=True)
    with s2:
        extra = CL.model_extra(c)
        if extra:
            body = (f"<p>Model našel {len(extra)} větu o léčbě, kterou pravidla nezachytila. Zkontrolujte ji.</p>"
                    + "".join(f'<div class="cv-ev model"><span class="d">{CL.D(e["day"])}</span>{esc(e["quote"][:150])}'
                              f'<br><span class="cv-badge vyznam">Model: {esc(CL.STEP_CZ(e["step"]))} · '
                              f'{round(e.get("prob", 0) * 100)} %</span></div>' for e in extra[:3]))
        else:
            body = ("<p>Naučený model čte stejnou dokumentaci nezávisle na pravidlech. U tohoto případu nenašel "
                    "žádnou další léčbu, oba přístupy se shodují.</p>")
        st.markdown(f'<div class="cv-box"><h4>Druhý názor modelu</h4>{body}</div>', unsafe_allow_html=True)


def timeline_chart(c, replay, colors):
    d0, d1 = int(c.get("admit") or 0), int(c["last"])
    series = c.get("series") or []
    base_x = alt.X("den:Q", scale=alt.Scale(domain=[d0 - 0.5, d1 + 1]), title=None,
                   axis=alt.Axis(labelExpr="datum.value >= 0 ? 'D+' + datum.value : 'D' + datum.value", tickMinStep=1))
    W = 760
    rules = [{"den": 0, "co": "operace"}] + ([{"den": replay, "co": "přehrávání"}] if replay is not None else [])

    def deco(ch, h):
        r = alt.Chart(pd.DataFrame(rules)).mark_rule(strokeDash=[3, 3]).encode(
            x="den:Q", color=alt.Color("co:N", scale=alt.Scale(domain=["operace", "přehrávání"],
                                                               range=["#343a40", "#0b7285"]), legend=None))
        return alt.layer(ch, r).properties(height=h, width=W)

    wards = []
    for i, s in enumerate(series):
        nx = series[i + 1]["day"] if i + 1 < len(series) else s["day"] + 1
        w = (s.get("ward") or "").upper()
        kind = "ORIM" if ("ORIM" in w or "ARO" in w) else "JIP" if "JIP" in w else "oddělení"
        wards.append({"od": s["day"], "do": nx - 0.08, "pobyt": kind, "text": s.get("ward") or ""})
    wdf = pd.DataFrame(wards or [{"od": 0, "do": 0, "pobyt": "oddělení", "text": ""}])
    lane1 = alt.Chart(wdf).mark_bar(height=18, cornerRadius=3).encode(
        x=alt.X("od:Q", scale=alt.Scale(domain=[d0 - 0.5, d1 + 1]), title=None, axis=alt.Axis(labels=False, ticks=False)),
        x2="do:Q", color=alt.Color("pobyt:N", scale=alt.Scale(domain=list(WARD_COL), range=list(WARD_COL.values())),
                                    legend=None), tooltip=[alt.Tooltip("od:Q", title="den"), alt.Tooltip("text:N", title="pobyt")])

    crp = pd.DataFrame([{"den": s["day"], "CRP": s["crp"]} for s in series if s.get("crp") is not None])
    temp = pd.DataFrame([{"den": s["day"], "y": 0, "teplota": s["temp"]} for s in series
                         if s.get("temp") and s["temp"] != "afebrilní"])
    l2 = []
    if not crp.empty:
        l2.append(alt.Chart(crp).mark_line(color="#0b7285", strokeWidth=2, point=alt.OverlayMarkDef(color="#0b7285"))
                  .encode(x=alt.X("den:Q", scale=alt.Scale(domain=[d0 - 0.5, d1 + 1]), title=None,
                                  axis=alt.Axis(labels=False, ticks=False)),
                          y=alt.Y("CRP:Q", title="CRP"), tooltip=["den", "CRP"]))
    if not temp.empty:
        l2.append(alt.Chart(temp).mark_square(size=60, color="#f59f00").encode(x="den:Q", y="y:Q",
                                                                                tooltip=["den", "teplota"]))
    lane2 = alt.layer(*l2) if l2 else alt.Chart(pd.DataFrame({"den": [0]})).mark_point(opacity=0).encode(x="den:Q")

    seen, fin = set(), []
    for e in c["evidence"]:
        if e["kind"] == "finding" and e["day"] is not None and (e["rule"], e["day"]) not in seen:
            seen.add((e["rule"], e["day"]))
            fin.append({"den": e["day"], "y": 0, "co": e["label"], "citace": e["quote"][:140],
                        "op": 0.2 if replay is not None and e["day"] > replay else 1.0})
    fdf = pd.DataFrame(fin or [{"den": 0, "y": 0, "co": "", "citace": "", "op": 0.0}])
    lane3 = alt.Chart(fdf).mark_point(shape="circle", size=110, filled=True, fill="white", stroke="#343a40",
                                      strokeWidth=1.5).encode(
        x=alt.X("den:Q", scale=alt.Scale(domain=[d0 - 0.5, d1 + 1]), title=None, axis=alt.Axis(labels=False, ticks=False)),
        y=alt.Y("y:Q", axis=None), opacity=alt.Opacity("op:Q", legend=None, scale=None),
        tooltip=[alt.Tooltip("den:Q"), alt.Tooltip("co:N", title="co se stalo"), "citace"])

    per = {}
    for e in c["evidence"]:
        gg = CL.step_grade(e["step"]) if e["kind"] == "treatment" else None
        if gg and e["day"] is not None:
            cur = per.get(e["day"])
            if cur is None or GRADES.index(gg) > GRADES.index(cur[0]):
                per[e["day"]] = (gg, e)
    tdf = pd.DataFrame([{"den": d, "y": 0, "stupeň": gg, "léčba": e.get("label", ""), "citace": e["quote"][:140],
                         "op": 0.2 if replay is not None and d > replay else 1.0} for d, (gg, e) in per.items()]
                       or [{"den": 0, "y": 0, "stupeň": "0", "léčba": "", "citace": "", "op": 0.0}])
    lane4 = alt.Chart(tdf).mark_point(shape="diamond", size=220, filled=True, stroke="white").encode(
        x=base_x, y=alt.Y("y:Q", axis=None),
        color=alt.Color("stupeň:N", scale=alt.Scale(domain=GRADES, range=[colors[x] for x in GRADES]), legend=None),
        opacity=alt.Opacity("op:Q", legend=None, scale=None),
        tooltip=["den", "léčba", "stupeň", "citace"])

    def titled(ch, t, h):
        return deco(ch, h).properties(title=alt.TitleParams(t, anchor="start", fontSize=12, color="#495057"))

    return alt.vconcat(titled(lane1, "Oddělení", 28), titled(lane2, "CRP", 70), titled(lane3, "Co se stalo", 30),
                       titled(lane4, "Léčba", 34), spacing=6).resolve_scale(x="shared").configure_view(stroke=None)


def render_stairs(c, rec, lex, P, r, replay, pid, ctx):
    colors, ss = ctx["GRADE_COLOR"], st.session_state
    f = r["facts"]
    evaluated = set()
    for k in ["death", "organ_failure", "procedure", "drugs", "deviation"]:
        evaluated.add(k)
        if k == "organ_failure" and f["organ_failure"]["value"]:
            evaluated.add("multi_organ")
            break
        if k == "procedure" and f["procedure"]["value"]:
            evaluated.add("ga")
            break
        if f[k]["value"]:
            break
    fp_all = CL.fact_probs(c, rec, lex, P, replay)
    auto_facts = CL.facts_from(CL.active_evidence(c, rec, lex))
    for s in CL.STEPS:
        col = colors[s["g"]]
        if not s["fact"]:
            dec = r["grade"] == "0"
            st.markdown(f'<div class="cv-step {"decisive" if dec else "skipped"}" style="--c:{col}">'
                        f'<div style="display:flex;gap:12px;align-items:center"><div class="cv-tread" style="background:{col};'
                        f'width:52px">0</div><div><div class="cv-q">{s["q"]}</div><div class="cv-state">'
                        f'{"Na žádnou otázku výš systém neodpověděl ano." if dec else ""}</div></div></div></div>',
                        unsafe_allow_html=True)
            continue
        F = f[s["fact"]]
        parent_off = bool(s.get("parent")) and not f[s["parent"]]["value"]
        is_dec = r["grade"] == s["g"]
        looked = s["fact"] in evaluated and not parent_off
        cls = "decisive" if is_dec else ("done" if looked else "skipped")
        if parent_off:
            state = "Netýká se, otázka o stupeň níž je ne."
        elif not looked:
            state = "Neposuzuje se, rozhodla otázka výš."
        elif F.get("changed"):
            a = F["auto"]
            state = f"Opraveno lékařem (systém navrhl: {'ano' if a is True else 'ne' if a is False else 'nevím'})."
        elif s["fact"] in r["influence"]:
            state = f"Tento údaj rozhoduje. Bez něj by byl stupeň {r['influence'][s['fact']]}."
        elif F["value"] is True and F["ev"]:
            state = "Podpůrný údaj: stupeň by se bez něj nezměnil."
        elif F["ev"]:
            n = len(F["ev"])
            state = f"Systém našel {n} {'doklad' if n == 1 else 'doklady' if n < 5 else 'dokladů'} v dokumentaci."
        else:
            state = "V dokumentaci nebyl nalezen žádný doklad."
        if s["fact"] == "multi_organ" and F.get("organs"):
            state += f" Orgány: {', '.join(F['organs'])}."
        fp = fp_all.get(s["fact"])
        if not parent_off and looked and not F.get("changed") and F["ev"] and (F["value"] is True or s["fact"] == "ga"):
            state += (f' <span class="cv-cert">{"Celková anestezie: " if s["fact"] == "ga" else "Jistota "}'
                      f'{CL.pct(fp, fp == 1)}</span>')
        role = ""
        if not parent_off and looked and s["fact"] in r["influence"]:
            role = '<span class="cv-role">rozhoduje</span>'
        elif not parent_off and looked and F["value"] is True:
            role = '<span class="cv-role sup">podpůrný</span>'
        with st.container():
            st.markdown(f'<div class="cv-step {cls}" style="--c:{col}"><div style="display:flex;gap:12px;align-items:flex-start">'
                        f'<div class="cv-tread" style="background:{col};width:52px;flex:none">{s["g"]}</div><div style="flex:1">'
                        f'<div class="cv-q">{s["q"]}{role}</div><div class="cv-state">{state}</div>'
                        + ('<div class="cv-ask">V dokumentaci chybí údaj o anestezii. Zkontrolujte protokol výkonu a '
                           'odpovězte ano, nebo ne.</div>' if s["fact"] == "ga" and F["value"] is None and not parent_off else "")
                        + '</div></div></div>', unsafe_allow_html=True)
            if not parent_off:
                opts = ["Ano", "Ne", "Nevím"] if s.get("tri") else ["Ano", "Ne"]
                vals = {"Ano": True, "Ne": False, "Nevím": None}
                cur = {True: "Ano", False: "Ne", None: "Nevím"}[F["value"]]
                k = f"cv_f_{pid}_{s['fact']}_{cur}"

                def _set(fact=s["fact"], key=k, auto=auto_facts[s["fact"]]["value"]):
                    v = vals[st.session_state[key]]
                    ov = dict(rec.get("overrides", {}))
                    if v == auto:
                        ov.pop(fact, None)
                    else:
                        ov[fact] = v
                    rec["overrides"] = ov
                    _save(ctx, pid, rec)

                st.radio("Odpověď", opts, index=opts.index(cur), horizontal=True, key=k, on_change=_set,
                         label_visibility="collapsed", disabled=replay is not None)
            evs = CL.distinct(F["ev"])[:2] if (not parent_off and looked) else []
            for e in evs:
                ev_chip(c, rec, lex, e, pid, ctx, suffix=s["fact"])
            if not parent_off and looked and len(F["ev"]) > 2:
                with st.expander(f"Zobrazit všech {len(F['ev'])}"):
                    for e in sorted(F["ev"], key=lambda x: x["day"] if x["day"] is not None else 999)[2:]:
                        ev_chip(c, rec, lex, e, pid, ctx, suffix=s["fact"] + "all")

    rej = [e for e in c["evidence"] if CL.fb_of(rec, lex, e) in ("notcomp", "misread")]
    if rej:
        st.markdown(f"**Vyřazené údaje ({len(rej)})**")
        why = {"notcomp": "není komplikace", "misread": "špatně přečteno"}
        for i, e in enumerate(rej):
            own = CL.own_fb(rec, e)
            a, b = st.columns([5, 1])
            a.markdown(f'<div class="cv-rej"><s>{esc(e["quote"][:90])}</s> ({why[CL.fb_of(rec, lex, e)]}'
                       f'{"" if own else ", podle schváleného slovníku"})</div>', unsafe_allow_html=True)
            if own and b.button("Vrátit", key=f"cv_undo_{pid}_{i}"):
                rec["fb"].pop(CL.ev_id(e), None)
                _save(ctx, pid, rec)
                _teach(ctx, e, "undo", pid)
                st.rerun()


def ev_chip(c, rec, lex, e, pid, ctx, suffix=""):
    ss = st.session_state
    doc = next((d for d in c["docs"] if d["id"] == e["doc"]), None)
    q = e["quote"] if len(e["quote"]) <= 120 else e["quote"][:117] + "…"
    src = e.get("source") or "pravidla"
    badge_cls = {"význam": "vyznam", "LLM": "llm", "lékař": "lekar"}.get(src, "")
    v = CL.fb_of(rec, lex, e)
    cls = "model" if CL.is_model(e) else ""
    if v == "ok":
        cls += " ok"
    ok_badge = ""
    if v == "ok":
        ok_badge = f'<span class="cv-badge okb">{"Potvrzeno lékařem" if CL.own_fb(rec, e) else "Ve schváleném slovníku"}</span>'
    st.markdown(f'<div class="cv-ev {cls}"><span class="d">{CL.D(e["day"])}</span><span class="s">{esc(doc["label"] if doc else "")}'
                f'</span>{esc(q)}<br><span class="cv-badge {badge_cls}">{CL.SRC.get(src, src)}</span>{ok_badge}</div>',
                unsafe_allow_html=True)
    eid = CL.ev_id(e) + suffix
    cols = st.columns([1, 1, 1.4, 1.4]) if v != "ok" else st.columns([1, 4])
    if cols[0].button("Otevřít", key=f"cv_open_{pid}_{eid}", help="Ukázat větu v dokumentaci"):
        ss[f"cv_doc_{pid}"] = e["doc"]
        ss[f"cv_hl_{pid}"] = [e["doc"], e["start"], e["end"]]
        st.rerun()
    if v != "ok":
        for col, (fbv, lab) in zip(cols[1:], (("ok", "Správně"), ("notcomp", "Není komplikace"),
                                               ("misread", "Špatně přečteno"))):
            if col.button(lab, key=f"cv_fb_{fbv}_{pid}_{eid}"):
                rec.setdefault("fb", {})[CL.ev_id(e)] = {
                    "v": fbv, "source": src, "step": e["step"], "label": e.get("label", ""),
                    "text": (e.get("match") or e["quote"]) if src == "pravidla" else e["quote"],
                    "quote": e["quote"], "ts": _now()}
                _save(ctx, pid, rec)
                _teach(ctx, e, fbv, pid)
                st.toast("Věta potvrzena. Uloženo do znalostí systému." if fbv == "ok" else
                         "Věta vyřazena, stupeň přepočítán. Uloženo do znalostí systému.")
                st.rerun()
    with st.expander("Proč?"):
        st.caption(CL.why_text(e))


def render_docs(c, rec, lex, pid, ctx):
    ss = st.session_state
    docs = [d for d in c["docs"] if d["day"] is None or c.get("admit") is None or d["day"] >= c["admit"]]
    if not docs:
        st.info("Dokument není k dispozici.")
        return
    ids = [d["id"] for d in docs]
    dk = f"cv_doc_{pid}"
    if dk not in ss or ss[dk] not in ids:
        first = next((e for e in c["evidence"] if e["kind"] == "treatment"), None) or (c["evidence"][0] if c["evidence"] else None)
        if first and first["doc"] in ids:
            ss[dk] = first["doc"]
            ss[f"cv_hl_{pid}"] = [first["doc"], first["start"], first["end"]]
        else:
            ss[dk] = next((d["id"] for d in docs if d["type"] == "INP.ZaverecnaZprava"), ids[0])
    lab = {d["id"]: f"{CL.D(d['day']) if d['day'] is not None else ''} {d.get('time') or ''}  {d['label']}" for d in docs}
    sel = st.selectbox("Dokument", ids, format_func=lambda i: lab[i], key=dk, label_visibility="collapsed")
    d = next(x for x in docs if x["id"] == sel)
    marks = [(e["start"], e["end"], "mm" if CL.is_model(e) else "dm" if e.get("source") == "lékař" else "")
             for e in CL.active_evidence(c, rec, lex) if e["doc"] == d["id"] and e["kind"] == "treatment"]
    hl = ss.get(f"cv_hl_{pid}")
    if hl and hl[0] == d["id"]:
        marks.append((hl[1], hl[2], "focus"))
    marks.sort()
    out, pos = "", 0
    for s_, e_, m in marks:
        if s_ < pos:
            continue
        out += esc(d["text"][pos:s_]) + f'<mark class="{m}">{esc(d["text"][s_:e_])}</mark>'
        pos = e_
    out += esc(d["text"][pos:])
    st.caption("Chybí v návrhu nějaká léčba? Vyberte větu níže a co dokládá.")
    st.markdown(f'<div class="cv-doc">{out}</div>', unsafe_allow_html=True)
    with st.expander("Doplnit chybějící léčbu z tohoto dokumentu"):
        import cdc_engine as CE
        sents = list(CE.sentences(d["text"]))
        if sents:
            i = st.selectbox("Věta", range(len(sents)), format_func=lambda j: sents[j][1][:140], key=f"cv_add_s_{pid}")
            steps = ["V", "IV:plíce", "IV:ledviny", "IV:oběh", "IV:MODS", "III:CA", "III:LA", "III:?", "II", "I"]
            stp = st.selectbox("Co dokládá", steps, format_func=CL.STEP_CZ, key=f"cv_add_t_{pid}")
            if st.button("Přidat doklad", key=f"cv_add_b_{pid}"):
                off, sent = sents[i]
                e = {"rule": "doctor", "step": stp, "label": "Doplněno lékařem", "doc": d["id"], "day": d["day"],
                     "quote": sent, "start": off, "end": off + len(sent), "kind": "treatment", "source": "lékař",
                     "verified_ts": _now()}
                rec.setdefault("added", []).append(e)
                _save(ctx, pid, rec)
                _teach(ctx, e, "ok", pid)
                st.toast("Doklad doplněn a uložen do znalostí systému.")
                st.rerun()


# ------------------------------------------------------------------ přehled oddělení (stránka Zpracovaní pacienti)
def render_overview(ctx: dict):
    st.markdown(CSS, unsafe_allow_html=True)
    colors = ctx["GRADE_COLOR"]
    entries = [e for e in ctx["REG"].list_all(ctx["ECFG"]) if e.get("clavi_case")]
    if not entries:
        st.info("Zatím nebyl zpracován žádný pacient. Nahrajte XML na stránce **Analýza pacienta**.")
        return
    cases = {e["pseudonym"]: e["clavi_case"] for e in entries}
    recs = {e["pseudonym"]: (e.get("clavi_rec") or {"overrides": {}}) for e in entries}
    for pid, rec in recs.items():
        rec.setdefault("overrides", {})
    glob = ctx["REG"].load_global(ctx["ECFG"])
    lex = CL.Lex(glob, recs)
    full = {pid: _case_with_added(c, recs[pid]) for pid, c in cases.items()}
    E = {pid: CL.evaluate(c, recs[pid], lex) for pid, c in full.items()}
    status = lambda pid: recs[pid].get("status") or "todo"  # noqa: E731

    tab_q, tab_o = st.tabs(["Fronta případů", "Přehled"])
    # ---------- fronta
    with tab_q:
        cnt = {"todo": sum(status(p) == "todo" for p in full), "unsure": sum(status(p) == "todo" and E[p]["unsure"] for p in full),
               "done": sum(status(p) != "todo" for p in full), "all": len(full)}
        labels = {"todo": f"Ke kontrole ({cnt['todo']})", "unsure": f"Systém si není jistý ({cnt['unsure']})",
                  "done": f"Hotovo ({cnt['done']})", "all": f"Vše ({cnt['all']})"}
        fl = st.radio("Filtr", list(labels), format_func=labels.get, horizontal=True, key="cv_qfilter",
                      label_visibility="collapsed")
        q = st.text_input("Hledat pacienta nebo operaci", key="cv_qsearch")
        lst = []
        for p, c in full.items():
            stt = status(p)
            if fl == "todo" and stt != "todo":
                continue
            if fl == "done" and stt == "todo":
                continue
            if fl == "unsure" and (stt != "todo" or not E[p]["unsure"]):
                continue
            if q and q.lower() not in p.lower() and q.lower() not in (c.get("operation") or "").lower():
                continue
            lst.append(p)
        lst.sort(key=lambda p: (not E[p]["unsure"], -GRADES.index(E[p]["grade"]), p))
        pend = CL.pending_sentences(full, recs, lex) if fl == "unsure" else []
        if pend:
            st.info(f"{len(lst)} případů čeká na {len(pend)} vět, které našel jen model. Ověřte je v záložce **Přehled** "
                    "(Věty k ověření).")
        if not lst:
            st.caption("V tomto filtru nejsou žádné případy. Zvolte jiný filtr nahoře.")
        for p in lst[:400]:
            c, r = full[p], E[p]
            a, b, d_, e_ = st.columns([1.1, 3.2, 1.2, 1.1])
            a.markdown(f"**{p}** {pill(r['grade'], colors, r['unsure'])}", unsafe_allow_html=True)
            b.caption(f"{CL.short_op(c.get('operation'))}, {c.get('sex') or ''} {c.get('age') or ''}")
            d_.caption(CL.STATUS_TXT[status(p)])
            e_.button("Otevřít", key=f"cv_q_open_{p}", on_click=ctx["open"], args=(p,))
        rows = [["pseudonym", "navrh_systemu", "stupen", "stav", "duvod_opravy", "poznamka", "opravene_fakty", "cas"]]
        for p in full:
            R = recs[p]
            rows.append([p, E[p]["autoGrade"], E[p]["grade"], CL.STATUS_TXT[status(p)], R.get("reason", ""),
                         R.get("note", ""), " ".join(f"{k}={v}" for k, v in R["overrides"].items()), R.get("ts", "")])
        buf = io.StringIO()
        csv.writer(buf, delimiter=";", quoting=csv.QUOTE_ALL).writerows(rows)
        st.download_button("Export do registru (CSV)", "﻿" + buf.getvalue(), file_name="clavi_registr.csv",
                           mime="text/csv", key="cv_export")

    # ---------- přehled
    with tab_o:
        n = len(full)
        counts = {g: sum(E[p]["grade"] == g for p in full) for g in GRADES}
        done_n = sum(status(p) != "todo" for p in full)
        corrected = [p for p in full if status(p) == "corrected"]
        unsure = sum(E[p]["unsure"] for p in full)
        leads = sorted(c["last"] - CL.first_flag_day(c) for c in full.values() if CL.first_flag_day(c) is not None)
        med = leads[len(leads) // 2] if leads else None
        major = sum(GRADES.index(E[p]["grade"]) >= GRADES.index("IIIa") for p in full)
        st.caption(f"{n} hospitalizací. Čísla se mění s každým potvrzením a opravou lékaře.")
        k = st.columns(4)
        for col, (v, t) in zip(k, ((f"{done_n} z {n}", "případů zkontrolováno lékařem"),
                                   (major, "závažných komplikací (stupeň IIIa a výš)"),
                                   (unsure, "případů, kde systém žádá doplnění údaje"),
                                   (f"{med} dní" if med is not None else "–",
                                    "medián: o kolik dřív systém upozornil než propouštěcí zpráva"))):
            col.markdown(f'<div class="cv-kpi"><b>{v}</b><span>{t}</span></div>', unsafe_allow_html=True)

        # co se systém naučil
        st.markdown('<div class="cv-sec">Co se systém naučil od lékařů</div>', unsafe_allow_html=True)
        K = ctx["CLAVI"].resources(ctx["cfg"])["knowledge"]
        ks = K.summary()
        with st.container(border=True):
            a, b, c3 = st.columns([1, 1, 2])
            a.markdown(f'<div class="cv-kpi"><b>{ks["ok"]}</b><span>vět ověřeno jako léčba</span></div>', unsafe_allow_html=True)
            b.markdown(f'<div class="cv-kpi"><b>{ks["notcomp"] + ks["misread"]}</b><span>vět vyřazeno</span></div>',
                       unsafe_allow_html=True)
            c3.caption("Každé rozhodnutí lékaře se hned uloží (clavi/knowledge.json) a nové hospitalizace se hodnotí s ním: "
                       "stejná věta platí všude, podobné věty pozná model podle významu. Pravidla slovníku se mění až po "
                       "schválení níže.")
            if c3.button(f"Přepočítat {n} případů s novými znalostmi", key="cv_relearn"):
                changes = []
                prog = st.progress(0.0)
                for i, e in enumerate(entries):
                    try:
                        new = ctx["run"](e["source"])
                        cc = ctx["CLAVI"].clavi_case(new, ctx["cfg"])
                        before = E[e["pseudonym"]]["grade"]
                        after = CL.evaluate(_case_with_added(cc, recs[e["pseudonym"]]), recs[e["pseudonym"]], lex)["grade"]
                        ctx["REG"].update(ctx["ECFG"], e["pseudonym"], "clavi_case", cc)
                        if before != after:
                            changes.append({"případ": e["pseudonym"], "dřív": before, "teď": after})
                    except Exception:
                        pass
                    prog.progress((i + 1) / len(entries))
                st.session_state["cv_changes"] = changes
                st.rerun()
            ch = st.session_state.get("cv_changes")
            if ch is not None:
                if ch:
                    st.markdown(f"Změnil se stupeň u {len(ch)} případů:")
                    st.dataframe(pd.DataFrame(ch), hide_index=True)
                else:
                    st.caption("Přepočítáno. Nové znalosti nezměnily žádný stupeň.")

        # historie
        st.markdown('<div class="cv-sec">Historie rozhodnutí</div>', unsafe_allow_html=True)
        hist = []
        for p in full:
            R = recs[p]
            if status(p) != "todo":
                hist.append({"Kdy": when(R.get("ts")), "Případ": p,
                             "Rozhodnutí": (f"Stupeň opraven na {R.get('grade')}" + (f" ({R['reason']})" if R.get("reason") else ""))
                             if status(p) == "corrected" else f"Stupeň {R.get('grade')} potvrzen",
                             "Uloženo": "registr (data/registry_clavi)"})
            for fb in (R.get("fb") or {}).values():
                hist.append({"Kdy": when(fb.get("ts")), "Případ": p,
                             "Rozhodnutí": f"{CL.FB_TXT.get(fb['v'], fb['v'])}: „{(fb.get('quote') or fb.get('text') or '')[:70]}“",
                             "Uloženo": "knowledge.json"})
            for e in R.get("added") or []:
                hist.append({"Kdy": when(e.get("verified_ts")), "Případ": p,
                             "Rozhodnutí": f"Doplněn doklad ({CL.STEP_CZ(e['step'])}): „{e['quote'][:60]}“",
                             "Uloženo": "knowledge.json"})
        for b in (glob.get("batch") or {}).values():
            hist.append({"Kdy": when(b.get("ts")), "Případ": f"{b.get('cases')} případů",
                         "Rozhodnutí": f"Hromadně: „{b['quote'][:70]}“", "Uloženo": "knowledge.json"})
        with st.container(border=True):
            if hist:
                st.caption("Vše je uložené na tomto počítači: potvrzené stupně v registru, rozhodnutí o větách v "
                           "knowledge.json. Nic se neodesílá mimo nemocnici.")
                st.dataframe(pd.DataFrame(sorted(hist, key=lambda x: x["Kdy"], reverse=True)[:60]), hide_index=True,
                             width="stretch")
            else:
                st.caption("Zatím žádné rozhodnutí. Potvrzené stupně a ověřené věty se objeví tady i s tím, kam se uložily.")

        # věty k ověření
        st.markdown('<div class="cv-sec">Věty k ověření</div>', unsafe_allow_html=True)
        pend = CL.pending_sentences(full, recs, lex)
        with st.container(border=True):
            if not pend:
                nb = len(glob.get("batch") or {})
                st.caption("Žádná věta nečeká na ověření." + (f" Lékař už ověřil {nb} vět, rozhodnutí platí pro všechny "
                                                             "případy." if nb else ""))
            else:
                nc = len(set().union(*[p["cases"] for p in pend]))
                st.caption(f"{nc} případů závisí na {len(pend)} větách, které našel jen model. Ověřte každou větu jednou, "
                           "rozhodnutí se použije ve všech případech se stejnou větou.")
                for i, p in enumerate(pend[:40]):
                    a, b = st.columns([3, 2])
                    a.markdown(f"„{esc(p['ev']['quote'][:140])}“  \n*Model ji čte jako {CL.STEP_CZ(p['step'])} · "
                               f"{len(p['cases'])} případů*")
                    bc = b.columns(3)
                    for col, (v, lab) in zip(bc, (("ok", "Správně"), ("notcomp", "Není komplikace"),
                                                  ("misread", "Špatně přečteno"))):
                        if col.button(lab, key=f"cv_batch_{v}_{i}"):
                            glob.setdefault("batch", {})[p["key"]] = {"v": v, "quote": p["ev"]["quote"],
                                                                      "cases": len(p["cases"]), "ts": _now()}
                            ctx["REG"].save_global(ctx["ECFG"], glob)
                            _teach(ctx, p["ev"], v, None)
                            st.rerun()

        # rozložení stupňů
        st.markdown('<div class="cv-sec">Rozložení stupňů</div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown('<div class="cv-dist">' + "".join(
                f'<div style="flex:{counts[x]};background:{colors[x]}" title="{x}: {counts[x]}">{x if counts[x] / n > .035 else ""}</div>'
                for x in GRADES if counts[x]) + '</div><div class="cv-pleg">' + "".join(
                f'<span>{pill(x, colors)} {counts[x]} ({100 * counts[x] / n:.1f} %)</span>'.replace(".", ",")
                for x in GRADES) + '</div>', unsafe_allow_html=True)

        # co lékaři opravují + shoda s registrem
        a, b = st.columns(2)
        with a:
            st.markdown('<div class="cv-sec">Co lékaři opravují nejčastěji</div>', unsafe_allow_html=True)
            with st.container(border=True):
                by_fact = {}
                for p in full:
                    for kf in recs[p]["overrides"]:
                        by_fact[kf] = by_fact.get(kf, 0) + 1
                if by_fact:
                    st.dataframe(pd.DataFrame([{"Fakt": CL.FACT_NAME.get(kf, kf), "Oprav": v}
                                               for kf, v in sorted(by_fact.items(), key=lambda x: -x[1])]),
                                 hide_index=True, width="stretch")
                else:
                    st.caption("Zatím žádné opravy. Opravené fakty se tu objeví a poslouží k vylepšení pravidel.")
                if corrected:
                    rs = {}
                    for p in corrected:
                        kk = recs[p].get("reason") or "bez důvodu"
                        rs[kk] = rs.get(kk, 0) + 1
                    st.dataframe(pd.DataFrame([{"Důvod opravy": kk, "Počet": v} for kk, v in rs.items()]),
                                 hide_index=True, width="stretch")
        with b:
            st.markdown('<div class="cv-sec">Shoda s registrem (validace)</div>', unsafe_allow_html=True)
            with st.container(border=True):
                with_reg = [p for p, c in full.items() if c.get("registry")]
                if with_reg:
                    agree = sum(full[p]["registry"]["grade"] == E[p]["grade"] for p in with_reg)
                    st.markdown(f"Systém se shoduje s expertním hodnocením v **{agree} z {len(with_reg)}** případů "
                                f"({100 * agree / len(with_reg):.1f} %).")
                    st.caption("Systém byl vyvíjen na syntetických datech FN Brno. Na nových datech a jiném stylu zápisu "
                               "může být shoda nižší, proto vždy rozhoduje lékař.")
                else:
                    st.caption("Pro tato data není k dispozici expertní hodnocení.")

        # návrhy na úpravu slovníku
        st.markdown('<div class="cv-sec">Návrhy na úpravu slovníku</div>', unsafe_allow_html=True)
        with st.container(border=True):
            props = CL.lexicon_proposals(recs)
            okm = glob.get("lex") or {}
            if not props:
                st.caption("Zatím žádné návrhy. Když lékař u údaje zvolí Správně, Není komplikace nebo Špatně přečteno, "
                           "objeví se tu návrh změny slovníku. Slovník se mění až po schválení.")
            else:
                st.caption("Změny pravidel navržené z hodnocení lékařů. Do slovníku se dostanou jen po schválení "
                           "odpovědným lékařem.")
                for i, p in enumerate(props):
                    a1, a2, a3, a4 = st.columns([2, 4, 1, 1.2])
                    a1.markdown(f"**{p['kind']}**")
                    a2.caption(p["text"][:110])
                    a3.markdown(f"{len(p['cases'])}")
                    if okm.get(p["key"]):
                        a4.markdown("Schváleno")
                    elif a4.button("Schválit", key=f"cv_appr_{i}"):
                        glob.setdefault("lex", {})[p["key"]] = True
                        ctx["REG"].save_global(ctx["ECFG"], glob)
                        st.rerun()
                appr = [{"kind": p["kind"], "step": p["step"], "text": p["text"], "quotes": sorted(p["quotes"])}
                        for p in props if okm.get(p["key"])]
                st.download_button("Stáhnout schválené změny (JSON)", json.dumps(appr, ensure_ascii=False, indent=1),
                                   file_name="clavi_slovnik_zmeny.json", key="cv_lexexp")
