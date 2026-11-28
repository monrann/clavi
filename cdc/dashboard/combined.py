"""
Clavi – jedna aplikace, dva přístupy.

    streamlit run dashboard/combined.py

Nahoře se přepíná režim:
  1) Klinický strom + modely   = tato aplikace (dashboard/app.py), beze změny funkcí
  2) Clavi: porozumění textu   = druhý přístup (pravidla + české embeddingy + lokální LLM, učení od lékaře),
                                 běží jako samostatný lokální server a zobrazuje se tady uvnitř.
Druhý přístup spusťte předem v jeho složce:
    py serve.py --train data\\synthetic --sem intfloat/multilingual-e5-large --sem-threshold 0.4 --llm qwen2.5:7b --cases-dir data\\restyled
Adresu lze změnit proměnnou prostředí CLAVI_URL (výchozí http://localhost:8765).
"""
from __future__ import annotations

import json
import os
import runpy
import urllib.request
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

if not hasattr(st, "_clavi_orig_page_config"):
    st._clavi_orig_page_config = st.set_page_config
st._clavi_orig_page_config(page_title="Clavi", page_icon="🩺", layout="wide")

APP = Path(__file__).resolve().parent / "app.py"
CLAVI_URL = os.environ.get("CLAVI_URL", "http://localhost:8765").rstrip("/")
MODES = {
    "strom": ("Pravidla + strom Clavien–Dindo + ML modely",
              "Pravidla najdou léčbu v textu → rozhodovací strom Clavien–Dindo určí stupeň → soubor ML modelů dá druhý názor "
              "a conformal predikce míru jistoty."),
    "clavi": ("Slovník + české embeddingy + lokální LLM",
              "Slovník → věty podle významu (multilingual-e5) → lokální jazykový model Qwen 2.5 7B dočte nejasné věty; "
              "systém se učí z oprav lékaře. Vše běží na tomto počítači."),
}

# --- horní přepínač režimů: stejný styl jako záložky v aplikaci
st.markdown("""
<style>
.stAppDeployButton,[data-testid="stAppDeployButton"]{display:none !important}
.st-key-mode_bar{position:sticky;top:3.75rem;z-index:50;background:white;padding:4px 0 12px;margin-bottom:12px;border-bottom:1px solid #dee2e6}
.st-key-mode_bar button{min-height:52px;border-radius:12px !important;transition:all .15s}
.st-key-mode_bar button p{font-size:16px !important;font-weight:700 !important;white-space:normal !important;overflow:visible !important;text-overflow:clip !important;line-height:1.25}
.st-key-mode_bar button div,.st-key-mode_bar button .stMarkdownEllipsis{overflow:visible !important;white-space:normal !important;text-overflow:clip !important}
.st-key-mode_bar button[kind="secondary"]{background:#f1f3f5 !important;border:1px solid #dee2e6 !important}
.st-key-mode_bar button[kind="secondary"]:hover{background:#e7f5ff !important;border-color:#74c0fc !important}
.st-key-mode_bar button[kind="primary"]{background:#1c7ed6 !important;border-color:#1c7ed6 !important;box-shadow:0 3px 10px rgba(28,126,214,.3)}
.mode-sub{color:#868e96;font-size:13.5px;margin:2px 2px 0}
</style>""", unsafe_allow_html=True)

if "mode" not in st.session_state:
    st.session_state.mode = "strom"
st.session_state._combined = True            # app.py ukazuje „Otevřít v Clavi“ jen uvnitř společné aplikace

# Levé menu (stránky, jméno lékaře) zůstává viditelné v obou režimech. Když lékař vybere stránku, zatímco je zobrazen Clavi,
# znamená to, že chce tuto stránku přístupu 1, takže se aplikace přepne zpět do režimu 1.
_nav = st.session_state.get("nav")
if st.session_state.mode == "clavi" and None not in (_nav, st.session_state.get("_nav_seen")) and _nav != st.session_state._nav_seen:
    st.session_state.mode = "strom"
st.session_state._nav_seen = _nav
if st.session_state.pop("_go_home", False):    # right after "Začít znovu": start on the upload page
    st.session_state.nav = st.session_state._nav_seen = "Analýza pacienta"
    st.toast("Aplikace je prázdná. Původní data jsou ve složce archiv.")

def push_doctor(name: str) -> bool:
    """jméno lékaře z levého menu jde i do Clavi, takže oba přístupy zapisují do audit logu stejné jméno"""
    try:
        req = urllib.request.Request(CLAVI_URL + "/api/doctor", data=json.dumps({"name": name}).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=1.5) as r:
            return r.status == 200
    except Exception:
        return False


KEEP = {"doctor_name", "mode", "nav", "_combined", "_nav_seen", "_doctor_pushed", "clavi_up", "_epoch"}


def forget_session():
    """po „Začít znovu“: přístup 1 zapomene pacienty, které drží v této relaci prohlížeče"""
    for k in list(st.session_state.keys()):
        if k not in KEEP:
            del st.session_state[k]


def clavi_epoch():
    try:
        with urllib.request.urlopen(CLAVI_URL + "/api/config", timeout=1.0) as r:
            return json.loads(r.read().decode("utf-8")).get("epoch", "0")
    except Exception:
        return None


_ep = clavi_epoch()                     # vyprázdněno z Clavi (nebo z jiného okna) od posledního běhu?
if _ep is not None:
    if st.session_state.get("_epoch") not in (None, _ep):
        forget_session()
    st.session_state._epoch = _ep

_doc = (st.session_state.get("doctor_name") or "").strip()
if st.session_state.get("_doctor_pushed") != _doc and push_doctor(_doc):
    st.session_state._doctor_pushed = _doc


def _mode_button(col, key):
    active = st.session_state.mode == key
    kw = {"type": "primary" if active else "secondary", "key": f"mode_{key}"}
    try:
        clicked = col.button(MODES[key][0], width="stretch", **kw)
    except TypeError:                                   # older Streamlit
        clicked = col.button(MODES[key][0], use_container_width=True, **kw)
    if clicked and not active:
        st.session_state.mode = key
        st.rerun()


with st.container(key="mode_bar"):
    c1, c2 = st.columns(2, gap="small")
    _mode_button(c1, "strom")
    _mode_button(c2, "clavi")
    mode = st.session_state.mode
    st.markdown(f'<div class="mode-sub">{MODES[mode][1]}</div>', unsafe_allow_html=True)


def clavi_running() -> bool:
    try:
        with urllib.request.urlopen(CLAVI_URL + "/api/config", timeout=1.5) as r:
            return r.status == 200
    except Exception:
        return False


# Oba přístupy zůstávají na stránce; přepínač ukazuje jen jeden z nich. Clavi se vykresluje PRVNÍ, aby jeho
# rámec zůstal při každém překreslení na stejném místě a nikdy se znovu nenačítal: otevřené případy a nahrané soubory zůstanou.
if mode == "clavi":
    st.markdown("""<style>
    [data-testid="stMainBlockContainer"],.block-container{padding-top:3.75rem !important;padding-left:1.2rem !important;padding-right:1.2rem !important;max-width:100% !important}
    .st-key-approach1{display:none !important}
    .st-key-clavi_box iframe{height:calc(100vh - 175px) !important;border:1px solid #dee2e6 !important;border-radius:14px}
    </style>""", unsafe_allow_html=True)
else:
    st.markdown("<style>.st-key-clavi_box{display:none !important}</style>", unsafe_allow_html=True)

with st.container(key="clavi_box"):
    if st.session_state.get("clavi_up") or clavi_running():
        st.session_state.clavi_up = True
        src = CLAVI_URL + f"/?embed=1&r={st.session_state.get('_epoch') or '0'}"   # new epoch = fresh, empty Clavi
        if st.session_state.get("clavi_case"):      # „Otevřít v Clavi“: mění se jen #fragment, rámec se znovu nenačítá
            src += f"#case={st.session_state.clavi_case}&n={st.session_state.get('clavi_case_n', 0)}"
        if hasattr(st, "iframe"):
            st.iframe(src, height=900)
        else:
            components.iframe(src, height=900, scrolling=True)
    else:
        st.markdown(
            '<div style="border:1px solid #ffd8a8;background:#fff4e6;border-radius:14px;padding:18px 22px">'
            '<div style="font-size:18px;font-weight:700;color:#d9480f">Clavi zatím neběží</div>'
            '<div style="margin-top:6px;color:#495057">Spusťte druhý přístup v jeho složce a obnovte stránku:</div></div>',
            unsafe_allow_html=True)
        st.code("py serve.py --train data\\synthetic --sem intfloat/multilingual-e5-large --sem-threshold 0.4 "
                "--llm qwen2.5:7b --cases-dir data\\restyled", language="powershell")
        st.caption(f"Očekávaná adresa: {CLAVI_URL} (změníte proměnnou prostředí CLAVI_URL). "
                   "Stránka to zkouší sama každých 5 sekund.")
        st.session_state._clavi_retry = mode == "clavi"

with st.container(key="approach1"):
    # přístup 1: původní aplikace, všechny stránky a funkce beze změny
    st.set_page_config = lambda *a, **k: None          # already set above
    try:
        runpy.run_path(str(APP), run_name="__main__")
    finally:
        st.set_page_config = st._clavi_orig_page_config

# --- „Začít znovu“ pro ukázky a prezentace: oba přístupy se vyprázdní (vše se přesune do archivní složky)
with st.sidebar:
    st.markdown("---")
    with st.expander("Začít znovu (ukázka)"):
        st.caption("Odstraní nahrané pacienty, rozhodnutí lékařů a historii v obou přístupech, aby aplikace byla "
                   "jako nová. Nic se nemaže natrvalo: vše se přesune do složky archiv a dá se vrátit.")
        know = st.checkbox("Zapomenout i to, co se systém naučil od lékařů", value=True, key="_reset_know")
        if not st.session_state.get("_reset_ask"):
            if st.button("Vyprázdnit aplikaci…", key="_reset_btn"):
                st.session_state._reset_ask = True
                st.rerun()
        else:
            st.warning("Opravdu vyprázdnit oba přístupy?")
            y, n = st.columns(2)
            if y.button("Ano, vyprázdnit", type="primary", key="_reset_yes"):
                try:
                    req = urllib.request.Request(CLAVI_URL + "/api/reset", data=json.dumps({"knowledge": know}).encode("utf-8"),
                                                 headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=60) as r:
                        out = json.loads(r.read().decode("utf-8"))
                    forget_session()
                    st.session_state._epoch = out["epoch"]
                    st.session_state._go_home = True
                except Exception as ex:
                    st.session_state._reset_ask = False
                    st.error(f"Clavi server neodpověděl ({ex}). Běží okno „Clavi server“?")
                st.rerun()
            if n.button("Zrušit", key="_reset_no"):
                st.session_state._reset_ask = False
                st.rerun()

if st.session_state.pop("_clavi_retry", False):   # Clavi is still starting: try again automatically (menu stays drawn)
    import time
    time.sleep(5)
    st.rerun()
