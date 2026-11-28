"""Lokální server Clavi: aplikace, nahrávání hospitalizací (XML) a učení z oprav lékařů.
Běží jen na tomto počítači.

  py serve.py --train data\\synthetic --sem intfloat/multilingual-e5-large --llm qwen2.5:7b --cases-dir data\\restyled
  pak otevřete http://localhost:8765

--cases-dir (nepovinné) umožní „Ukázková data“ a „Přepočítat“ – znovu analyzovat ukázkové případy s novými znalostmi.
Nic neopouští počítač: server naslouchá jen na 127.0.0.1 a modely běží lokálně. Nahrané soubory jsou jen
v paměti (pro novou analýzu poté, co lékaři systém něco naučí) a po zastavení serveru zmizí.
Verdikty lékařů k větám se ukládají do knowledge.json, potvrzené stupně do registry.json a registry.csv,
vše vedle tohoto skriptu.
"""
import sys, os, json, re, time, argparse, tempfile, shutil, functools, threading
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import unquote
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hybrid import analyse_hybrid, silver_sentences, _parsed, llm_candidate
import queue
from export import case_record, load_calib
from knowledge import Knowledge

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True, help="složka XML, jejíž věty označené pravidly se stanou prototypy pro významovou vrstvu")
ap.add_argument("--sem", default=None); ap.add_argument("--sem-threshold", type=float, default=0.4)
ap.add_argument("--sem-temp", type=float, default=None)
ap.add_argument("--llm", default=None); ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--cases-dir", default=None, help="složka ukázkových XML souborů pro novou analýzu ukázkových případů")
ap.add_argument("--knowledge", default=os.path.join(HERE, "knowledge.json"))
ap.add_argument("--approach1", default=None, help="složka přístupu 1 (projekt cdc s config.yaml): sdílený registr, obě analýzy")
a = ap.parse_args()

KNOW = Knowledge(a.knowledge)
sem = llm = model = None
if a.sem:
    from semantic_layer import Embedder, SemanticLayer
    sem = SemanticLayer(Embedder(a.sem, backend="tfidf" if a.sem == "tfidf" else "hf"), threshold=a.sem_threshold).fit(silver_sentences(a.train))
    if a.sem_temp is not None: sem.temp = a.sem_temp
    sem.set_extra(KNOW.prototypes())
    print(f"významová vrstva připravena ({a.sem}), {KNOW.summary()['total']} vět ověřených lékaři")
if a.llm:
    from llm_layer import LLMLayer
    llm = LLMLayer(a.llm, cache_path=os.path.join(HERE, f"llm_cache_{a.llm.replace(':', '_')}.json"))
    llm.verbose = False
    print(f"vrstva LLM připravena ({a.llm} přes Ollama)")
try:
    import joblib
    from treatment_model import TreatmentModel  # noqa: nutné pro načtení modelu (unpickling)
    model = joblib.load(os.path.join(HERE, "treatment_model.joblib"))
except Exception as e:
    print("model druhého názoru se nenačetl:", e)

REG_JSON = os.path.join(HERE, "registry.json"); REG_CSV = os.path.join(HERE, "registry.csv")
try: REGISTRY = json.load(open(REG_JSON, encoding="utf-8"))
except Exception: REGISTRY = {}

DOCTOR_FILE = os.path.join(HERE, "doctor.json")
def _clean_name(n):
    n = " ".join(str(n or "").split())[:80]
    return "" if n.rstrip(".").lower() in ("", "mudr") else n
try: DOCTOR = {"name": _clean_name(json.load(open(DOCTOR_FILE, encoding="utf-8")).get("name"))}
except Exception: DOCTOR = {"name": ""}

def save_registry():
    """stupně potvrzené lékařem: registry.json (úplný záznam) a registry.csv (pro registr komplikací)"""
    json.dump(REGISTRY, open(REG_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    import csv
    with open(REG_CSV, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["pseudonym", "navrh_systemu", "stupen", "stav", "duvod_opravy", "poznamka", "opravene_fakty", "lekar", "cas"])
        for d in sorted(REGISTRY.values(), key=lambda x: x["case"]):
            w.writerow([d["case"], d.get("system_grade", ""), d.get("grade", ""), d.get("status", ""), d.get("reason", ""),
                        d.get("note", ""), " ".join(f"{k}={v}" for k, v in (d.get("overrides") or {}).items()), d.get("by", ""), d.get("ts", "")])

A1 = None
if a.approach1:
    try:
        from bridge import Approach1
        A1 = Approach1(a.approach1)
        print(f"přístup 1 připojen: {A1.root} ({len(A1.batch)} dávkových výsledků, sdílený registr {A1.cfg['paths'].get('registry', 'data/registry')})")
    except Exception as e:
        print("přístup 1 NENÍ připojen:", repr(e))

UPLOADS = {}            # id případu -> surové bajty XML (jen v paměti)
DONE = {}               # id případu -> poslední analyzovaný záznam, aby aplikace po obnovení stránky obnovila stav
LOCK = threading.Lock() # vždy jen jedna analýza: modely nejsou bezpečné pro více vláken
MAX_BYTES = 50 * 1024 * 1024

class CachedLLM:
    """odpovědi LLM, které už jsou známé; neznámé věty čekají na čtení na pozadí"""
    def __init__(self, llm): self.llm = llm
    def steps(self, s):
        return self.llm.steps(s) if self.llm._key(s) in self.llm.cache else (set(), "", {})

LLM_JOBS, LLM_WAIT = queue.Queue(), {}      # id případu -> počet vět, které LLM ještě musí přečíst

# „Začít znovu“ pro ukázky: vše dosud naklikané se přesune do archiv/<čas>/ (nic se nemaže) a
# změní se epocha, takže každý otevřený prohlížeč i společná aplikace vědí, že musí zapomenout své kopie.
EPOCH_FILE = os.path.join(HERE, "reset.json")
try: EPOCH = json.load(open(EPOCH_FILE, encoding="utf-8")).get("epoch", "0")
except Exception: EPOCH = "0"

def reset_all(with_knowledge=True):
    global EPOCH
    import datetime as _dt
    ts = _dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    arch = os.path.join(HERE, "archiv", ts); os.makedirs(arch, exist_ok=True)
    moved = {"clavi_decisions": len(REGISTRY), "cases": len(DONE), "knowledge": 0, "approach1": {}}
    with LOCK:
        for f in (REG_JSON, REG_CSV) + ((a.knowledge,) if with_knowledge else ()):
            if os.path.exists(f): shutil.move(f, os.path.join(arch, os.path.basename(f)))
        REGISTRY.clear(); save_registry()
        DONE.clear(); UPLOADS.clear(); LLM_WAIT.clear()
        while not LLM_JOBS.empty():
            try: LLM_JOBS.get_nowait()
            except queue.Empty: break
        if with_knowledge:
            moved["knowledge"] = len(KNOW.items); KNOW.items = {}
            if sem: sem.set_extra([])
        if A1: moved["approach1"] = A1.reset(os.path.join(arch, "pristup1"))
        EPOCH = ts
        json.dump({"epoch": EPOCH}, open(EPOCH_FILE, "w", encoding="utf-8"))
    print(f"vyprázdněno pro novou ukázku: archivováno do {arch}  {moved}")
    return {"epoch": EPOCH, "archive": arch, "moved": moved}

def analyse_bytes(pid, raw, name=None, with_a1=True, wait_for_llm=False):
    tmp = tempfile.mkdtemp(prefix="clavi_")
    try:
        path = os.path.join(tmp, f"{pid}_documents_content.xml")
        with open(path, "wb") as fh: fh.write(raw)
        t0 = time.time()
        todo = []
        if llm and not wait_for_llm:
            todo = [c["quote"] for c in _parsed(path)[3] if llm_candidate(c["quote"]) and llm._key(c["quote"]) not in llm.cache]
        with LOCK:
            res = analyse_hybrid(path, sem, CachedLLM(llm) if todo else llm, knowledge=KNOW)
            ml = [{k: e[k] for k in ("doc", "day", "quote", "start", "end", "step", "prob")}
                  for e in model.evidence(res["docs"], thr=0.35)] if model else []
            if llm: llm.save()
        rec = case_record(res, {}, ml)
        rec.update(similar=[], seconds=round(time.time() - t0, 1), source_id=pid, grade_system=res["grade"],
                   llm_pending=len(set(todo)), llm_rev=int(time.time() * 1000))
        if todo:                                   # LLM čte nové věty na pozadí
            LLM_WAIT[pid] = len(set(todo)); LLM_JOBS.put((pid, list(dict.fromkeys(todo))))
        if A1:
            try:
                rec["approach1"] = A1.analyse(path, name or f"{pid}_documents_content.xml") if with_a1 else A1.summary(pid)
                A1.set_clavi(pid, rec)
            except Exception as e:
                print("analýza přístupem 1 selhala:", repr(e)); rec["approach1"] = A1.summary(pid)
        return rec
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

def llm_worker():
    """čte nové věty lokálním LLM bez blokování nahrávání a pak aktualizuje případ"""
    while True:
        pid, sentences = LLM_JOBS.get()
        try:
            for i, sent in enumerate(sentences):
                llm.classify(sent)
                LLM_WAIT[pid] = len(sentences) - i - 1
            llm.save()
            raw = raw_for(pid)
            if raw is not None and pid in DONE:
                old = DONE[pid]
                rec = analyse_bytes(pid, raw, with_a1=False, wait_for_llm=True)
                rec["approach1"] = old.get("approach1")
                DONE[pid] = rec
                print(f"LLM dokončil {pid}: stupeň {old['grade_system']} -> {rec['grade_system']}")
        except Exception as e:
            print("úloha LLM na pozadí selhala:", repr(e))
        finally:
            LLM_WAIT.pop(pid, None)

def raw_for(pid):
    if pid in UPLOADS: return UPLOADS[pid]
    if a.cases_dir:
        p = os.path.join(a.cases_dir, f"{pid}_documents_content.xml")
        if os.path.exists(p): return open(p, "rb").read()
    return None

class Handler(SimpleHTTPRequestHandler):
    def log_message(self, fmt, *args): pass

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers(); self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= MAX_BYTES: raise ValueError("prázdný nebo příliš velký soubor")
        return self.rfile.read(n)

    def do_GET(self):
        if self.path == "/api/config":
            return self._json(200, {"server": True, "calib": load_calib(), "knowledge": KNOW.summary(), "registry": len(REGISTRY),
                                    "approach1": bool(A1), "doctor": DOCTOR["name"], "epoch": EPOCH,
                                    "sem": a.sem, "llm": a.llm, "demo": bool(a.cases_dir)})
        if self.path == "/api/cases":
            out = list(DONE.values())
            for r in out: r["llm_pending"] = LLM_WAIT.get(r["source_id"], 0)
            if A1:
                for r in out: r["approach1"] = A1.summary(r["source_id"]) or r.get("approach1")
            return self._json(200, {"cases": out, "doctor": DOCTOR["name"], "epoch": EPOCH})
        if self.path == "/api/doctor":
            return self._json(200, DOCTOR)
        if self.path == "/api/decisions":
            return self._json(200, {"decisions": REGISTRY})
        if self.path == "/api/knowledge":
            return self._json(200, {"summary": KNOW.summary(), "items": sorted(KNOW.items.values(), key=lambda x: x["ts"], reverse=True)})
        return super().do_GET()

    def do_POST(self):
        try:
            if self.path == "/api/analyse":
                raw = self._body()
                name = os.path.basename(unquote(self.headers.get("X-Filename") or "novy.xml"))
                pid = re.sub(r"[^A-Za-z0-9-]", "", name.split("_")[0].rsplit(".", 1)[0])[:30] or "NOVY"
                rec = analyse_bytes(pid, raw, name)
                UPLOADS[pid] = raw; DONE.pop(pid, None); DONE[pid] = rec
                print(f"analyzováno {name}: stupeň {rec['grade_system']} za {rec['seconds']} s")
                return self._json(200, rec)
            if self.path == "/api/feedback":
                fb = json.loads(self._body())
                changed = KNOW.record(fb["quote"], fb["step"], fb["verdict"], fb.get("case"), fb.get("source"), fb.get("by"))
                if changed and sem:
                    with LOCK: sem.set_extra(KNOW.prototypes())
                print(f"lékař: {fb['verdict']:8s} {fb['step']:7s} {fb['quote'][:70]}")
                return self._json(200, {"changed": changed, "knowledge": KNOW.summary()})
            if self.path == "/api/doctor":           # jméno lékaře na tomto pracovišti (audit log), sdílené oběma přístupy
                name = _clean_name(json.loads(self._body()).get("name"))
                if name != DOCTOR["name"]:
                    DOCTOR["name"] = name
                    json.dump(DOCTOR, open(DOCTOR_FILE, "w", encoding="utf-8"), ensure_ascii=False)
                    print(f"lékař na tomto pracovišti: {name or '(nezadáno)'}")
                return self._json(200, DOCTOR)
            if self.path == "/api/reset":
                opts = json.loads(self._body() or b"{}")
                return self._json(200, reset_all(bool(opts.get("knowledge", True))))
            if self.path == "/api/approach1":
                ids = json.loads(self._body()).get("ids", [])
                return self._json(200, {"items": {i: A1.summary(i) for i in ids} if A1 else {}})
            if self.path == "/api/decision":
                d = json.loads(self._body())
                if d.get("status") not in (None, "todo"): d["by"] = _clean_name(d.get("by")) or DOCTOR["name"]
                if d.get("status") in (None, "todo"): REGISTRY.pop(d["case"], None)
                else: REGISTRY[d["case"]] = d
                save_registry()
                if A1 and not d.get("from_approach1"):
                    pid = d.get("source_id") or d["case"]
                    try:
                        if not A1.REG.load(A1.cfg, pid):                 # ukázkový případ: nejdřív ho zaregistrovat v přístupu 1
                            raw = raw_for(pid)
                            if raw is not None: analyse_bytes(pid, raw)
                        a1 = A1.summary(pid) or {}
                        st_ = d.get("status") or "todo"
                        if st_ != "todo" and d.get("grade") != a1.get("grade"): st_ = "corrected"
                        A1.record_decision(pid, st_, d.get("grade"), d.get("by") or "", "Rozhodnuto v Clavi" if st_ != "todo" else "",
                                           d.get("note", ""), via="clavi")
                    except Exception as e:
                        print("aktualizace sdíleného registru selhala:", repr(e))
                print(f"registr: {d['case']} {d.get('status')} {d.get('grade', '')} {d.get('by', '')}")
                return self._json(200, {"saved": True, "count": len(REGISTRY), "file": os.path.basename(REG_CSV)})
            if self.path == "/api/reanalyse":
                ids = json.loads(self._body()).get("ids", [])
                out, missing = [], []
                for pid in ids[:100]:
                    raw = raw_for(pid)
                    if raw is None: missing.append(pid); continue
                    rec = analyse_bytes(pid, raw); out.append(rec)
                    if pid in DONE: DONE[pid] = rec
                return self._json(200, {"cases": out, "missing": missing})
            return self._json(404, {"error": "unknown endpoint"})
        except Exception as e:
            print("požadavek selhal:", repr(e))
            return self._json(400, {"error": f"{type(e).__name__}: {e}"})

def sync_from_approach1():
    while True:
        try:
            for e in A1.registry_entries():
                pid, src = e["pseudonym"], e.get("source") or ""
                if pid in DONE and e.get("clavi"): continue
                if pid not in DONE and os.path.exists(src):
                    raw = open(src, "rb").read()
                    rec = analyse_bytes(pid, raw, os.path.basename(src), with_a1=False)
                    if not A1.REG.load(A1.cfg, pid): continue          # mezitím odstraněno tlačítkem „Začít znovu“
                    UPLOADS[pid] = raw; DONE[pid] = rec
                    print(f"z přístupu 1: {pid} analyzováno i v Clavi, stupeň {rec['grade_system']}")
                elif pid in DONE:
                    A1.set_clavi(pid, DONE[pid])
        except Exception as ex:
            print("synchronizace s přístupem 1 selhala:", repr(ex))
        time.sleep(5)

if __name__ == "__main__":
    if llm: threading.Thread(target=llm_worker, daemon=True).start()
    if A1:                                       # případy ve sdíleném registru analyzuje Clavi na pozadí
        threading.Thread(target=sync_from_approach1, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(Handler, directory=os.path.join(HERE, "app")))
    print(f"Clavi běží na http://localhost:{a.port}   (Ctrl+C = zastavit)")
    srv.serve_forever()
