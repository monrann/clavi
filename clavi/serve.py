"""Local Clavi server: the app, uploads of hospitalisations (XML), and learning from doctors' corrections.
Runs only on this computer.

  py serve.py --train data\\synthetic --sem intfloat/multilingual-e5-large --llm qwen2.5:7b --cases-dir data\\restyled
  then open http://localhost:8765

--cases-dir (optional) lets "Ukázková data" and "Přepočítat" re-analyse the demo cases with new knowledge.
Nothing leaves the machine: the server listens on 127.0.0.1 only and the models run locally. Uploaded files are kept
in memory only (for re-analysis after doctors teach the system) and disappear when the server stops.
Doctors' verdicts on sentences are stored in knowledge.json, confirmed grades in registry.json and registry.csv,
all next to this script.
"""
import sys, os, json, re, time, argparse, tempfile, shutil, functools, threading
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import unquote
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from hybrid import analyse_hybrid, silver_sentences
from export import case_record, load_calib
from knowledge import Knowledge

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True, help="xml dir whose rule-labelled sentences become semantic prototypes")
ap.add_argument("--sem", default=None); ap.add_argument("--sem-threshold", type=float, default=0.4)
ap.add_argument("--sem-temp", type=float, default=None)
ap.add_argument("--llm", default=None); ap.add_argument("--port", type=int, default=8765)
ap.add_argument("--cases-dir", default=None, help="folder of the demo XML files, for re-analysis of demo cases")
ap.add_argument("--knowledge", default=os.path.join(HERE, "knowledge.json"))
a = ap.parse_args()

KNOW = Knowledge(a.knowledge)
sem = llm = model = None
if a.sem:
    from semantic_layer import Embedder, SemanticLayer
    sem = SemanticLayer(Embedder(a.sem, backend="tfidf" if a.sem == "tfidf" else "hf"), threshold=a.sem_threshold).fit(silver_sentences(a.train))
    if a.sem_temp is not None: sem.temp = a.sem_temp
    sem.set_extra(KNOW.prototypes())
    print(f"semantic layer ready ({a.sem}), {KNOW.summary()['total']} doctor-verified sentences")
if a.llm:
    from llm_layer import LLMLayer
    llm = LLMLayer(a.llm, cache_path=os.path.join(HERE, f"llm_cache_{a.llm.replace(':', '_')}.json"))
    llm.verbose = False
    print(f"LLM layer ready ({a.llm} via Ollama)")
try:
    import joblib
    from treatment_model import TreatmentModel  # noqa: needed for unpickling
    model = joblib.load(os.path.join(HERE, "treatment_model.joblib"))
except Exception as e:
    print("second-opinion model not loaded:", e)

REG_JSON = os.path.join(HERE, "registry.json"); REG_CSV = os.path.join(HERE, "registry.csv")
try: REGISTRY = json.load(open(REG_JSON, encoding="utf-8"))
except Exception: REGISTRY = {}

def save_registry():
    """doctor-confirmed grades: registry.json (full record) and registry.csv (for the complication registry)"""
    json.dump(REGISTRY, open(REG_JSON, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    import csv
    with open(REG_CSV, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["pseudonym", "navrh_systemu", "stupen", "stav", "duvod_opravy", "poznamka", "opravene_fakty", "cas"])
        for d in sorted(REGISTRY.values(), key=lambda x: x["case"]):
            w.writerow([d["case"], d.get("system_grade", ""), d.get("grade", ""), d.get("status", ""), d.get("reason", ""),
                        d.get("note", ""), " ".join(f"{k}={v}" for k, v in (d.get("overrides") or {}).items()), d.get("ts", "")])

UPLOADS = {}            # case id -> raw XML bytes (memory only)
LOCK = threading.Lock() # one analysis at a time: the models are not thread-safe
MAX_BYTES = 50 * 1024 * 1024

def analyse_bytes(pid, raw):
    tmp = tempfile.mkdtemp(prefix="clavi_")
    try:
        path = os.path.join(tmp, f"{pid}_documents_content.xml")
        with open(path, "wb") as fh: fh.write(raw)
        t0 = time.time()
        with LOCK:
            res = analyse_hybrid(path, sem, llm, knowledge=KNOW)
            ml = [{k: e[k] for k in ("doc", "day", "quote", "start", "end", "step", "prob")}
                  for e in model.evidence(res["docs"], thr=0.35)] if model else []
            if llm: llm.save()
        rec = case_record(res, {}, ml)
        rec.update(similar=[], seconds=round(time.time() - t0, 1), source_id=pid, grade_system=res["grade"])
        return rec
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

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
                                    "sem": a.sem, "llm": a.llm, "demo": bool(a.cases_dir)})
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
                rec = analyse_bytes(pid, raw)
                UPLOADS[pid] = raw
                print(f"analysed {name}: grade {rec['grade_system']} in {rec['seconds']} s")
                return self._json(200, rec)
            if self.path == "/api/feedback":
                fb = json.loads(self._body())
                changed = KNOW.record(fb["quote"], fb["step"], fb["verdict"], fb.get("case"), fb.get("source"), fb.get("by"))
                if changed and sem:
                    with LOCK: sem.set_extra(KNOW.prototypes())
                print(f"doctor: {fb['verdict']:8s} {fb['step']:7s} {fb['quote'][:70]}")
                return self._json(200, {"changed": changed, "knowledge": KNOW.summary()})
            if self.path == "/api/decision":
                d = json.loads(self._body())
                if d.get("status") in (None, "todo"): REGISTRY.pop(d["case"], None)
                else: REGISTRY[d["case"]] = d
                save_registry()
                print(f"registry: {d['case']} {d.get('status')} {d.get('grade', '')}")
                return self._json(200, {"saved": True, "count": len(REGISTRY), "file": os.path.basename(REG_CSV)})
            if self.path == "/api/reanalyse":
                ids = json.loads(self._body()).get("ids", [])
                out, missing = [], []
                for pid in ids[:100]:
                    raw = raw_for(pid)
                    if raw is None: missing.append(pid); continue
                    out.append(analyse_bytes(pid, raw))
                return self._json(200, {"cases": out, "missing": missing})
            return self._json(404, {"error": "unknown endpoint"})
        except Exception as e:
            print("request failed:", repr(e))
            return self._json(400, {"error": f"{type(e).__name__}: {e}"})

if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), functools.partial(Handler, directory=os.path.join(HERE, "app")))
    print(f"Clavi runs on http://localhost:{a.port}   (Ctrl+C to stop)")
    srv.serve_forever()