"""Most k přístupu 1 („Klinický strom a modely“, aplikace Streamlit ve složce cdc).

Oba přístupy sdílejí JEDEN registr pacientů: cdc/data/registry/<pseudonym>.json (formát přístupu 1).
  - soubor nahraný v Clavi analyzuje i přístup 1 a uloží ho do tohoto registru,
    takže se objeví v „Zpracovaní pacienti“ přístupu 1;
  - soubor nahraný v přístupu 1 si Clavi převezme z registru a analyzuje ho také;
  - každý záznam v registru dostane blok „clavi“ se stupněm podle Clavi, takže každá aplikace ukáže názor té druhé;
  - rozhodnutí lékaře v kterékoli aplikaci se zapíše do stejného záznamu, takže pro pacienta platí jedno rozhodnutí.
"""
import json, os, sys, glob, shutil, threading, datetime as dt
from pathlib import Path

DECISION_TO_ACTION = {"confirmed": "confirmed", "corrected": "changed", "todo": "undone"}


class Approach1:
    def __init__(self, root):
        self.root = Path(root).resolve()
        if not (self.root / "config.yaml").exists():
            raise FileNotFoundError(f"{self.root} není složka přístupu 1 (chybí config.yaml)")
        sys.path.insert(0, str(self.root / "src"))
        from common import load_config              # noqa: moduly přístupu 1
        from analyze import analyze
        import registry
        self.cfg, self._analyze, self.REG = load_config(self.root / "config.yaml"), analyze, registry
        self.uploads = Path(self.cfg["paths"]["work"]) / "uploads"
        self.lock = threading.Lock()
        self.batch = self._batch_index()

    # ----------------------------------------------------------- čtení
    def _batch_index(self):
        """stupně z dávkového běhu přístupu 1 (data/results), uložené v malém indexovém souboru"""
        res = Path(self.cfg["paths"]["results"]); files = sorted(res.glob("*.result.json"))
        cache = res / "_clavi_index.json"
        stamp = max([f.stat().st_mtime for f in files] + [0])
        try:
            c = json.loads(cache.read_text(encoding="utf-8"))
            if c.get("stamp") == stamp: return c["items"]
        except Exception:
            pass
        items = {}
        for f in files:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                conf = d.get("confidence") or {}
                items[d["pseudonym"]] = {"grade": d["tree"]["grade"], "status": d["decision"]["status"],
                                         "p_correct": conf.get("p_correct"), "level": conf.get("level"),
                                         "reasons": d["decision"].get("reasons", []), "conformal_set": d.get("conformal_set"),
                                         "opinions": d.get("opinions", {}), "source": "batch"}
            except Exception:
                continue
        try: cache.write_text(json.dumps({"stamp": stamp, "items": items}, ensure_ascii=False), encoding="utf-8")
        except Exception: pass
        return items

    @staticmethod
    def _from_entry(e):
        s, r = e["system"], e.get("result") or {}
        return {"grade": s["grade"], "status": s["status"], "p_correct": s.get("p_correct"), "level": s.get("level"),
                "reasons": s.get("reasons", []), "conformal_set": r.get("conformal_set"), "opinions": r.get("opinions", {}),
                "doctor": e.get("doctor"), "processed_at": e.get("processed_at"), "source": "registry"}

    def summary(self, pid):
        e = self.REG.load(self.cfg, pid)
        if e: return self._from_entry(e)
        return self.batch.get(pid)

    def registry_entries(self):
        return self.REG.list_all(self.cfg)

    # ----------------------------------------------------------- zápis
    def analyse(self, xml_path, name):
        """přístup 1 analyzuje stejné XML a uloží ho do sdíleného registru"""
        self.uploads.mkdir(parents=True, exist_ok=True)
        dest = self.uploads / name
        if Path(xml_path).resolve() != dest.resolve(): shutil.copyfile(xml_path, dest)
        with self.lock:
            r = self._analyze(dest, self.cfg, options={"window_end_day": None, "use_discharge_summary": True})
            e = self.REG.save_result(self.cfg, r, str(dest))
            if not e.get("uploaded_via"):           # kde byl soubor nahrán, zobrazí se v „Zpracovaní pacienti“
                e["uploaded_via"] = "clavi"
                self._write(pid=e["pseudonym"], e=e)
        return self._from_entry(e)

    def _write(self, pid, e):
        self.REG._path(self.cfg, pid).write_text(json.dumps(e, ensure_ascii=False, indent=1), encoding="utf-8")

    def set_clavi(self, pid, rec):
        """uloží názor Clavi do záznamu ve sdíleném registru"""
        with self.lock:
            e = self.REG.load(self.cfg, pid)
            if not e: return
            e["clavi"] = {"grade": rec.get("grade_system"), "analysed_at": dt.datetime.now().isoformat(timespec="seconds"),
                          "evidence": [{"day": x.get("day"), "quote": x.get("quote"), "step": x.get("step"), "source": x.get("source")}
                                       for x in rec.get("evidence", []) if x.get("kind") == "treatment"][:12]}
            self._write(pid, e)

    def reset(self, arch):
        """„Začít znovu“: přesune registr pacientů přístupu 1, opravy lékařů a nahrané soubory do archivní
        složky (nic se nemaže). Výsledky dávkového běhu a natrénované modely zůstanou beze změny."""
        arch = Path(arch); moved = {"registry": 0, "corrections": 0, "uploads": 0}
        with self.lock:
            reg = self.REG._dir(self.cfg)
            for f in list(reg.glob("*.json")):
                (arch / "registry").mkdir(parents=True, exist_ok=True); shutil.move(str(f), str(arch / "registry" / f.name))
                moved["registry"] += 1
            corr = Path(self.cfg["paths"]["corrections"])
            if corr.exists():
                arch.mkdir(parents=True, exist_ok=True); shutil.move(str(corr), str(arch / corr.name)); moved["corrections"] = 1
            if self.uploads.exists():
                for f in list(self.uploads.iterdir()):
                    if f.is_file():
                        (arch / "uploads").mkdir(parents=True, exist_ok=True); shutil.move(str(f), str(arch / "uploads" / f.name))
                        moved["uploads"] += 1
        return moved

    def record_decision(self, pid, status, grade, user="", reason="", note="", via="clavi"):
        if not self.REG.load(self.cfg, pid): return False
        action = DECISION_TO_ACTION.get(status or "todo", "undone")
        with self.lock:
            self.REG.record_decision(self.cfg, pid, action, None if action == "undone" else grade, user,
                                     reason or ("Potvrzeno" if action == "confirmed" else ""), note)
            e = self.REG.load(self.cfg, pid)           # označí, kde rozhodnutí vzniklo (Clavi nebo přístup 1)
            if e and e.get("history"):
                e["history"][-1]["via"] = via
                if e.get("doctor"): e["doctor"]["via"] = via
                self._write(pid, e)
        return True
