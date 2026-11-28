"""Co se systém naučil od lékařů. Uloženo v knowledge.json uvnitř nemocnice, použije se při každé analýze.

Verdikt lékaře k jedné větě se stane znalostí pro všechny budoucí i znovu analyzované případy:
  ok       -> věta dokládá tuto léčbu: počítá se jako ověřený doklad („Ověřeno lékařem“)
              a stane se příkladovou větou pro významovou vrstvu, takže se pozná i podobná formulace
  notcomp  -> věta není komplikace: nevznikne z ní doklad a stane se příkladem „bez léčby“
  misread  -> systém tento krok špatně přečetl: krok se pro tuto větu zahodí a věta se stane protipříkladem
Pravidla ve slovníku pracoviště se mění až po schválení správcem slovníku (viz aplikace).
"""
import json, os, re, time, threading

norm = lambda t: re.sub(r"\s+", " ", re.sub(r"\d+([,.]\d+)?", "#", str(t or "").lower())).strip()
VERDICTS = {"ok", "notcomp", "misread"}


class Knowledge:
    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()
        try:
            self.items = json.load(open(path, encoding="utf-8"))
        except Exception:
            self.items = {}

    @staticmethod
    def key(step, quote):
        return f"{step}|{norm(quote)}"

    def record(self, quote, step, verdict, case=None, source=None, by=None):
        """uloží nebo vrátí jeden verdikt lékaře; vrací True, pokud se znalosti změnily"""
        k = self.key(step, quote)
        with self.lock:
            if verdict == "undo":
                if k not in self.items: return False
                del self.items[k]
            elif verdict in VERDICTS:
                old = self.items.get(k, {}).get("verdict")
                self.items[k] = {"quote": quote, "step": step, "verdict": verdict, "case": case, "source": source,
                                 "by": by, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
                if old == verdict: return False
            else:
                raise ValueError("neznámý verdikt")
            json.dump(self.items, open(self.path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            return True

    def summary(self):
        v = [x["verdict"] for x in self.items.values()]
        return {"total": len(v), "ok": v.count("ok"), "notcomp": v.count("notcomp"), "misread": v.count("misread"),
                "last": max((x["ts"] for x in self.items.values()), default=None)}

    def prototypes(self):
        """příkladové věty pro významovou vrstvu: (věta, kroky)"""
        out = []
        for x in self.items.values():
            out.append((x["quote"], {x["step"]} if x["verdict"] == "ok" else set()))
        return out

    def apply(self, evidence, sentences=None):
        """použije verdikty lékařů na doklady jednoho případu. sentences = všechny věty případu
        (slovníky s doc, start, end, day, quote): ověřená fráze nalezená ve větě, kterou modely přehlédly,
        se přidá také jako doklad."""
        if not self.items: return evidence
        evidence = self._apply(evidence)
        if sentences:
            have = {(e["doc"], e["start"], e["step"]) for e in evidence if e.get("kind") == "treatment"}
            oks = [x for x in self.items.values() if x["verdict"] == "ok" and len(norm(x["quote"])) >= 8]
            for s in sentences:
                ns = norm(s["quote"])
                for x in oks:
                    if norm(x["quote"]) in ns and (s["doc"], s["start"], x["step"]) not in have:
                        evidence.append(dict(s, step=x["step"], kind="treatment", source="lékař", rule="doctor",
                                             label="Ověřeno lékařem", verified_ts=x["ts"]))
                        have.add((s["doc"], s["start"], x["step"]))
        return evidence

    def _apply(self, evidence):
        not_comp = {norm(x["quote"]) for x in self.items.values() if x["verdict"] == "notcomp"}
        out = []
        for e in evidence:
            if e.get("kind") != "treatment": out.append(e); continue
            n = norm(e.get("quote"))
            if n in not_comp: continue
            x = self.items.get(f"{e['step']}|{n}")
            if x and x["verdict"] == "misread": continue
            if x and x["verdict"] == "ok":
                e = dict(e, source="lékař", rule="doctor", label="Ověřeno lékařem", verified_ts=x["ts"])
            out.append(e)
        return out
