"""What the system has learned from doctors. Stored in knowledge.json inside the hospital, applied to every analysis.

A doctor's verdict on one sentence becomes knowledge for all future and re-analysed cases:
  ok       -> the sentence documents this treatment: it counts as verified evidence ("Ověřeno lékařem")
              and becomes an example sentence for the meaning layer, so similar wording is recognised too
  notcomp  -> the sentence is not a complication: no evidence from it, and it becomes a 'no treatment' example
  misread  -> the system misread this step: that step is dropped for the sentence, and it becomes a counter-example
Rules in the department lexicon still change only after approval by the lexicon owner (see the app).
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
        """store or undo one doctor verdict; returns True if the knowledge changed"""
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
                raise ValueError("unknown verdict")
            json.dump(self.items, open(self.path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            return True

    def summary(self):
        v = [x["verdict"] for x in self.items.values()]
        return {"total": len(v), "ok": v.count("ok"), "notcomp": v.count("notcomp"), "misread": v.count("misread"),
                "last": max((x["ts"] for x in self.items.values()), default=None)}

    def prototypes(self):
        """example sentences for the meaning layer: (sentence, steps)"""
        out = []
        for x in self.items.values():
            out.append((x["quote"], {x["step"]} if x["verdict"] == "ok" else set()))
        return out

    def apply(self, evidence, sentences=None):
        """apply doctors' verdicts to the evidence of one case. sentences = all sentences of the case
        (dicts with doc, start, end, day, quote): a verified phrase found in a sentence the models missed
        is added as evidence too."""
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
