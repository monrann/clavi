"""Layer 2: semantic matching of sentences to treatment types with a Czech-capable sentence embedding model.
Runs on CPU. Catches paraphrases the rules miss ("napojen na dýchací přístroj" ~ "UPV").

Models (download once, then fully offline / on-prem):
  intfloat/multilingual-e5-small   (default, multilingual incl. Czech, small, mean pooling, 'query: ' prefix)
  Seznam/retromae-small-cs         (Czech-only, CLS pooling, CC-BY-4.0)
  Seznam/simcse-small-e-czech      (Czech-only, CLS pooling)
Backend 'tfidf' exists only to test the plumbing without downloading a model.
"""
import os, re, json, random, collections
import numpy as np

# Doctor-style definitions per treatment type. Extend with phrases from the consultation.
DEFINITIONS = {
    "V": ["pacient zemřel", "úmrtí pacienta během hospitalizace"],
    "IV": ["překlad na jednotku intenzivní péče pro selhání orgánu"],
    "IV:plíce": ["umělá plicní ventilace, pacient je intubován a ventilován", "selhání dýchání vyžadující ventilátor"],
    "IV:ledviny": ["hemodialýza nebo kontinuální eliminační metoda pro akutní selhání ledvin"],
    "IV:oběh": ["oběhové selhání, šok, podpora oběhu noradrenalinem nebo vazopresory"],
    "IV:MODS": ["multiorgánové selhání, selhává více orgánů"],
    "III:CA": ["reoperace v celkové anestezii", "relaparotomie, chirurgická revize na operačním sále"],
    "III:LA": ["drenáž nebo punkce v místní anestezii", "intervenční výkon pod CT nebo ultrazvukem bez celkové anestezie"],
    "III:?": ["endoskopický nebo angiografický výkon k zastavení krvácení"],
    "II": ["léčba antibiotiky", "transfuze krevních přípravků", "parenterální výživa jako léčba komplikace"],
    "I": ["antiemetika, antipyretika, analgetika, korekce iontů", "ošetření rány u lůžka, převazy"],
}
STEPS = list(DEFINITIONS)

class Embedder:
    def __init__(self, model="intfloat/multilingual-e5-small", backend="hf"):
        self.model_name, self.backend = model, backend
        if backend == "hf":
            import torch
            from transformers import AutoModel, AutoTokenizer
            self.torch = torch
            self.tok = AutoTokenizer.from_pretrained(model)
            self.mod = AutoModel.from_pretrained(model).eval()
            self.e5 = "e5" in model.lower()
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = None; self.TV = TfidfVectorizer

    def encode(self, texts, batch=64):
        if self.backend != "hf":
            if self.vec is None:
                self.vec = self.TV(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit(texts)
            X = self.vec.transform(texts).toarray()
            return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        out = []
        for i in range(0, len(texts), batch):
            chunk = [("query: " + t) if self.e5 else t for t in texts[i:i + batch]]
            b = self.tok(chunk, padding=True, truncation=True, max_length=256, return_tensors="pt")
            with self.torch.no_grad():
                h = self.mod(**b).last_hidden_state
            if self.e5:   # mean pooling
                m = b["attention_mask"].unsqueeze(-1).float(); v = (h * m).sum(1) / m.sum(1)
            else:         # CLS pooling (Seznam models)
                v = h[:, 0]
            v = self.torch.nn.functional.normalize(v, dim=-1)
            out.append(v.numpy())
        return np.vstack(out)

class SemanticLayer:
    """kNN over prototype sentences: rule-labelled sentences from training cases + doctor definitions."""
    def __init__(self, embedder, k=5, threshold=0.80, temperature=0.02):
        self.emb, self.k, self.thr, self.temp = embedder, k, threshold, temperature
        self.cache = {}; self.shares = {}   # normalised sentence -> (neighbour indices, similarities); computed once

    def fit(self, labelled_sentences, max_per_step=300, n_none=2000, seed=0):
        """labelled_sentences: list of (sentence, set_of_steps); empty set = no treatment."""
        rnd = random.Random(seed)
        norm = lambda s: re.sub(r"\d+([,.]\d+)?", "#", s)
        per = collections.defaultdict(dict)
        for s, steps in labelled_sentences:
            key = frozenset(steps) if steps else frozenset({"none"})
            per[key].setdefault(norm(s), s)
        texts, labels = [], []
        for key, d in per.items():
            items = list(d.values()); rnd.shuffle(items)
            for s in items[: (n_none if "none" in key else max_per_step)]:
                texts.append(s); labels.append(set() if "none" in key else set(key))
        for st, defs in DEFINITIONS.items():
            for s in defs: texts.append(s); labels.append({st})
        self.texts, self.labels = texts, labels
        self.P = self.emb.encode(texts)
        self._base = (list(texts), list(labels), self.P)
        self._extra_vec = {}
        return self

    def set_extra(self, pairs):
        """add doctor-verified example sentences [(sentence, steps)] on top of the base prototypes.
        Called again whenever doctors' knowledge changes; previous results are recomputed."""
        import numpy as np
        bt, bl, bP = self._base
        pairs = [(s, set(st)) for s, st in pairs if s and s.strip()]
        new = [s for s, _ in pairs if s not in self._extra_vec]
        if new:
            for s, v in zip(new, self.emb.encode(new)): self._extra_vec[s] = v
        self.texts = bt + [s for s, _ in pairs]
        self.labels = bl + [st for _, st in pairs]
        self.P = np.vstack([bP] + [self._extra_vec[s][None, :] for s, _ in pairs]) if pairs else bP
        self.cache, self.shares = {}, {}
        return self

    def predict(self, sentences, threshold=None):
        """returns list of (steps:set, best_similarity:float, nearest_prototype:str)"""
        if not sentences: return []
        thr = self.thr if threshold is None else threshold
        norm = lambda s: re.sub(r"\d+([,.]\d+)?", "#", s.strip())
        todo = list(dict.fromkeys(norm(s) for s in sentences if norm(s) not in self.cache))
        if todo:
            S = self.emb.encode(todo) @ self.P.T
            for key, row in zip(todo, S):
                idx = np.argsort(-row)[: self.k]
                self.cache[key] = (idx, row[idx])
        out = []
        for s in sentences:
            steps, sim, proto, share = self._vote(*self.cache[norm(s)], thr)
            self.shares[norm(s)] = share          # vote share per step, used for calibrated probabilities
            out.append((steps, sim, proto))
        return out

    def share(self, sentence, step):
        return float(self.shares.get(re.sub(r"\d+([,.]\d+)?", "#", sentence.strip()), {}).get(step, 0.0))

    def _vote(self, idx, sims, thr):
        # similarity-weighted kNN with a sharp temperature: a near-identical example dominates,
        # so a routine sentence that exactly matches a 'no treatment' example cannot be outvoted
        w = np.exp((sims - sims[0]) / max(self.temp, 1e-6))
        votes = collections.Counter()
        for j, wj in zip(idx, w):
            for st in (self.labels[j] or {"none"}): votes[st] += wj
        steps = {st for st, v in votes.items() if st != "none" and v >= 0.5 * w.sum()} if sims[0] >= thr else set()
        tot = w.sum()
        return steps, float(sims[0]), self.texts[idx[0]], {st: v / tot for st, v in votes.items()}