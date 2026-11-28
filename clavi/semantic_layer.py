"""Vrstva 2: přiřazení vět k typům léčby podle významu pomocí větného embedding modelu, který umí česky.
Běží na CPU. Zachytí parafráze, které pravidla nepoznají („napojen na dýchací přístroj“ ~ „UPV“).

Modely (jednou stáhnout, pak plně offline / on-prem):
  intfloat/multilingual-e5-small   (výchozí, vícejazyčný vč. češtiny, malý, mean pooling, prefix 'query: ')
  Seznam/retromae-small-cs         (jen čeština, CLS pooling, CC-BY-4.0)
  Seznam/simcse-small-e-czech      (jen čeština, CLS pooling)
Backend 'tfidf' slouží jen k otestování napojení bez stahování modelu.
"""
import os, re, json, random, collections
import numpy as np

# Definice typů léčby tak, jak je píší lékaři. Doplňte frázemi z konzultace.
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
            if self.e5:   # průměrování (mean pooling)
                m = b["attention_mask"].unsqueeze(-1).float(); v = (h * m).sum(1) / m.sum(1)
            else:         # CLS pooling (modely Seznam)
                v = h[:, 0]
            v = self.torch.nn.functional.normalize(v, dim=-1)
            out.append(v.numpy())
        return np.vstack(out)

class SemanticLayer:
    """kNN nad prototypovými větami: věty označené pravidly z trénovacích případů + definice od lékařů."""
    def __init__(self, embedder, k=5, threshold=0.80, temperature=0.02):
        self.emb, self.k, self.thr, self.temp = embedder, k, threshold, temperature
        self.cache = {}; self.shares = {}   # normalizovaná věta -> (indexy sousedů, podobnosti); počítá se jednou

    def fit(self, labelled_sentences, max_per_step=300, n_none=2000, seed=0):
        """labelled_sentences: seznam (věta, množina_kroků); prázdná množina = bez léčby."""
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
        """přidá k základním prototypům příkladové věty ověřené lékaři [(věta, kroky)].
        Volá se znovu při každé změně znalostí od lékařů; předchozí výsledky se přepočítají."""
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
        """vrací seznam (kroky:set, nejvyšší_podobnost:float, nejbližší_prototyp:str)"""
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
            self.shares[norm(s)] = share          # podíl hlasů pro každý krok, použije se pro kalibrované pravděpodobnosti
            out.append((steps, sim, proto))
        return out

    def share(self, sentence, step):
        return float(self.shares.get(re.sub(r"\d+([,.]\d+)?", "#", sentence.strip()), {}).get(step, 0.0))

    def _vote(self, idx, sims, thr):
        # kNN vážené podobností s ostrou teplotou: téměř shodný příklad převáží,
        # takže běžnou větu, která přesně odpovídá příkladu „bez léčby“, nelze přehlasovat
        w = np.exp((sims - sims[0]) / max(self.temp, 1e-6))
        votes = collections.Counter()
        for j, wj in zip(idx, w):
            for st in (self.labels[j] or {"none"}): votes[st] += wj
        steps = {st for st, v in votes.items() if st != "none" and v >= 0.5 * w.sum()} if sims[0] >= thr else set()
        tot = w.sum()
        return steps, float(sims[0]), self.texts[idx[0]], {st: v / tot for st, v in votes.items()}
