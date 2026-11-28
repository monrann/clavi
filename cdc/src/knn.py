"""
Podobné případy (case-based reasoning).

Každá hospitalizace (text po operaci) -> vektor; pro nový případ najdeme k nejbližších
trénovacích případů. Slouží jako:
  - vysvětlení na příkladech ("tito 3 podobní pacienti měli IIIa"),
  - další nezávislý hlas (vážené hlasování sousedů).

Embedding: výchozí TF-IDF + LSA (bez GPU a bez stahování). Na serveru v nemocnici lze v config.yaml
nastavit lokální model sentence-transformers (např. BAAI/bge-m3).
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from common import GRADES


class CaseKNN:
    def __init__(self, cfg: dict):
        self.k = cfg["knn"]["k"]
        self.kind = cfg["knn"]["embedding"]
        self.lsa_dim = cfg["knn"]["lsa_dim"]
        self.encoder = None

    def _embed_fit(self, texts):
        if self.kind != "tfidf_lsa":
            try:
                from sentence_transformers import SentenceTransformer
                self.encoder = SentenceTransformer(self.kind)
                return normalize(self.encoder.encode(texts, show_progress_bar=False))
            except Exception as e:                       # model není k dispozici -> TF-IDF
                print(f"[knn] {self.kind} nelze načíst ({e}); používám tfidf_lsa")
                self.kind = "tfidf_lsa"
        self.vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        X = self.vec.fit_transform(texts)
        dim = min(self.lsa_dim, X.shape[0] - 1, X.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=dim, random_state=0) if dim >= 2 else None
        return normalize(self.svd.fit_transform(X) if self.svd else X.toarray())

    def _embed(self, texts):
        if self.encoder is not None:
            return normalize(self.encoder.encode(texts, show_progress_bar=False))
        X = self.vec.transform(texts)
        return normalize(self.svd.transform(X) if self.svd else X.toarray())

    def fit(self, texts, grades, ids, raws):
        self.E = self._embed_fit(texts)
        self.grades, self.ids, self.raws = list(grades), list(ids), list(raws)
        return self

    def neighbors(self, text: str, exclude_id: str | None = None) -> list[dict]:
        e = self._embed([text])[0]
        sims = self.E @ e
        order = np.argsort(-sims)
        out = []
        for i in order:
            if self.ids[i] == exclude_id:
                continue
            out.append({"pseudonym": self.ids[i], "grade": self.grades[i],
                        "similarity": round(float(sims[i]), 3), "label_raw": self.raws[i]})
            if len(out) >= self.k:
                break
        return out

    @staticmethod
    def vote(neigh: list[dict]) -> np.ndarray:
        p = np.zeros(len(GRADES))
        for n in neigh:
            p[GRADES.index(n["grade"])] += max(n["similarity"], 0) + 1e-6
        return p / p.sum() if p.sum() else np.full(len(GRADES), 1 / len(GRADES))
