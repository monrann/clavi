"""
Klasifikátor vět – weak supervision.

Štítky NEdělá člověk: regex z facts.py označí tisíce vět v trénovacích případech
("tato věta = drenáž", "tato = antiemetika", "žádný fakt"). Na tom se naučí model se znakovými n-gramy,
který pak pozná i formulace, které ve slovníku nejsou (jiné skloňování, synonyma, překlepy).

Použití: věty, kde model s jistotou >= min_prob vidí fakt, ale regex ho NEnašel,
se ukážou lékaři jako "možný fakt, který pravidla minula" (lze jedním klikem přijmout).
"""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer

from facts import iter_sentences, sentence_fact_labels


class SentenceFactClassifier:
    def __init__(self, cfg: dict):
        c = cfg["sentence_classifier"]
        self.min_prob = c["min_prob"]
        lo, hi = c["char_ngrams"]
        self.vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(lo, hi), sublinear_tf=True, min_df=1)
        self.C = c["C"]
        self.mlb = MultiLabelBinarizer()
        self.clf = None
        self.n_train_sentences = 0

    def fit(self, cases: list[dict]) -> "SentenceFactClassifier":
        X, Y = [], []
        for case in cases:
            for _, _, sent in iter_sentences(case):
                X.append(sent)
                Y.append(sorted(sentence_fact_labels(sent)))
        self.n_train_sentences = len(X)
        Yb = self.mlb.fit_transform(Y)
        keep = Yb.sum(0) >= 2                        # fakt musí mít aspoň 2 příklady
        self.labels_ = [l for l, k in zip(self.mlb.classes_, keep) if k]
        if not self.labels_:
            return self
        Yb = Yb[:, keep]
        Xv = self.vec.fit_transform(X)
        self.clf = OneVsRestClassifier(LogisticRegression(C=self.C, class_weight="balanced", max_iter=2000))
        self.clf.fit(Xv, Yb)
        return self

    def candidates(self, case: dict) -> list[dict]:
        """Věty, kde model vidí fakt, který regex nenašel."""
        if self.clf is None:
            return []
        rows = list(iter_sentences(case))
        if not rows:
            return []
        P = self.clf.predict_proba(self.vec.transform([s for _, _, s in rows]))
        out = []
        for (doc, line, sent), p in zip(rows, P):
            regex = sentence_fact_labels(sent)
            for j in np.where(p >= self.min_prob)[0]:
                fid = self.labels_[j]
                if fid not in regex:
                    out.append({"fact_id": fid, "prob": round(float(p[j]), 3), "quote": sent,
                                "doc_id": doc["doc_id"], "line_id": line["line_id"],
                                "doc_type": doc["doc_type"], "day": doc["day"]})
        # jen nejjistější návrh pro každý fakt
        best = {}
        for c in out:
            if c["fact_id"] not in best or c["prob"] > best[c["fact_id"]]["prob"]:
                best[c["fact_id"]] = c
        return sorted(best.values(), key=lambda c: -c["prob"])
