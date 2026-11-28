"""Learned 'treatment language' model.
Instead of learning grade per complication type (memorises types), the model learns WHAT THE DOCTOR DID
in each sentence (ATB, procedure in LA, reoperation in CA, organ support, death...). Sentence labels come
from the rules (silver labels) on training cases only. The Clavien-Dindo tree then turns the predicted
treatments into a grade -> works also for complication types never seen in training.
"""
import sys, os, re, collections
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_union
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics import accuracy_score, f1_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cdc_engine import parse_case, find_evidence, build_facts, grade_from_facts, sentences, GRADES

TREAT_STEPS = ["V", "IV", "IV:plíce", "IV:ledviny", "IV:oběh", "IV:MODS", "III:CA", "III:LA", "III:?", "II", "I"]

def case_sentences(docs, op_day=0):
    out = []
    for d in docs:
        if d["day"] is None or d["day"] < op_day: continue
        if d["type"] == "OPE.Protokol" and d["day"] == op_day and "akutní" not in d["text"]: continue
        text = d["text"].split("[ Ostatní údaje")[0] if d["type"] == "INP.ZaverecnaZprava" else d["text"]
        for off, s in sentences(text):
            out.append({"doc": d["id"], "doc_label": d["label"], "day": d["day"], "quote": s, "start": off, "end": off + len(s)})
    return out

def silver(docs):
    ev = find_evidence(docs)
    lab = collections.defaultdict(set)
    for e in ev:
        if e["kind"] == "treatment": lab[(e["doc"], e["start"])].add(e["step"])
    sents = case_sentences(docs)
    return sents, [sorted(lab.get((s["doc"], s["start"]), [])) for s in sents]

class TreatmentModel:
    def fit(self, cases):
        X, Y = [], []
        for docs in cases:
            s, y = silver(docs); X += [x["quote"] for x in s]; Y += y
        self.mlb = MultiLabelBinarizer(classes=TREAT_STEPS); Yb = self.mlb.fit_transform(Y)
        self.vec = make_union(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30000),
                              TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=20000))
        Xv = self.vec.fit_transform(X)
        self.clf = OneVsRestClassifier(LogisticRegression(C=4, solver="liblinear", max_iter=200)).fit(Xv, Yb)
        return self

    def evidence(self, docs, thr=0.5):
        sents = case_sentences(docs)
        if not sents: return []
        P = self.clf.predict_proba(self.vec.transform([s["quote"] for s in sents]))
        ev = []
        for s, p in zip(sents, P):
            for j, step in enumerate(self.mlb.classes_):
                if p[j] >= thr:
                    ev.append(dict(s, step=step, rule="ml", label=f"Model: {step}", kind="treatment", prob=round(float(p[j]), 3)))
        return ev

def grade(ev):
    g, _, alts = grade_from_facts(build_facts(ev)); return g

if __name__ == "__main__":
    xmldir, labels = sys.argv[1], sys.argv[2]
    lab = pd.read_csv(labels, sep=";"); lab["grade"] = lab["grade"].astype(str)
    D = {p: parse_case(os.path.join(xmldir, f"{p}_documents_content.xml"))[1] for p in lab.pseudonym}
    tmpl = lab.dindo_clavien_raw.values
    comp = sorted(set(tmpl) - {"bez komplikací"}); K = 7
    groups = [comp[i::K] for i in range(K)]
    rng = np.random.RandomState(0); z = np.where(lab.grade == "0")[0]; rng.shuffle(z); zp = np.array_split(z, K)
    pred = np.empty(len(lab), dtype=object)
    for i, grp in enumerate(groups):
        te = np.concatenate([np.where(np.isin(tmpl, grp))[0], zp[i]]); tr = np.setdiff1d(np.arange(len(lab)), te)
        m = TreatmentModel().fit([D[p] for p in lab.pseudonym.iloc[tr]])
        for k in te: pred[k] = grade(m.evidence(D[lab.pseudonym.iloc[k]]))
    lab["ml_tree"] = pred
    print("leave-type-out  treatment model + CD tree: acc %.3f  macroF1 %.3f" % (
        accuracy_score(lab.grade, pred), f1_score(lab.grade, pred, average="macro", labels=GRADES, zero_division=0)))
    e = lab[lab.ml_tree != lab.grade]
    print(e.groupby(["dindo_clavien_raw", "ml_tree"]).size().sort_values(ascending=False).head(12).to_string())
    lab[["pseudonym", "grade", "ml_tree"]].to_csv("ml_tree_eval.csv", index=False)
