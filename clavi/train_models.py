"""Train and evaluate two learned models next to the rules.
A) case model: whole post-operative text -> grade (TF-IDF word+char n-grams, logistic regression)
B) sentence model: each sentence -> which grade it points to (weak labels), case grade = strongest sentence
Two evaluations:
  1. stratified 5-fold CV (same complication types seen in training)
  2. leave-complication-type-out: the model never saw that type of complication (generalisation test)
"""
import sys, os, re, glob, collections, json
import numpy as np, pandas as pd
import xml.etree.ElementTree as ET
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_union
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cdc_engine import analyse, GRADES

xmldir, labels = sys.argv[1], sys.argv[2]
lab = pd.read_csv(labels, sep=';'); lab['grade'] = lab['grade'].astype(str)
NUM = re.compile(r'\d+([,.]\d+)?')
def norm(s): return NUM.sub('#', s.strip())

def post_sentences(pid):
    r = ET.parse(os.path.join(xmldir, f'{pid}_documents_content.xml')).getroot()
    out = []
    for d in r.iter('Document'):
        t = (d.findtext('Content') or '').strip(); ds = d.get('DateStart') or ''
        if not t or not ds.startswith('D+'): continue
        if d.get('TypDokumentu') == 'INP.ZaverecnaZprava': t = t.split('[ Ostatní údaje')[0]
        for s in re.split(r'(?<=[.!?])\s+|\n', t):
            if len(s.strip()) > 12: out.append(s.strip())
    return out

S = {p: post_sentences(p) for p in lab.pseudonym}
lab['text'] = [' \n'.join(S[p]) for p in lab.pseudonym]
rules_pred = {p: analyse(os.path.join(xmldir, f'{p}_documents_content.xml'))['grade'] for p in lab.pseudonym}
lab['rules'] = lab.pseudonym.map(rules_pred)

def vec(char=True):
    w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=30000)
    if not char: return w
    return make_union(w, TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=20000))

# ---------- folds
strat = lab.grade.where(lab.grade != 'V', 'IVb')
folds_cv = list(StratifiedKFold(5, shuffle=True, random_state=0).split(lab, strat))
# leave-complication-type-out: each complicated template is held out once (grade 0 split into 5 random parts)
tmpl = lab.dindo_clavien_raw.values
comp_templates = sorted(set(tmpl) - {'bez komplikací'})
rng = np.random.RandomState(0); zero_idx = np.where(lab.grade == '0')[0]; rng.shuffle(zero_idx)
zero_parts = np.array_split(zero_idx, len(comp_templates))
K = 7
groups = [comp_templates[i::K] for i in range(K)]
zero_parts = np.array_split(zero_idx, K)
folds_lto = []
for i, grp in enumerate(groups):
    te = np.concatenate([np.where(np.isin(tmpl, grp))[0], zero_parts[i]])
    tr = np.setdiff1d(np.arange(len(lab)), te)
    folds_lto.append((tr, te))

def case_model(folds):
    pred = np.empty(len(lab), dtype=object)
    for tr, te in folds:
        v = vec(); X = v.fit_transform(lab.text.iloc[tr])
        clf = LogisticRegression(max_iter=4000, C=10, class_weight='balanced').fit(X, lab.grade.iloc[tr])
        pred[te] = clf.predict(v.transform(lab.text.iloc[te]))
    return pred

def sentence_labels(idx):
    """weak labels: a sentence gets its case grade if it is rare in complication-free cases, else 'none'"""
    zero = [p for p in lab.pseudonym.iloc[idx][lab.grade.iloc[idx] == '0']]
    common = collections.Counter(norm(s) for p in zero for s in set(S[p]))
    nz = max(len(zero), 1)
    X, y = [], []
    for p, g in zip(lab.pseudonym.iloc[idx], lab.grade.iloc[idx]):
        for s in S[p]:
            X.append(s); y.append(g if (g != '0' and common[norm(s)] / nz < 0.01) else 'none')
    return X, y

def sentence_model(folds, thr=0.5):
    pred = np.empty(len(lab), dtype=object)
    for tr, te in folds:
        Xs, ys = sentence_labels(tr)
        v = vec(char=False); X = v.fit_transform(Xs)
        clf = LogisticRegression(max_iter=4000, C=5, class_weight='balanced').fit(X, ys)
        cls = list(clf.classes_)
        for i in te:
            P = clf.predict_proba(v.transform(S[lab.pseudonym.iloc[i]]))  # per-sentence probabilities
            best, bestp = '0', 0
            for g in GRADES[1:]:
                if g in cls:
                    p = P[:, cls.index(g)].max()
                    # severity-first: take the most severe grade whose strongest sentence is confident
                    if p >= thr: best = g
            pred[i] = best
    return pred

def report(name, pred):
    a = accuracy_score(lab.grade, pred); f = f1_score(lab.grade, pred, average='macro', labels=GRADES, zero_division=0)
    return name, round(a, 3), round(f, 3)

rows = []
for fname, folds in [('stratified CV', folds_cv), ('leave-type-out', folds_lto)]:
    cm = case_model(folds); sm = sentence_model(folds)
    for name, p in [('rules', lab.rules.values), ('case model', cm), ('sentence model', sm)]:
        r = report(name, p); rows.append((fname,) + r)
    lab[f'case_{fname}'] = cm; lab[f'sent_{fname}'] = sm
print(pd.DataFrame(rows, columns=['evaluation', 'method', 'accuracy', 'macro_F1']).to_string(index=False))
# where do learned models fail on unseen complication types?
e = lab[lab['sent_leave-type-out'] != lab.grade]
print('\nsentence model errors on unseen complication types:')
print(e.groupby(['dindo_clavien_raw', 'sent_leave-type-out']).size().sort_values(ascending=False).head(15).to_string())
lab.drop(columns=['text']).to_csv('model_eval.csv', index=False)
