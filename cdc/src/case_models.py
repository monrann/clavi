"""
Modely "druhého názoru" na stupeň CD (případová úroveň).

  decision_tree     – mělký strom nad fakty; pro srovnání s klinickým stromem (slajd "naučený vs. klinický")
  ordinal_logistic  – pořadová logistická regrese (Frank & Hall): ví, že 0 < I < II < ... < V
  random_forest     – náhodný les nad fakty; na malých datech stabilnější než boosting
  lightgbm          – gradient boosting nad fakty, umí důležitost příznaků (silnější až při stovkách případů)
  text_model        – TF-IDF + logistická regrese nad textem po operaci (nezávislý na faktech i regexech)

Všechny vracejí pravděpodobnosti v 8 sloupcích (pořadí GRADES), aby šly kombinovat a kalibrovat.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier

from common import GRADES, proba_full

warnings.filterwarnings("ignore", category=UserWarning)

try:
    from lightgbm import LGBMClassifier
    HAS_LGBM = True
except Exception:                                   # fallback bez lightgbm
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_LGBM = False


def resolve_class_weight(spec, y):
    """None | 'balanced' | 'balanced_sqrt' -> hodnota pro sklearn/LightGBM.
    balanced_sqrt = kompromis: vzácné třídy dostanou vyšší váhu, ale jen odmocninu z 'balanced'
    (při 1–5 případech na třídu plné 'balanced' vede k přeučení na jednotlivé pacienty)."""
    if spec != "balanced_sqrt":
        return spec
    y = np.asarray(y, dtype=int)
    classes, counts = np.unique(y, return_counts=True)
    w = np.sqrt(len(y) / (len(classes) * counts))
    return {int(c): float(v) for c, v in zip(classes, w)}


class OrdinalLogistic(BaseEstimator, ClassifierMixin):
    """Frank & Hall: pro každý práh k model P(y >= k); P(y = k) = P(y >= k) - P(y >= k+1)."""

    def __init__(self, C: float = 1.0, class_weight=None):
        self.C, self.class_weight = C, class_weight

    def fit(self, X, y):
        y = np.asarray(y, dtype=int)
        self.scaler_ = StandardScaler().fit(X)
        Xs = self.scaler_.transform(X)
        self.models_ = []
        # váhy tříd (stupňů) -> váhy vzorků; 'balanced' se aplikuje na každý práh zvlášť
        sw = None
        if isinstance(self.class_weight, dict):
            sw = np.array([self.class_weight.get(int(v), 1.0) for v in y])
        thr_cw = "balanced" if self.class_weight == "balanced" else None
        for k in range(1, len(GRADES)):
            t = (y >= k).astype(int)
            if t.min() == t.max():                       # práh bez obou tříd -> konstanta
                self.models_.append(float(t[0]))
            else:
                m = LogisticRegression(C=self.C, class_weight=thr_cw, max_iter=2000)
                self.models_.append(m.fit(Xs, t, sample_weight=sw))
        self.classes_ = np.arange(len(GRADES))
        return self

    def predict_proba(self, X):
        Xs = self.scaler_.transform(X)
        ge = np.ones((Xs.shape[0], len(GRADES) + 1))
        ge[:, -1] = 0.0
        for k, m in enumerate(self.models_, start=1):
            ge[:, k] = m if isinstance(m, float) else m.predict_proba(Xs)[:, 1]
        ge[:, 1:-1] = np.minimum.accumulate(ge[:, 1:-1], axis=1)   # monotonie P(y>=k)
        p = np.clip(ge[:, :-1] - ge[:, 1:], 0, None)
        return p / np.clip(p.sum(1, keepdims=True), 1e-9, None)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


def build_fact_models(cfg: dict, y) -> dict:
    cm = cfg["case_models"]
    cw = resolve_class_weight(cm.get("class_weight"), y)
    rf = cm.get("random_forest", {})
    models = {
        "decision_tree": DecisionTreeClassifier(max_depth=cm["decision_tree"]["max_depth"],
                                                class_weight=cw, random_state=0),
        "ordinal_logistic": OrdinalLogistic(C=cm["ordinal_logistic"]["C"], class_weight=cw),
        # Random Forest: průměr mnoha nezávislých stromů – na malých datech stabilnější než boosting
        "random_forest": RandomForestClassifier(n_estimators=rf.get("n_estimators", 300),
                                                max_depth=rf.get("max_depth"),
                                                min_samples_leaf=rf.get("min_samples_leaf", 1),
                                                class_weight=cw, random_state=0, n_jobs=-1),
    }
    lg = cm["lightgbm"]
    if HAS_LGBM:
        models["lightgbm"] = LGBMClassifier(n_estimators=lg["n_estimators"], learning_rate=lg["learning_rate"],
                                            num_leaves=lg["num_leaves"], min_child_samples=lg["min_child_samples"],
                                            class_weight=cw, random_state=0, verbose=-1)
    else:
        models["lightgbm"] = HistGradientBoostingClassifier(max_iter=lg["n_estimators"],
                                                            learning_rate=lg["learning_rate"], random_state=0)
    return models


def build_text_model(cfg: dict):
    t = cfg["text_model"]
    return make_pipeline(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=t["max_features"],
                        sublinear_tf=True, min_df=1),
        # textový model má vlastní váhy tříd – bez nich na malých datech odpovídá vždy "0"
        LogisticRegression(C=t["C"], class_weight=t.get("class_weight", "balanced"), max_iter=3000))


def predict_full(model, X) -> np.ndarray:
    return proba_full(model.classes_, model.predict_proba(X))


def _folds(y, n_max=5):
    counts = np.bincount(y, minlength=len(GRADES))
    min_c = counts[counts > 0].min()
    n = int(min(n_max, max(2, min_c), len(y)))
    if min_c >= 2:
        return StratifiedKFold(n_splits=n, shuffle=True, random_state=0), n
    return KFold(n_splits=min(n_max, len(y)), shuffle=True, random_state=0), min(n_max, len(y))


def _restrict_class_weight(model, y_fold) -> None:
    """LightGBM odmítne váhu pro třídu, která ve foldu chybí -> ponecháme jen přítomné třídy."""
    cw = model.get_params().get("class_weight") if hasattr(model, "get_params") else None
    if isinstance(cw, dict):
        present = set(int(v) for v in y_fold)
        model.set_params(class_weight={k: v for k, v in cw.items() if k in present})


def out_of_fold(model, X, y) -> np.ndarray:
    """Pravděpodobnosti 'mimo fold' na trénovacích datech – pro poctivou kalibraci conformal i pro hodnocení."""
    y = np.asarray(y, dtype=int)
    oof = np.zeros((len(y), len(GRADES)))
    splitter, _ = _folds(y)
    for tr, va in splitter.split(X if not isinstance(X, list) else np.zeros(len(y)), y):
        Xtr = [X[i] for i in tr] if isinstance(X, list) else X[tr]
        Xva = [X[i] for i in va] if isinstance(X, list) else X[va]
        if len(set(y[tr])) < 2:                      # degenerovaný fold
            oof[va, y[tr][0]] = 1.0
            continue
        m = clone(model)
        _restrict_class_weight(m, y[tr])
        m.fit(Xtr, y[tr])
        oof[va] = predict_full(m, Xva)
    return oof


def tree_rules_text(model, feature_names: list[str]) -> str:
    """Naučený strom jako čitelná pravidla (pro dashboard / slajd)."""
    names = [GRADES[int(c)] for c in model.classes_]
    txt = export_text(model, feature_names=feature_names, max_depth=6)
    for i, n in enumerate(names):
        txt = txt.replace(f"class: {model.classes_[i]}", f"stupeň: {n}")
    return txt


def feature_importance(model, feature_names: list[str], top: int = 15) -> list[tuple[str, float]]:
    imp = getattr(model, "feature_importances_", None)
    if imp is None:
        return []
    order = np.argsort(imp)[::-1][:top]
    total = imp.sum() or 1
    return [(feature_names[i], float(imp[i] / total)) for i in order if imp[i] > 0]
