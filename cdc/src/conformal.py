"""
Conformal prediction – poctivá nejistota.

Místo jednoho stupně vrací MNOŽINU stupňů, která pravý stupeň obsahuje s pravděpodobností >= 1 - alpha
(např. 90 %). Množina {IIIa} = jistota; {IIIa, IIIb} = model váhá mezi dvěma stupni -> lékař.

Kalibrace: skóre nekonformity s = 1 - p(pravý stupeň) na out-of-fold predikcích trénovacích dat
(split/CV conformal), práh q = kvantil ceil((n+1)(1-alpha))/n.
"""
from __future__ import annotations

import math

import numpy as np

from common import GRADES


class ConformalGrader:
    def __init__(self, alpha: float = 0.1):
        self.alpha = alpha
        self.q = 1.0

    def fit(self, oof_proba: np.ndarray, y: np.ndarray) -> "ConformalGrader":
        y = np.asarray(y, dtype=int)
        scores = 1.0 - oof_proba[np.arange(len(y)), y]
        n = len(scores)
        level = min(1.0, math.ceil((n + 1) * (1 - self.alpha)) / n)
        self.q = float(np.quantile(scores, level, method="higher"))
        self.n_cal = n
        return self

    def predict_set(self, proba: np.ndarray) -> list[str]:
        idx = [i for i, p in enumerate(proba) if 1.0 - p <= self.q + 1e-12]
        if not idx:
            idx = [int(np.argmax(proba))]
        return [GRADES[i] for i in idx]
