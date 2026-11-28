"""
Jistota výsledku = srovnání všech modelů + kalibrace na minulých případech.

1) Každý model dá rozdělení pravděpodobností přes 8 stupňů:
     klinický strom   – jistota podle počtu důkazů a varování (high 0.90 / medium 0.70 / low 0.50),
                        zbytek se rozdělí na sousední stupně
     ML modely        – jejich predict_proba (pořadová regrese, RF, LightGBM, textový model, kNN …)
2) Rozdělení se zprůměrují s VAHAMI = přesnost modelu na trénovacích datech (out-of-fold).
   Lepší model má větší slovo. Výsledek = "pravděpodobnost stupňů podle všech modelů".
3) ODHAD SPRÁVNOSTI = kolik pravděpodobnosti dávají modely dohromady navrženému stupni
   (stejné číslo jako sloupec navrženého stupně v grafu "Všechny modely dohromady").
4) KONTROLA na minulých případech (OOF, poctivě): skóre se rozdělí do pásem a pro každé pásmo
   se uloží, jak často byl navržený stupeň opravdu správný -> "měl systém pravdu v k z n".
   V report.md je pak vidět, zda odhad odpovídá skutečné přesnosti (Brier skóre).
"""
from __future__ import annotations

import numpy as np

from common import GRADES, G2I

TREE_CONF = {"high": 0.90, "medium": 0.70, "low": 0.50}
BINS = [0.0, 0.4, 0.6, 0.8, 1.01]
MODEL_LABEL = {
    "clinical_tree": "Klinický strom",
    "ordinal_logistic": "Pořadová regrese",
    "random_forest": "Random Forest",
    "lightgbm": "LightGBM",
    "decision_tree": "Naučený strom",
    "text_model": "Textový model",
    "knn": "Podobní pacienti",
}


def tree_distribution(tree: dict) -> np.ndarray:
    p = np.zeros(len(GRADES))
    i = G2I[tree["grade"]]
    c = TREE_CONF.get(tree.get("confidence"), 0.7)
    p[i] = c
    nb = [j for j in (i - 1, i + 1) if 0 <= j < len(GRADES)]
    for j in nb:
        p[j] += (1 - c) / len(nb)
    return p


def combine(tree: dict, probs: dict[str, list], weights: dict[str, float]) -> np.ndarray:
    dists = {"clinical_tree": tree_distribution(tree)}
    dists.update({n: np.asarray(p, float) for n, p in probs.items()})
    w = np.array([weights.get(n, 0.5) for n in dists])
    P = np.array([dists[n] for n in dists])
    out = (w[:, None] * P).sum(0) / w.sum()
    return out / out.sum()


def fit(tree_grades: list[str], labels: list[str], oof: dict[str, np.ndarray], tree_conf: list[str]) -> dict:
    """Natrénuje váhy a kalibraci na trénovacích případech (OOF pravděpodobnosti)."""
    y = np.array([G2I[g] for g in labels])
    weights = {n: float(max((p.argmax(1) == y).mean(), 0.05)) for n, p in oof.items()}
    weights["clinical_tree"] = float(max(np.mean([t == l for t, l in zip(tree_grades, labels)]), 0.05))
    scores, correct = [], []
    for i, (tg, lab) in enumerate(zip(tree_grades, labels)):
        tree = {"grade": tg, "confidence": tree_conf[i]}
        dist = combine(tree, {n: p[i] for n, p in oof.items()}, weights)
        scores.append(float(dist[G2I[tg]]))
        correct.append(tg == lab)
    scores, correct = np.array(scores), np.array(correct)
    bins = []
    for lo, hi in zip(BINS, BINS[1:]):
        m = (scores >= lo) & (scores < hi)
        bins.append({"lo": lo, "hi": min(hi, 1.0), "n": int(m.sum()), "k": int(correct[m].sum())})
    return {"weights": weights, "bins": bins, "n": int(len(y)),
            "overall_k": int(correct.sum()), "overall_n": int(len(correct))}


def assess(tree: dict, probs: dict[str, list], calib: dict | None) -> dict:
    """Jistota pro jednoho pacienta."""
    g = tree["grade"]
    weights = (calib or {}).get("weights", {})
    dist = combine(tree, probs, weights) if probs else tree_distribution(tree)
    score = float(dist[G2I[g]])

    per_model = [{"model": "clinical_tree", "název": MODEL_LABEL["clinical_tree"], "stupeň": g,
                  "p_navrhu": TREE_CONF.get(tree.get("confidence"), 0.7),
                  "váha": weights.get("clinical_tree"), "souhlasí": True}]
    for n, p in probs.items():
        p = np.asarray(p, float)
        mg = GRADES[int(p.argmax())]
        per_model.append({"model": n, "název": MODEL_LABEL.get(n, n), "stupeň": mg,
                          "p_navrhu": float(p[G2I[g]]), "váha": weights.get(n), "souhlasí": mg == g})

    if calib and probs:
        b = next((b for b in calib["bins"] if b["lo"] <= score < b["hi"] or (score >= b["lo"] and b["hi"] >= 1.0)),
                 calib["bins"][-1])
        if b["n"] == 0:      # prázdné pásmo -> celková úspěšnost
            k, n = calib["overall_k"], calib["overall_n"]
        else:
            k, n = b["k"], b["n"]
        p_correct = score                         # zobrazené číslo = sloupec navrženého stupně v grafu
        basis = (f"Kontrola na minulých případech: při podobné shodě modelů ({b['lo']:.0%}–{b['hi']:.0%}) "
                 f"měl systém pravdu v {k} z {n}.")
    else:
        p_correct, k, n = score, None, None
        basis = ("Modely zatím nejsou natrénované – jistota vychází jen z klinického stromu "
                 "(počet důkazů a varování). Spusťte `python src/run_all.py`.")
    level = "vysoká" if p_correct >= 0.8 else "střední" if p_correct >= 0.5 else "nízká"
    return {
        "grade": g,
        "p_correct": round(p_correct, 3),
        "level": level,
        "score": round(score, 3),
        "distribution": [round(float(v), 4) for v in dist],
        "alternative": GRADES[int(np.argsort(dist)[-2])] if dist.max() > 0 else None,
        "per_model": per_model,
        "n_agree": sum(m["souhlasí"] for m in per_model),
        "n_models": len(per_model),
        "calibration_k": k, "calibration_n": n,
        "historical_rate": round((k + 1) / (n + 2), 3) if n else None,
        "basis": basis,
    }


def apply_to_decision(dec: dict, conf: dict, cfg: dict) -> dict:
    """Nízká jistota -> případ k posouzení lékařem."""
    thr = cfg.get("agreement", {}).get("min_confidence", 0.8)
    if conf["p_correct"] < thr:
        dec = {**dec, "status": "review" if dec["status"] == "auto" else dec["status"],
               "reasons": dec["reasons"] + [f"Odhad správnosti {conf['p_correct']:.0%} je pod prahem {thr:.0%}"]}
        if dec["status"] == "review" and cfg["agreement"].get("abstain_on_review"):
            dec["final_grade"] = None
    return dec
