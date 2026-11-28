"""
Modul shody / triage.

Finální stupeň VŽDY pochází z klinického stromu (vysvětlitelný, s citacemi).
Ostatní vrstvy stupeň nemění – jen rozhodují, zda je případ "auto" (vše souhlasí) nebo "review" (lékař),
a vysvětlují proč.
"""
from __future__ import annotations

from common import steps


def decide(tree: dict, opinions: dict[str, str], conformal_set: list[str] | None,
           candidates: list[dict], cfg: dict) -> dict:
    a = cfg["agreement"]
    g = tree["grade"]
    reasons: list[str] = []

    if a["review_on_tree_flags"]:
        reasons += [f"Strom: {f}" for f in tree["flags"]]

    voters = {k: v for k, v in opinions.items() if k in a["voters"] and v is not None}
    agree = [k for k, v in voters.items() if steps(v, g) <= a["tolerance_steps"]]
    frac = len(agree) / len(voters) if voters else 1.0
    if voters and frac < a["min_agree_fraction"]:
        dis = ", ".join(f"{k}={v}" for k, v in voters.items() if k not in agree)
        reasons.append(f"Nesouhlas modelů se stromem ({g}): {dis}")

    if conformal_set is not None:
        if g not in conformal_set:
            reasons.append(f"Stupeň stromu {g} není v conformal množině {conformal_set}")
        if len(conformal_set) > a["max_conformal_set_size"]:
            reasons.append(f"Statistická nejistota: možné stupně {conformal_set}")

    if a["review_on_candidates"] and candidates:
        reasons.append("Klasifikátor vět navrhuje fakty, které pravidla nenašla: "
                       + ", ".join(f"{c['fact_id']} ({c['prob']:.0%})" for c in candidates[:4]))

    max_dist = max([steps(v, g) for v in voters.values()] + [0])
    status = "review" if reasons else "auto"
    return {
        "suggested_grade": g,
        "final_grade": None if (status == "review" and a["abstain_on_review"]) else g,
        "status": status,
        "priority": "high" if (max_dist >= 2 or (conformal_set and g not in conformal_set)) else "normal",
        "agree_fraction": round(frac, 2),
        "max_step_disagreement": max_dist,
        "reasons": reasons,
    }
