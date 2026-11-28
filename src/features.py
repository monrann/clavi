"""
Převod faktů na tabulku příznaků pro modely "druhého názoru".

Záměrně NEpoužíváme stupeň ze stromu jako příznak – modely musí být nezávislé,
jinak by jen opakovaly strom a jejich souhlas by nic neznamenal.
"""
from __future__ import annotations

import math

import numpy as np

from facts import FACT_RULES

FACT_IDS = [r.fact_id for r in FACT_RULES]
ORGANS = [r.fact_id for r in FACT_RULES if r.fact_id.startswith("organ_")]

# Souhrnné příznaky po úrovních CD (doménová znalost, NE rozhodnutí stromu):
# model se dozví, že antiemetika a prokinetika patří do stejné skupiny, ale stupeň si odvodí sám.
TIER_GROUPS = {
    "tier_I": ["antiemetics", "ngs_reinsertion", "prokinetics", "electrolytes", "antipyretics",
               "diuretics", "bedside_wound", "prolonged_drainage"],
    "tier_II": ["therapeutic_atb", "transfusion", "parenteral_nutrition", "therapeutic_somatostatin",
                "antiarrhythmic", "therapeutic_anticoag"],
    "tier_III_intervention": ["reoperation", "intervention_no_ga"],
    "tier_III_general_anesthesia": ["anesthesia_general"],
    "tier_IV_icu": ["icu_unplanned", "mods"],
    "tier_V_death": ["death"],
    "serious_signal": ["sig_collection", "sig_leak", "sig_bleeding", "sig_infection"],
}
TIER_SUMMARY = True


def configure(cfg: dict) -> None:
    global TIER_SUMMARY
    TIER_SUMMARY = bool(cfg.get("features", {}).get("tier_summary", True))


def feature_names() -> list[str]:
    names = []
    for fid in FACT_IDS:
        names += [f"{fid}", f"{fid}__n", f"{fid}__excl", f"{fid}__day"]
    names += ["n_organs", "los_after_op", "n_postop_docs", "n_reop_protocols"]
    if TIER_SUMMARY:
        names += list(TIER_GROUPS)
    return names


def case_features(facts_json: dict, case: dict) -> list[float]:
    row = []
    for fid in FACT_IDS:
        f = facts_json.get(fid, {})
        ev = f.get("evidence", [])
        ex = f.get("excluded", [])
        day = f.get("first_day")
        row += [1.0 if f.get("present") else 0.0,
                math.log1p(len(ev)),
                math.log1p(len(ex)),
                float(day) if day is not None else -1.0]
    n_organs = sum(1 for o in ORGANS if facts_json.get(o, {}).get("present"))
    docs = case["documents"]
    row += [float(n_organs),
            float(case.get("discharge_day") or 0),
            float(sum(1 for d in docs if d["phase"] == "post_op")),
            float(sum(1 for d in docs if d["doc_type"] == "OPE.Protokol" and d["phase"] == "post_op"))]
    if TIER_SUMMARY:
        row += [float(sum(1 for f in fids if facts_json.get(f, {}).get("present")))
                for fids in TIER_GROUPS.values()]
    return row


def matrix(records: list[dict]) -> np.ndarray:
    return np.array([case_features(r["facts"], r["case"]) for r in records], dtype=float)


def postop_text(case: dict) -> str:
    """Informativní text po operaci – vstup pro textový model a kNN."""
    parts = []
    for d in case["documents"]:
        if d["phase"] in ("pre_op", "index_op"):
            continue
        parts += [l["text"] for l in d["lines"] if not l["boilerplate"]]
    return "\n".join(parts)
