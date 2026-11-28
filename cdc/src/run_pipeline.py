"""
End-to-end: XML -> preprocessing -> fakty -> CD strom -> výsledky (JSON pro dashboard) + vyhodnocení.

  python src/run_pipeline.py data/raw data/labels.csv data/results
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from preprocess import load_case, compressed_timeline       # noqa: E402
from facts import extract_facts, facts_to_json              # noqa: E402
from cd_tree import evaluate, GRADES                        # noqa: E402


def load_labels(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["pseudonym"]: r for r in csv.DictReader(f, delimiter=";")}


def macro_f1(pairs: list[tuple[str, str]], classes: list[str]) -> tuple[float, dict]:
    per = {}
    for c in classes:
        tp = sum(1 for t, p in pairs if t == c and p == c)
        fp = sum(1 for t, p in pairs if t != c and p == c)
        fn = sum(1 for t, p in pairs if t == c and p != c)
        if tp + fp + fn == 0:
            continue
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per[c] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return (sum(per.values()) / len(per) if per else 0.0), per


def main(raw: str, labels_csv: str, out: str) -> None:
    raw_p, out_p = Path(raw), Path(out)
    out_p.mkdir(parents=True, exist_ok=True)
    labels = load_labels(Path(labels_csv)) if labels_csv and Path(labels_csv).exists() else {}

    pairs, rows = [], []
    for f in sorted(raw_p.glob("*.xml")):
        case = load_case(f)
        facts = extract_facts(case)
        res = evaluate(facts)
        lab = labels.get(case["pseudonym"], {})
        true = lab.get("grade")
        result = {
            "pseudonym": case["pseudonym"],
            "prediction": res.to_json(),
            "facts": facts_to_json(facts),
            "label": {"grade": true, "raw": lab.get("dindo_clavien_raw")} if lab else None,
            "case": case,
            "timeline_text": compressed_timeline(case),
        }
        (out_p / f"{case['pseudonym']}.result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
        if true is not None:
            pairs.append((true, res.grade))
        rows.append((case["pseudonym"], true, res.grade, res.status, res.confidence, res.cci_lower_bound,
                     res.decisive_node, res.flags, lab.get("dindo_clavien_raw", "")))

    print(f"{'case':10} {'true':5} {'pred':5} {'ok':3} {'status':7} {'conf':6} {'CCI':>5}  decisive / label")
    for r in rows:
        ok = "✓" if r[1] == r[2] else ("✗" if r[1] else "")
        print(f"{r[0]:10} {str(r[1]):5} {r[2]:5} {ok:3} {r[3]:7} {r[4]:6} {r[5]:5}  {r[6]} | {r[8]}")
        for fl in r[7]:
            print(f"{'':12}⚑ {fl}")

    if pairs:
        acc = sum(t == p for t, p in pairs) / len(pairs)
        mf1, per = macro_f1(pairs, GRADES)
        auto = [(r[1], r[2]) for r in rows if r[3] == "auto" and r[1]]
        auto_acc = sum(t == p for t, p in auto) / len(auto) if auto else float("nan")
        print(f"\nN={len(pairs)}  accuracy={acc:.3f}  macro-F1={mf1:.3f}  "
              f"auto-coverage={len(auto)}/{len(pairs)}  auto-accuracy={auto_acc:.3f}")
        cm = defaultdict(Counter)
        for t, p in pairs:
            cm[t][p] += 1
        present = [g for g in GRADES if any(g in (t, p) for t, p in pairs)]
        print("\nconfusion (rows=true, cols=pred)\n      " + " ".join(f"{g:>5}" for g in present))
        for t in present:
            print(f"{t:>5} " + " ".join(f"{cm[t][p]:>5}" for p in present))
        (out_p / "metrics.json").write_text(json.dumps(
            {"n": len(pairs), "accuracy": acc, "macro_f1": mf1, "per_class_f1": per,
             "auto_coverage": len(auto) / len(pairs), "auto_accuracy": auto_acc,
             "confusion": {t: dict(cm[t]) for t in present}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:] + ["data/raw", "data/labels.csv", "data/results"][len(sys.argv) - 1:]
    main(*args[:3])
