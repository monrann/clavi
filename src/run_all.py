"""
Celá pipeline v pěti krocích.

  python3 src/run_all.py                    # vše: prepare -> split -> train -> predict -> evaluate
  python3 src/run_all.py --stage train      # jen jeden krok (předchozí kroky musí být hotové)
  python3 src/run_all.py --config jiny.yaml

  1 prepare   XML -> časová osa -> fakty (regex [+ LLM]) -> klinický strom      => data/work/cases/*.json
  2 split     stratifikované rozdělení train/test (pevný seed)                  => data/work/split.csv
  3 train     klasifikátor vět, modely nad fakty, textový model, kNN, conformal => models/*.pkl
  4 predict   všechny vrstvy pro každý případ + modul shody + opravy lékařů     => data/results/*.result.json
  5 evaluate  metriky na TESTU (+ out-of-fold na train)                         => data/results/metrics.json, report.md
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common import GRADES, G2I, load_config, write_json, read_json, save_pickle, load_pickle, steps  # noqa: E402
from preprocess import load_case, compressed_timeline  # noqa: E402
from facts import extract_facts, facts_to_json, facts_from_json  # noqa: E402
from cd_tree import evaluate as tree_evaluate  # noqa: E402
import features as F  # noqa: E402
import case_models as CM  # noqa: E402
from sentence_clf import SentenceFactClassifier  # noqa: E402
from knn import CaseKNN  # noqa: E402
from conformal import ConformalGrader  # noqa: E402
from agreement import decide  # noqa: E402
import confidence as CONF  # noqa: E402


# --------------------------------------------------------------------------- helpers
def load_labels(path: str) -> dict[str, dict]:
    if not Path(path).exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["pseudonym"]: r for r in csv.DictReader(f, delimiter=";")}


def load_corrections(path: str) -> dict[str, dict]:
    """Poslední oprava lékaře pro každý případ (audit log je append-only)."""
    out = {}
    if Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                c = json.loads(line)
                out[c["pseudonym"]] = c
    return out


def records(cfg: dict, split: str | None = None) -> list[dict]:
    work = Path(cfg["paths"]["work"]) / "cases"
    sp = read_split(cfg)
    recs = []
    for p in sorted(work.glob("*.json")):
        r = read_json(p)
        r["split"] = sp.get(r["pseudonym"], "unlabeled")
        if split is None or r["split"] == split:
            recs.append(r)
    return recs


def read_split(cfg: dict) -> dict[str, str]:
    p = Path(cfg["paths"]["work"]) / "split.csv"
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        return {r["pseudonym"]: r["split"] for r in csv.DictReader(f)}


# --------------------------------------------------------------------------- 1 prepare
def stage_prepare(cfg: dict) -> None:
    raw = Path(cfg["paths"]["raw"])
    work = Path(cfg["paths"]["work"]) / "cases"
    labels = load_labels(cfg["paths"]["labels"])
    files = sorted(raw.glob("*.xml"))
    if not files:
        raise SystemExit(f"V {raw} nejsou žádné XML soubory.")
    use_llm = cfg["llm"]["enabled"]
    if use_llm:
        import os
        os.environ["LLM_URL"], os.environ["LLM_MODEL"] = cfg["llm"]["url"], cfg["llm"]["model"]
        import llm_extract as L
    t0 = time.time()
    for i, f in enumerate(files, 1):
        case = load_case(f)
        facts = extract_facts(case)
        extra = []
        if use_llm:
            try:
                lf, rejected = L.llm_facts(case)
                facts, dis = L.merge(facts, lf)
                extra = [f"Neshoda regex/LLM – {d}" for d in dis]
            except Exception as e:
                extra = [f"LLM nedostupné: {e}"]
        tree = tree_evaluate(facts, extra_flags=extra)
        lab = labels.get(case["pseudonym"])
        write_json(work / f"{case['pseudonym']}.json", {
            "pseudonym": case["pseudonym"],
            "label": {"grade": lab["grade"], "raw": lab.get("dindo_clavien_raw"),
                      "sex": lab.get("_sex"), "age": lab.get("_age_at_op")} if lab else None,
            "case": case,
            "facts": facts_to_json(facts),
            "tree": tree.to_json(),
            "timeline_text": compressed_timeline(case),
        })
        if i % 50 == 0 or i == len(files):
            print(f"  prepare {i}/{len(files)}  ({time.time() - t0:.0f} s)")


# --------------------------------------------------------------------------- 2 split
def stage_split(cfg: dict) -> None:
    from sklearn.model_selection import train_test_split
    recs = records(cfg)
    lab = [(r["pseudonym"], r["label"]["grade"]) for r in recs if r["label"]]
    ids = [p for p, _ in lab]
    y = [g for _, g in lab]
    cnt = Counter(y)
    strat_ids = [p for p, g in lab if cnt[g] >= 2]
    strat_y = [g for p, g in lab if cnt[g] >= 2]
    single = [p for p, g in lab if cnt[g] < 2]          # třída s 1 případem -> vždy train
    tr, te = train_test_split(strat_ids, test_size=cfg["split"]["test_size"],
                              random_state=cfg["split"]["seed"], stratify=strat_y)
    split = {p: "train" for p in tr + single} | {p: "test" for p in te}
    p = Path(cfg["paths"]["work"]) / "split.csv"
    with open(p, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pseudonym", "split", "grade"])
        for pid, g in lab:
            w.writerow([pid, split[pid], g])
    by = Counter((split[p], g) for p, g in lab)
    print("  split  " + "  ".join(f"{g}: {by[('train', g)]}/{by[('test', g)]}" for g in GRADES if cnt[g]),
          "(train/test)")
    if single:
        print(f"  pozor: třídy s jediným případem jsou jen v train: {single}")


# --------------------------------------------------------------------------- 3 train
def stage_train(cfg: dict) -> None:
    train = records(cfg, "train")
    if len(train) < 4:
        raise SystemExit("Málo trénovacích případů (potřeba aspoň 4).")
    mdir = Path(cfg["paths"]["models"])
    F.configure(cfg)
    y = np.array([G2I[r["label"]["grade"]] for r in train])
    X = F.matrix(train)
    texts = [F.postop_text(r["case"]) for r in train]
    oof = {}

    if cfg["sentence_classifier"]["enabled"]:
        sc = SentenceFactClassifier(cfg).fit([r["case"] for r in train])
        save_pickle(mdir / "sentence_clf.pkl", sc)
        print(f"  sentence_clf: {sc.n_train_sentences} vět, faktů: {len(getattr(sc, 'labels_', []))}")

    fact_models = CM.build_fact_models(cfg, y)
    for name, m in fact_models.items():
        oof[name] = CM.out_of_fold(m, X, y)
        m.fit(X, y)
        save_pickle(mdir / f"{name}.pkl", m)
        acc = (oof[name].argmax(1) == y).mean()
        print(f"  {name:17} OOF accuracy {acc:.3f}")

    if cfg["text_model"]["enabled"]:
        tm = CM.build_text_model(cfg)
        oof["text_model"] = CM.out_of_fold(tm, texts, y)
        tm.fit(texts, y)
        save_pickle(mdir / "text_model.pkl", tm)
        print(f"  {'text_model':17} OOF accuracy {(oof['text_model'].argmax(1) == y).mean():.3f}")

    knn = CaseKNN(cfg).fit(texts, [r["label"]["grade"] for r in train], [r["pseudonym"] for r in train],
                           [r["label"]["raw"] for r in train])
    save_pickle(mdir / "knn.pkl", knn)
    oof["knn"] = np.array([CaseKNN.vote(knn.neighbors(t, exclude_id=r["pseudonym"]))
                           for t, r in zip(texts, train)])
    print(f"  {'knn':17} LOO accuracy {(oof['knn'].argmax(1) == y).mean():.3f}")

    if cfg["conformal"]["enabled"]:
        base = cfg["conformal"]["base_model"]
        cg = ConformalGrader(cfg["conformal"]["alpha"]).fit(oof[base], y)
        save_pickle(mdir / "conformal.pkl", cg)
        print(f"  conformal ({base}): práh q = {cg.q:.3f} na {cg.n_cal} případech")

    save_pickle(mdir / "oof.pkl", {"ids": [r["pseudonym"] for r in train], "oof": oof})

    # jistota výsledku: váhy modelů + kalibrace na OOF (jak často byl navržený stupeň správně)
    calib = CONF.fit([r["tree"]["grade"] for r in train], [r["label"]["grade"] for r in train], oof,
                     [r["tree"]["confidence"] for r in train])
    save_pickle(mdir / "confidence.pkl", calib)
    print("  jistota: váhy " + ", ".join(f"{k}={v:.2f}" for k, v in calib["weights"].items()))
    print("  kalibrace: " + "; ".join(f"skóre {b['lo']:.0%}–{b['hi']:.0%}: {b['k']}/{b['n']} správně"
                                      for b in calib["bins"]))

    names = F.feature_names()
    write_json(Path(cfg["paths"]["results"]) / "model_insights.json", {
        "learned_tree_rules": CM.tree_rules_text(fact_models["decision_tree"], names),
        "lightgbm_importance": CM.feature_importance(fact_models["lightgbm"], names),
        "random_forest_importance": CM.feature_importance(fact_models["random_forest"], names),
        "decision_tree_importance": CM.feature_importance(fact_models["decision_tree"], names),
        "n_train": len(train),
    })


# --------------------------------------------------------------------------- 4 predict
def stage_predict(cfg: dict) -> None:
    F.configure(cfg)
    mdir = Path(cfg["paths"]["models"])
    res_dir = Path(cfg["paths"]["results"])
    load = lambda n: load_pickle(mdir / f"{n}.pkl") if (mdir / f"{n}.pkl").exists() else None  # noqa: E731
    sc, knn, cg, calib = load("sentence_clf"), load("knn"), load("conformal"), load("confidence")
    fact_models = {n: load(n) for n in ("decision_tree", "ordinal_logistic", "random_forest", "lightgbm") if load(n)}
    tm = load("text_model")
    oof = load("oof") or {"ids": [], "oof": {}}
    oof_idx = {pid: i for i, pid in enumerate(oof["ids"])}
    corrections = load_corrections(cfg["paths"]["corrections"])

    allr = records(cfg)
    for r in allr:
        pid = r["pseudonym"]
        x = np.array([F.case_features(r["facts"], r["case"])])
        text = F.postop_text(r["case"])
        probs = {}
        in_train = pid in oof_idx
        for n, m in fact_models.items():          # train -> OOF (poctivě), jinak model
            probs[n] = oof["oof"][n][oof_idx[pid]] if in_train else CM.predict_full(m, x)[0]
        if tm is not None:
            probs["text_model"] = oof["oof"]["text_model"][oof_idx[pid]] if in_train else \
                CM.predict_full(tm, [text])[0]
        neigh = knn.neighbors(text, exclude_id=pid) if knn else []
        if knn:
            probs["knn"] = CaseKNN.vote(neigh)
        opinions = {n: GRADES[int(np.argmax(p))] for n, p in probs.items()}

        base = cfg["conformal"]["base_model"]
        cset = cg.predict_set(probs[base]) if (cg and base in probs) else None
        present = {k for k, f in r["facts"].items() if f["present"]}
        cands = [c for c in sc.candidates(r["case"]) if c["fact_id"] not in present] if sc else []

        tree = r["tree"]
        corr = corrections.get(pid)
        if corr:                                  # oprava lékaře má přednost – přepočet stromu
            tree = tree_evaluate(facts_from_json(r["facts"]), corr["overrides"]).to_json()
        dec = decide(tree, opinions, cset, cands, cfg)
        conf = CONF.assess(tree, probs, calib)
        dec = CONF.apply_to_decision(dec, conf, cfg)
        if corr:
            final = corr.get("grade_override") or tree["grade"]     # lékař mohl stupeň zvolit i přímo
            changed = bool(corr["overrides"]) or final != tree["grade"]
            dec.update({"status": "corrected" if changed else "confirmed", "final_grade": final,
                        "reasons": [f"Opraveno lékařem ({corr.get('user', '?')}, {corr.get('timestamp', '')}): "
                                    f"{corr.get('reason', '')}"] + dec["reasons"]})

        write_json(res_dir / f"{pid}.result.json", {
            **{k: r[k] for k in ("pseudonym", "split", "label", "case", "facts", "timeline_text")},
            "tree": tree,
            "tree_original": r["tree"],
            "opinions": opinions,
            "probabilities": {n: [round(float(v), 4) for v in p] for n, p in probs.items()},
            "conformal_set": cset,
            "neighbors": neigh,
            "candidates": cands,
            "decision": dec,
            "confidence": conf,
            "correction": corr,
        })
    print(f"  predict: {len(allr)} případů -> {res_dir}")


# --------------------------------------------------------------------------- 5 evaluate
def _metrics(y_true: list[str], y_pred: list[str]) -> dict:
    from sklearn.metrics import f1_score, cohen_kappa_score
    if not y_true:
        return {}
    yt = [G2I[g] for g in y_true]
    yp = [G2I[g] for g in y_pred]
    present = sorted(set(yt))
    return {
        "n": len(yt),
        "accuracy": round(float(np.mean(np.array(yt) == np.array(yp))), 4),
        "macro_f1": round(float(f1_score(yt, yp, labels=present, average="macro", zero_division=0)), 4),
        "quadratic_kappa": round(float(cohen_kappa_score(yt, yp, labels=list(range(8)), weights="quadratic")), 4),
        "mae_steps": round(float(np.mean(np.abs(np.array(yt) - np.array(yp)))), 4),
        "f1_per_class": {GRADES[c]: round(float(v), 3) for c, v in zip(
            present, f1_score(yt, yp, labels=present, average=None, zero_division=0))},
    }


def stage_evaluate(cfg: dict) -> None:
    res_dir = Path(cfg["paths"]["results"])
    res = [read_json(p) for p in sorted(res_dir.glob("*.result.json"))]
    out = {}
    for split in ("test", "train"):
        rs = [r for r in res if r["split"] == split and r["label"]]
        if not rs:
            continue
        yt = [r["label"]["grade"] for r in rs]
        m = {"clinical_tree": _metrics(yt, [r["tree_original"]["grade"] for r in rs])}
        for n in rs[0]["opinions"]:
            m[n] = _metrics(yt, [r["opinions"][n] for r in rs])
        # triage
        auto = [r for r in rs if r["decision"]["status"] == "auto"]
        tree_err = [r for r in rs if r["tree_original"]["grade"] != r["label"]["grade"]]
        caught = [r for r in tree_err if r["decision"]["status"] != "auto"]
        m["triage"] = {
            "auto_coverage": round(len(auto) / len(rs), 4),
            "auto_accuracy": round(float(np.mean([r["tree"]["grade"] == r["label"]["grade"] for r in auto])), 4)
            if auto else None,
            "tree_errors": len(tree_err),
            "tree_errors_sent_to_review": len(caught),
            "error_catch_rate": round(len(caught) / len(tree_err), 4) if tree_err else None,
        }
        cs = [r for r in rs if r["conformal_set"]]
        if cs:
            m["conformal"] = {
                "coverage": round(float(np.mean([r["label"]["grade"] in r["conformal_set"] for r in cs])), 4),
                "avg_set_size": round(float(np.mean([len(r["conformal_set"]) for r in cs])), 3),
                "target_coverage": 1 - cfg["conformal"]["alpha"],
            }
        cf = [r for r in rs if r.get("confidence")]
        if cf:
            pc = np.array([r["confidence"]["p_correct"] for r in cf])
            ok = np.array([r["tree"]["grade"] == r["label"]["grade"] for r in cf], float)
            m["confidence"] = {"mean_predicted": round(float(pc.mean()), 4),       # slibovaná přesnost
                               "actual_accuracy": round(float(ok.mean()), 4),     # skutečná přesnost
                               "brier": round(float(((pc - ok) ** 2).mean()), 4)}
        cm = Counter((r["label"]["grade"], r["tree_original"]["grade"]) for r in rs)
        present = [g for g in GRADES if any(g in k for k in cm)]
        m["confusion_clinical_tree"] = {"labels": present,
                                        "matrix": [[cm[(t, p)] for p in present] for t in present]}
        out[split] = m
    write_json(res_dir / "metrics.json", out)

    lines = ["# Výsledky", ""]
    for split, m in out.items():
        note = " (out-of-fold / leave-one-out – modely tyto případy při predikci neviděly)" if split == "train" else ""
        lines += [f"## {split.upper()}{note}", "",
                  "| metoda | n | accuracy | macro-F1 | kappa (quadr.) | MAE (stupně) |", "|---|---|---|---|---|---|"]
        for n, v in m.items():
            if "accuracy" in v:
                lines.append(f"| {n} | {v['n']} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} | "
                             f"{v['quadratic_kappa']:.3f} | {v['mae_steps']:.3f} |")
        t = m["triage"]
        lines += ["", f"**Triage:** automaticky {t['auto_coverage']:.0%} případů, přesnost v nich "
                      f"{t['auto_accuracy'] if t['auto_accuracy'] is not None else '—'}; "
                      f"chyby stromu poslané lékaři: {t['tree_errors_sent_to_review']}/{t['tree_errors']}.", ""]
        if "conformal" in m:
            c = m["conformal"]
            lines += [f"**Conformal:** pokrytí {c['coverage']:.0%} (cíl {c['target_coverage']:.0%}), "
                      f"průměrná velikost množiny {c['avg_set_size']}.", ""]
        if "confidence" in m:
            c = m["confidence"]
            lines += [f"**Jistota:** průměrný odhad správnosti {c['mean_predicted']:.0%}, skutečná přesnost "
                      f"{c['actual_accuracy']:.0%}, Brier {c['brier']} (čím blíž 0, tím lépe kalibrováno).", ""]
        cmx = m["confusion_clinical_tree"]
        lines += ["Confusion matrix klinického stromu (řádky = pravda, sloupce = predikce):", "",
                  "| | " + " | ".join(cmx["labels"]) + " |", "|---" * (len(cmx["labels"]) + 1) + "|"]
        for lab, row in zip(cmx["labels"], cmx["matrix"]):
            lines.append(f"| **{lab}** | " + " | ".join(str(v) for v in row) + " |")
        lines.append("")
    (res_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


STAGES = {"prepare": stage_prepare, "split": stage_split, "train": stage_train,
          "predict": stage_predict, "evaluate": stage_evaluate}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--stage", default="all", choices=["all", *STAGES])
    a = ap.parse_args()
    cfg = load_config(a.config)
    todo = list(STAGES) if a.stage == "all" else [a.stage]
    for s in todo:
        print(f"\n=== {s} ===")
        STAGES[s](cfg)


if __name__ == "__main__":
    main()
