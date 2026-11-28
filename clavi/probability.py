"""Pravděpodobnosti jednotlivých stupňů Clavien–Dindo, počítané PŘES transparentní rozhodovací strom.

Každý nalezený fakt dostane pravděpodobnost, že platí:
  - pravidlo ze slovníku pracoviště        -> p_rule
  - shoda podle významu (e5)                -> sigmoid(a + b*(podobnost-0.9)*10 + c*(podíl hlasů-0.5)*4)
  - lokální LLM                             -> p_llm
  - potvrzeno lékařem                       -> 1
Více RŮZNÝCH vět, které říkají totéž, se kombinuje pomocí noisy-OR
(stejná věta zkopírovaná do více denních záznamů se počítá jednou).
Strom pak převede pravděpodobnosti faktů na pravděpodobnosti stupňů. Když anestezie není zdokumentována,
výkon se rozdělí mezi IIIa a IIIb podle naučeného prioru. Malý „únik“ přesune pravděpodobnost ze
stupně 0 na stupně komplikací pro komplikace, které v textu nezanechaly rozpoznatelnou stopu.
Stejné vzorce jsou v app/index.html (gradeProbs), s parametry z calib.json.
"""
import math, re, collections

GRADES = ["0", "I", "II", "IIIa", "IIIb", "IVa", "IVb", "V"]
DEFAULT = {"rule": 0.97, "sem_a": 1.0, "sem_b": 1.0, "sem_c": 1.0, "llm": 0.8, "leak": 0.05, "ga_prior": 0.5,
           "prior": {"I": .3, "II": .25, "IIIa": .15, "IIIb": .12, "IVa": .08, "IVb": .07, "V": .03}}

sig = lambda z: 1 / (1 + math.exp(-max(-30, min(30, z))))
norm = lambda t: re.sub(r"\s+", " ", re.sub(r"\d+([,.]\d+)?", "#", str(t or "").lower())).strip()


def ev_prob(e, P):
    if e.get("confirmed"): return 1.0
    src = e.get("source") or "pravidla"
    if src == "význam":
        return sig(P["sem_a"] + P["sem_b"] * (e.get("score", 0.9) - 0.9) * 10 + P["sem_c"] * (e.get("vote", 0.5) - 0.5) * 4)
    if src == "LLM": return P["llm"]
    return P["rule"]


def step_probs(evidence, P):
    by = collections.defaultdict(dict)
    for e in evidence:
        if e.get("kind") != "treatment": continue
        k = norm(e.get("quote"))
        by[e["step"]][k] = max(by[e["step"]].get(k, 0.0), ev_prob(e, P))
    return {st: 1 - math.prod(1 - p for p in d.values()) for st, d in by.items()}


def fact_probs(evidence, P):
    q = step_probs(evidence, P); g = lambda s: q.get(s, 0.0)
    organs = [p for s, p in q.items() if s.startswith("IV:") and s != "IV:MODS"]
    none_org = math.prod(1 - p for p in organs)
    one_org = sum(p * math.prod(1 - o for j, o in enumerate(organs) if j != i) for i, p in enumerate(organs))
    mods = g("IV:MODS")
    of = 1 - (1 - mods) * none_org
    multi = mods + (1 - mods) * (1 - none_org - one_org)
    ca, la, unk = g("III:CA"), g("III:LA"), g("III:?")
    proc = 1 - (1 - ca) * (1 - la) * (1 - unk)
    ga_mass = ca + (1 - ca) * (1 - la) * unk * P["ga_prior"]
    return {"death": g("V"), "organ_failure": of, "multi_organ": multi, "procedure": proc,
            "ga": ga_mass / proc if proc > 1e-9 else P["ga_prior"], "drugs": g("II"), "deviation": g("I")}


def grade_probs_from_facts(f, P, leak=True):
    out, rest = {}, 1.0
    out["V"] = f["death"]; rest *= 1 - f["death"]
    multi = min(f["multi_organ"], f["organ_failure"])
    out["IVb"] = rest * multi; out["IVa"] = rest * (f["organ_failure"] - multi); rest *= 1 - f["organ_failure"]
    out["IIIb"] = rest * f["procedure"] * f["ga"]; out["IIIa"] = rest * f["procedure"] * (1 - f["ga"]); rest *= 1 - f["procedure"]
    out["II"] = rest * f["drugs"]; rest *= 1 - f["drugs"]
    out["I"] = rest * f["deviation"]; out["0"] = rest * (1 - f["deviation"])
    if leak:
        m = out["0"] * P["leak"]; out["0"] -= m
        for gr, w in P["prior"].items(): out[gr] += m * w
    return {gr: out[gr] for gr in GRADES}


def grade_probs(evidence, P=DEFAULT):
    return grade_probs_from_facts(fact_probs(evidence, P), P)


# ---------------------------------------------------------------- učení parametrů
KEYS = ["rule", "sem_a", "sem_b", "sem_c", "llm", "leak", "ga_prior"]
PROB_KEYS = {"rule", "llm", "leak", "ga_prior"}

def _unpack(x, base):
    P = dict(base)
    for k, v in zip(KEYS, x): P[k] = sig(v) if k in PROB_KEYS else v
    return P

def _pack(P):
    lg = lambda p: math.log(p / (1 - p))
    return [lg(min(max(P[k], 1e-4), 1 - 1e-4)) if k in PROB_KEYS else P[k] for k in KEYS]

def nll(evs, truth, P):
    return -sum(math.log(max(grade_probs(e, P)[t], 1e-6)) for e, t in zip(evs, truth)) / len(truth)

# Apriorní předpoklady (MAP odhad). Syntetická data jsou příliš čistá: čistý odhad maximální věrohodnosti
# by se naučil „každý fakt je jistě pravdivý“ a všude ukazoval 100 %. Priory vyjadřují, co jsme
# naměřili nebo víme: pravidla jsou velmi přesná, LLM přečte správně asi 4 z 5 samostatných vět,
# několik komplikací nezanechá rozpoznatelnou stopu. Pevné meze brání tomu, aby aplikace tvrdila jistotu.
PRIOR_BETA = {"rule": (60, 2), "llm": (16, 4), "leak": (2, 40), "ga_prior": (2, 2)}
LIMITS = {"rule": (0.5, 0.99), "llm": (0.5, 0.95), "leak": (0.01, 0.5), "ga_prior": (0.05, 0.95)}
SEM_SD = 1.0

def _clip(P):
    for k, (lo, hi) in LIMITS.items(): P[k] = min(max(P[k], lo), hi)
    return P

def neg_log_posterior(evs, truth, P, base):
    n = len(truth)
    lp = 0.0
    for k, (a, b) in PRIOR_BETA.items():
        p = min(max(P[k], 1e-6), 1 - 1e-6); lp += (a - 1) * math.log(p) + (b - 1) * math.log(1 - p)
    for k in ("sem_a", "sem_b", "sem_c"): lp -= (P[k] - DEFAULT[k]) ** 2 / (2 * SEM_SD ** 2)
    return nll(evs, truth, P) - lp / n

def fit(evs, truth, base=DEFAULT):
    """odhad maximální aposteriorní pravděpodobnosti (MAP) 7 interpretovatelných parametrů na vývojových případech"""
    from scipy.optimize import minimize
    base = dict(base)
    comp = [t for t in truth if t != "0"]
    base["prior"] = {g: (comp.count(g) + 1) / (len(comp) + 7) for g in GRADES[1:]}
    base["ga_prior"] = (truth.count("IIIb") + 1) / (truth.count("IIIa") + truth.count("IIIb") + 2)   # start: podíl IIIb mezi III
    r = minimize(lambda x: neg_log_posterior(evs, truth, _unpack(x, base), base), _pack(base), method="Nelder-Mead",
                 options={"maxiter": 4000, "xatol": 1e-3, "fatol": 1e-6})
    return _clip(_unpack(r.x, base))

def report(evs, truth, P, name="test"):
    probs = [grade_probs(e, P) for e in evs]
    top = [max(p, key=p.get) for p in probs]
    conf = [p[t] for p, t in zip(probs, top)]
    acc = sum(a == b for a, b in zip(top, truth)) / len(truth)
    brier = sum(sum((p[g] - (g == t)) ** 2 for g in GRADES) for p, t in zip(probs, truth)) / len(truth)
    bins = collections.defaultdict(list)
    for c, a, b in zip(conf, top, truth): bins[min(int(c * 5), 4)].append((c, a == b))
    ece = sum(len(v) / len(truth) * abs(sum(c for c, _ in v) / len(v) - sum(o for _, o in v) / len(v)) for v in bins.values())
    print(f"{name}: {len(truth)} případů  top-1 acc {acc:.3f}  log-loss {nll(evs, truth, P):.3f}  Brier {brier:.3f}  ECE {ece:.3f}")
    print("   spolehlivost: když systém řekne ... má pravdu ...")
    for b in sorted(bins):
        v = bins[b]
        print(f"     {b*20:3d}-{b*20+20:3d} %: {len(v):4d} případů, průměrná jistota {100*sum(c for c,_ in v)/len(v):5.1f} %, správně {100*sum(o for _,o in v)/len(v):5.1f} %")
    return probs
