# Clavi: transparent Clavien–Dindo grading for surgeons

Hack jak Brno 2026, challenge 4 "Komplikace mezi řádky" (FN Brno).

Clavi reads the documentation of a hospitalisation, finds the treatments that define a postoperative complication, and grades it on the Clavien–Dindo scale. Every decision is a fact with a verbatim quote from the record. The physician corrects facts, not the final grade, and the grade follows automatically. Everything runs locally: no cloud, no GPU.

## Run the doctor app

Open `app/index.html` in a browser (Chrome or Edge). No server is needed; the cases are in `app/data.js`.

## Rebuild the data and models

```
pip install pandas scikit-learn joblib
python evaluate.py     <xml_dir> <labels.csv>                 # rules vs registry labels
python train_full.py   <xml_dir> <labels.csv> treatment_model.joblib
python export.py       <xml_dir> <labels.csv> app/data.js     # engine + model -> app data
python stress_test.py                                         # rewritten-style sentences
python train_models.py <xml_dir> <labels.csv>                 # learned-model evaluation (about 3 min)
```

## Files

| File | Purpose |
| --- | --- |
| `cdc_engine.py` | Parses the XML, extracts evidence with verified quotes, builds the Clavien–Dindo facts and the grade |
| `treatment_model.py` | Learned model of treatment language (what the doctor did in each sentence), used as a second opinion |
| `train_models.py` | Honest evaluation: stratified CV and leave-complication-type-out |
| `export.py` | Runs everything and writes `app/data.js`, including similar past cases |
| `app/index.html` | The doctor application (queue, timeline with replay, Clavien–Dindo staircase, document reader, department overview, CSV export) |

## Results on the 500 synthetic cases

| Approach | Seen complication types (acc / macro-F1) | Unseen complication types (acc / macro-F1) |
| --- | --- | --- |
| Learned model, whole text to grade | 0.976 / 0.964 | 0.640 / 0.242 |
| Learned treatment model + Clavien–Dindo tree | – | 0.876 / 0.448 |
| Rules + Clavien–Dindo tree | 1.000 / 1.000 | 1.000 / 1.000 |

The rules were written on these same synthetic cases, so their score here is optimistic. On new data and other documentation styles agreement will be lower, which is why the physician confirms every case.

## Synonyms and Czech: three extraction layers

All three layers only produce evidence (which treatment, which quote). The Clavien–Dindo tree computes the grade, so the decision stays transparent and the LLM can never invent a grade.

1. **Rules + doctors' synonym lexicon** (`cdc_engine.py`): precise, instant.
2. **Czech semantic matching** (`semantic_layer.py`): sentence embeddings compare each unexplained sentence with rule-labelled examples and doctors' definitions. CPU only. Default model `intfloat/multilingual-e5-small`; Czech-only alternatives `Seznam/retromae-small-cs` (CC-BY-4.0) and `Seznam/simcse-small-e-czech`.
3. **Local LLM through Ollama** (`llm_layer.py`): only for unexplained sentences that mention something clinical. It returns a treatment category plus an exact quote, checked against the sentence. Choose the model with the Czech benchmark BenCzechMark.

### Unseen-style benchmark

`restyle_benchmark.py` rewrites every treatment sentence with paraphrases that avoid the rule keywords (a frozen bank that is never added to the lexicon). Labels stay the same. This simulates another hospital's writing style.

```
pip install torch transformers            # once, CPU build is enough
python restyle_benchmark.py data/synthetic data/restyled
python evaluate.py data/restyled labels.csv                                                       # rules only
python hybrid.py eval data/restyled labels.csv --train data/synthetic --sem intfloat/multilingual-e5-small
ollama pull gemma3:12b
python hybrid.py eval data/restyled labels.csv --train data/synthetic --sem intfloat/multilingual-e5-small --llm gemma3:12b --limit 100
```

Results so far on the restyled set: rules alone 0.576 accuracy / 0.091 macro-F1; rules + a character n-gram stand-in for the semantic layer 0.710 / 0.423. Real embedding and LLM results are measured on the laptop.
