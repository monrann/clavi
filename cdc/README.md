# Přístup 1 – Pravidla + strom Clavien–Dindo + ML modely

Pipeline: XML z nemocničního systému → časová osa → fakta s citacemi → **klinický strom Clavien–Dindo** (rozhodnutí)
→ nezávislé modely „druhého názoru“ → odhad nejistoty → `auto` / `review` → aplikace pro lékaře.

**Hlavní princip:** stupeň vždy určuje transparentní klinický strom. Ostatní modely stupeň nemění,
jen ho kontrolují a rozhodují, zda má případ vidět lékař.

---

## 1. Instalace a spuštění

```bash
pip install -r requirements.txt

# 1) data jsou už v repozitáři: data/raw/ (500 XML), data/labels.csv

# 2) (nepovinné) znovu celou pipeline (natrénuje modely, spočítá výsledky a metriky)
python src/run_all.py

# 3) otevřít aplikaci (modely v models/ jsou už natrénované, krok 2 lze přeskočit)
python -m streamlit run dashboard/combined.py   # oba přístupy (potřebuje běžící server Clavi)
python -m streamlit run dashboard/app.py        # jen přístup 1
```

Ve Windows nastavte před spuštěním `$env:PYTHONUTF8=1`.
Jednotlivý krok: `python src/run_all.py --stage train` (předchozí kroky už musí být hotové).
Rychlá kontrola jen pravidel a stromu, bez ML: `python src/run_pipeline.py data/raw data/labels.csv data/results_rules`.

---

## 2. Posloupnost kroků (co spouští `run_all.py`)

| # | Krok | Co dělá | Moduly | Výstup |
|---|---|---|---|---|
| 1 | **prepare** | XML → časová osa → fakta (regexy, volitelně + LLM) → klinický strom | `preprocess.py`, `facts.py`, `cd_tree.py`, `llm_extract.py` | `data/work/cases/*.json` |
| 2 | **split** | stratifikované rozdělení train/test s pevným seedem | `run_all.py` | `data/work/split.csv` |
| 3 | **train** | trénování všech modelů jen na train | `sentence_clf.py`, `features.py`, `case_models.py`, `knn.py`, `conformal.py`, `confidence.py` | `models/*.pkl` |
| 4 | **predict** | všechny vrstvy pro každý případ + modul shody + opravy lékařů | `agreement.py`, `confidence.py` | `data/results/*.result.json` |
| 5 | **evaluate** | metriky na test (a out-of-fold na train) | `run_all.py` | `data/results/metrics.json`, `report.md` |

### Vrstvy systému

```
                 XML
                  │  preprocess.py
                  ▼
        časová osa (dny, fáze, řádky s ID)
                  │  facts.py (regexy)  [+ llm_extract.py, pokud llm.enabled]
                  ▼
        FAKTA s citacemi ─────────────┐
                  │                   │ features.py
                  ▼                   ▼
   ┌──── KLINICKÝ STROM CD        modely nad fakty:            ← druhý názor
   │     cd_tree.py               ordinal_logistic, random_forest, lightgbm, decision_tree
   │     = STUPEŇ + cesta         textový model (TF-IDF nad textem)
   │       + citace + příznaky    kNN podobné případy
   │                              klasifikátor vět → „přehlédnutá fakta“
   │                              conformal → množina možných stupňů
   │                                  │
   └──────────────► agreement.py + confidence.py ◄────┘
                    vše souhlasí → auto
                    neshoda / nejistota → review (systém stupeň nepřiřadí, jen navrhne)
                         │
                         ▼
                  dashboard/app.py  ← lékař opraví FAKT nebo potvrdí / změní stupeň → audit log
```

| Vrstva | Soubor | Algoritmus | Role |
|---|---|---|---|
| 1 | `facts.py` + `cd_tree.py` | pravidla + klinický strom CD | **rozhodnutí**, vysvětlitelné, s citacemi |
| 1b | `llm_extract.py` | lokální LLM (Ollama/vLLM) | druhý zdroj faktů (ve výchozím stavu vypnuto) |
| 2 | `sentence_clf.py` | TF-IDF znakové n-gramy + logistická regrese, slabé štítky z regexů | najde formulace, které ve slovníku nejsou |
| 3 | `case_models.py` | pořadová logistická regrese (Frank & Hall), **Random Forest**, LightGBM, rozhodovací strom | druhý názor nad fakty (hlasují pořadová regrese a RF; LightGBM a strom informativně) |
| 4 | `case_models.py` | TF-IDF + logistická regrese nad textem | nezávislý názor bez faktů |
| 5 | `knn.py` | kNN nad embeddingy (TF-IDF+LSA nebo bge-m3) | podobné případy + hlas |
| 6 | `conformal.py` | split/CV conformal prediction | množina stupňů s garancí pokrytí |
| 7 | `agreement.py` | pravidla shody | `auto` / `review`, důvody, priorita |
| 8 | `confidence.py` | vážená shoda všech modelů + kontrola na minulých případech | **odhad správnosti v %** |
| 9 | `early_warning.py`, `risk.py` | přehrání hospitalizace po dnech, rizika při příjmu | včasné varování, rizikový profil |

Příznaky pro modely nad fakty: každý fakt (ano/ne, počet citací, počet vyloučených zmínek, den)
+ souhrnné příznaky po úrovních CD (`features.tier_summary`). Modely nad fakty **nedostávají** stupeň ze stromu jako příznak –
jinak by jejich shoda nic neznamenala. Pro případy z train se předpovědi berou out-of-fold (model případ neviděl).

Váhy tříd (`case_models.class_weight`): `balanced_sqrt` je kompromis – `balanced` nutí model honit jednotlivé vzácné
případy, `null` vzácné třídy zapomíná. Textový model má vlastní váhy (`text_model.class_weight`).

---

## 3. Nastavení – `config.yaml`

Všechny parametry v jednom souboru: podíl testu, hloubka stromu, parametry LightGBM, práh klasifikátoru vět,
`alpha` pro conformal, které modely hlasují, jak přísně počítat shodu, zda zapnout LLM, práh odhadu správnosti
(`agreement.min_confidence`). Po změně spusťte znovu `run_all.py`.

Slovník pravidel (která slova znamenají drenáž, antibiotika atd.) je v `src/facts.py`, seznam `FACT_RULES`.

---

## 4. Aplikace pro lékaře (`dashboard/app.py`)

**Analýza pacienta**
- nahrání XML → tlačítko **Zpracovat** → výsledek pro pacienta (po zpracování „Hotovo“ a možnost nahrát další soubor);
- karta stupně, stav (automaticky / k posouzení), „Proč“ s citacemi, rizika při příjmu, CCI;
- **Jak jistý je výsledek** – odhad správnosti v %, co říká každý model, pravděpodobnost všech stupňů;
- **Rozhodnutí lékaře** – zelené tlačítko *Potvrdit stupeň* nebo změna stupně jedním klikem s důvodem;
- záložky: *Rozhodovací strom* (cesta pacienta, úprava faktů → okamžitý přepočet), *Časová osa*
  (události, ORIM, CRP a leukocyty), *Včasné varování* (přehrání po dnech), *Nalezená fakta* a vyloučené zmínky,
  *Předzpracování*, *Nezávislé modely*, *Dokumenty* se zvýrazněnými doklady, *Export*.

**Zpracovaní pacienti** – všichni zpracovaní pacienti (i z Clavi), stav, rozhodnutí lékaře, hledání a filtr,
detail po kliknutí na řádek, historie rozhodnutí.

Registr pacientů: `data/registry/<pacient>.json` (sdílený s přístupem 2), audit log: `data/corrections.jsonl`.
Opravy lékařů se promítnou i do `run_all.py --stage predict` (stav `corrected` / `confirmed`).

---

## 5. Jak číst výsledky (`data/results/report.md`)

- **accuracy, macro-F1** – přes všechny třídy; macro-F1 je citlivé na vzácné třídy;
- **kvadratická kappa, MAE (stupně)** – berou v úvahu pořadí škály: chyba IIIa↔IIIb je menší než 0↔V;
- **Triage** – jaký podíl případů je vyřešen automaticky a s jakou přesností, kolik chyb stromu šlo k lékaři;
- **Conformal** – skutečné pokrytí (má být ≈ 1 − alpha) a průměrná velikost množiny;
- **Jistota** – průměrný odhad správnosti vs. skutečná přesnost a Brier skóre.

Nastavení je lepší porovnávat podle bloku **TRAIN (out-of-fold)** – je větší a stabilnější. Na malých datech jsou modely
slabé a téměř vše jde do `review`; to je správné chování – systém poctivě říká, že si není jistý.

---

## 6. Struktura

```
config.yaml            všechny parametry
requirements.txt
src/
  preprocess.py        XML -> časová osa
  facts.py             fakta (regexy) + citace; FACT_RULES = slovník
  cd_tree.py           klinický strom CD, příznaky, CCI, opravy faktů
  llm_extract.py       extrakce faktů lokálním LLM (Ollama/vLLM)
  features.py          fakta -> příznaky
  sentence_clf.py      klasifikátor vět (slabé štítky)
  case_models.py       rozhodovací strom, pořadová regrese, RF, LightGBM, textový model
  knn.py               podobné případy
  conformal.py         conformal prediction
  agreement.py         shoda / triage
  confidence.py        odhad správnosti z porovnání modelů
  early_warning.py     včasné varování (přehrání po dnech)
  risk.py              rizika při příjmu
  registry.py          registr zpracovaných pacientů
  analyze.py           analýza jednoho nahraného souboru (pro aplikaci)
  run_all.py           celá pipeline (5 kroků)
  run_pipeline.py      jen pravidla + strom (rychlá kontrola)
dashboard/
  combined.py          společná aplikace obou přístupů
  app.py               aplikace přístupu 1
  app_classic.py       starší přehled všech případů
models/                natrénované modely
data/                  raw/ (500 XML), labels.csv; ostatní složky vytvoří aplikace
```
