# Data

Data nejsou součástí repozitáře (syntetická data z Hack jak Brno 2026, FN Brno).

Vložte sem:
- `raw/` – XML soubory hospitalizací (`SYN-xxxx_documents_content.xml`)
- `labels.csv` – expertní stupně Clavien–Dindo (oddělovač `;`, sloupce `pseudonym;grade;dindo_clavien_raw`)

Poté: `python src/run_all.py` (Model A) a případně `python clavi/train_full.py data/raw data/labels.csv clavi/treatment_model.joblib` (Model B).
