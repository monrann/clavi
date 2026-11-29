# Data přístupu 1

Syntetická data z Hack jak Brno 2026 (FN Brno):
- `raw/` – 500 XML souborů hospitalizací (`SYN-xxxx_documents_content.xml`)
- `labels.csv` – expertní stupně (oddělovač `;`, sloupce `pseudonym;operation;dindo_clavien;grade;dindo_clavien_raw;_sex;_age_at_op`)

Ostatní složky vytvoří aplikace sama:
- `work/`, `results/` – mezivýsledky a výsledky `src/run_all.py`
- `registry/` – registr zpracovaných pacientů (sdílený s přístupem 2)
- `corrections.jsonl` – audit log rozhodnutí lékařů
