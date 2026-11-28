# Data přístupu 1

Data pacientů nejsou součástí repozitáře (syntetická data z Hack jak Brno 2026, FN Brno).

Vložte sem:
- `raw/` – XML soubory hospitalizací (`SYN-xxxx_documents_content.xml`)
- `labels.csv` – expertní stupně Clavien–Dindo (oddělovač `;`, sloupce `pseudonym;grade;dindo_clavien_raw`)

Ostatní složky vytvoří aplikace sama:
- `work/`, `results/` – mezivýsledky a výsledky `src/run_all.py`
- `registry/` – registr zpracovaných pacientů (sdílený s přístupem 2)
- `corrections.jsonl` – audit log rozhodnutí lékařů
