# Clavi – dva různé modely pro pooperační komplikace

Hack jak Brno 2026, výzva č. 4 „Komplikace mezi řádky“ (Fakultní nemocnice Brno, pankreatická chirurgie).

Clavi obsahuje **dva nezávislé modely s úplně odlišným přístupem**, které čtou stejnou dokumentaci hospitalizace
(XML export z nemocničního informačního systému) a navrhují stupeň komplikace (0, I, II, IIIa, IIIb, IVa, IVb, V).
Lékař vidí výsledky obou modelů vedle sebe a rozhoduje.
Každé rozhodnutí je podložené **doslovnou citací** z dokumentace. Lékař opravuje **fakta**, ne konečný stupeň –
stupeň se přepočítá sám a vše se zapíše do audit logu (princip *human in the loop*).
Vše běží **lokálně** v nemocnici: bez cloudu, bez GPU, s lokálním jazykovým modelem.

## Dva modely, jedna aplikace

Nahoře v aplikaci se přepíná mezi dvěma modely. Každý pracuje jinak – jinými metodami hledá v textu léčbu
i jinak počítá jistotu –, takže se navzájem kontrolují. Oba čtou stejné XML a sdílejí **jeden registr pacientů**,
takže každý pacient má jedno rozhodnutí lékaře a obě aplikace ukazují názor té druhé.

| | **1 · Pravidla + strom Clavien–Dindo + ML modely** (`cdc/`) | **2 · Slovník + české embeddingy + lokální LLM** (`clavi/`) |
|---|---|---|
| Hledání faktů | regulární výrazy s negacemi a vyloučenými zmínkami | slovník pravidel + synonyma lékařů + znalosti z oprav lékařů |
| Porozumění textu | klasifikátor vět (slabé štítky z pravidel) | věty podle významu (multilingual-e5) + lokální LLM Qwen 2.5 7B přes Ollama |
| Stupeň | ručně zakódovaný strom Clavien–Dindo | strom Clavien–Dindo nad fakty |
| Druhý názor | 6 modelů strojového učení (pořadová regrese, Random Forest, LightGBM, rozhodovací strom, textový model, kNN) | naučený model „jazyka léčby“ |
| Jistota | vážená shoda modelů + conformal predikce | pravděpodobnost faktů → strom → pravděpodobnost stupňů (`calib.json`) |
| Učení od lékaře | audit log oprav, přetrénování | verdikt k větě platí hned pro všechny další případy (`knowledge.json`) |
| Technologie | Streamlit | lokální server v Pythonu + webová aplikace (HTML/JS) |

Podrobnosti: [`cdc/README.md`](cdc/README.md) a [`clavi/README.md`](clavi/README.md).

## Struktura repozitáře

```
cdc/                        přístup 1 + společná aplikace
  dashboard/combined.py     společná aplikace (přepínač obou přístupů) – SPOUŠTĚT TOUTO
  dashboard/app.py          přístup 1: analýza pacienta, zpracovaní pacienti
  dashboard/app_classic.py  starší přehled všech případů
  src/                      předzpracování, fakta, strom, modely, jistota, registr
  models/                   natrénované modely přístupu 1
  config.yaml               nastavení přístupu 1
clavi/                      přístup 2
  serve.py                  lokální server Clavi (port 8765)
  bridge.py                 most k přístupu 1 (sdílený registr)
  app/index.html            aplikace lékaře
  cdc_engine.py, hybrid.py, semantic_layer.py, llm_layer.py, probability.py, knowledge.py …
  spustit.bat               spuštění všeho jedním dvojklikem (Windows)
```

## Data

Repozitář obsahuje všechna data potřebná ke spuštění (syntetická data z Hack jak Brno 2026, FN Brno):

- `cdc/data/raw/` – 500 XML souborů hospitalizací (`SYN-xxxx_documents_content.xml`)
- `cdc/data/labels.csv` – expertní stupně (oddělovač `;`)
- `clavi/data/restyled/` – stejných 500 případů přepsaných jiným stylem psaní (ukázkové případy a test odolnosti)
- `clavi/app/data.js` – předpočítané případy pro aplikaci Clavi bez serveru
- `cdc/models/`, `clavi/treatment_model.joblib`, `clavi/calib.json` – natrénované modely

Po stažení stačí nainstalovat knihovny a spustit, nic dalšího se doplňovat nemusí.

## Instalace (Windows)

```powershell
pip install -r cdc/requirements.txt
pip install joblib torch transformers --extra-index-url https://download.pytorch.org/whl/cpu
```

Lokální jazykový model: nainstalujte [Ollama](https://ollama.com) a stáhněte model:

```powershell
ollama pull qwen2.5:7b
```

Bez Ollamy a bez `torch` běží přístup 2 jen s pravidly a slovníkem; přístup 1 tyto knihovny nepotřebuje.

## Spuštění

**Jedním dvojklikem:** `clavi/spustit.bat` – otevře server Clavi a společnou aplikaci a za 20 s prohlížeč
na http://localhost:8501. Obě okna příkazového řádku nechte otevřená.

**Ručně** (dva terminály):

```powershell
# 1) server Clavi
cd clavi
py serve.py --train ..\cdc\data\raw --sem intfloat/multilingual-e5-large --sem-threshold 0.4 --llm qwen2.5:7b --approach1 ..\cdc

# 2) společná aplikace
cd cdc
py -m streamlit run dashboard/combined.py
```

Jen přístup 1 bez Clavi: `py -m streamlit run dashboard/app.py` ve složce `cdc`.
Přetrénování přístupu 1: `py src/run_all.py` ve složce `cdc`.

## Nasazení on-prem ve FN Brno

- server Clavi naslouchá jen na `127.0.0.1`; nahrané soubory zůstávají jen na tomto počítači (v paměti serveru a ve složce `cdc/data/work/uploads/`), nic neodchází mimo počítač;
- jazykové modely (e5, Qwen) se stáhnou jednou a dál běží offline na CPU;
- registr pacientů a opravy lékařů jsou soubory JSON/CSV – v nemocnici je lze nahradit databází (PostgreSQL)
  a přihlašování napojit na nemocniční AD/LDAP;
- stupeň vždy určuje transparentní strom Clavien–Dindo; jazykový model stupeň nikdy neurčuje,
  jen pojmenuje léčbu s ověřenou citací.

## Upozornění

Oba modely byly vyvíjeny na syntetických datech. Na nových datech a jiném stylu zápisu může být shoda nižší,
proto o stupni vždy rozhoduje lékař.
