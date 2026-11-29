# Přístup 2 – Clavi: slovník + české embeddingy + lokální LLM

Clavi čte dokumentaci hospitalizace, najde léčbu, která definuje pooperační komplikaci, a určí stupeň
na škále Clavien–Dindo. Každé rozhodnutí je fakt s doslovnou citací ze záznamu. Lékař opravuje fakta,
ne konečný stupeň, a stupeň se přepočítá automaticky. Vše běží lokálně: bez cloudu, bez GPU.

## Spuštění

S lokálním serverem (doporučeno – nahrávání XML, učení od lékařů, sdílený registr s přístupem 1):

```
py serve.py --train ..\cdc\data\raw --sem intfloat/multilingual-e5-large --sem-threshold 0.4 --llm qwen2.5:7b --approach1 ..\cdc
```

pak otevřete http://localhost:8765 (nebo společnou aplikaci, viz hlavní README). Vše najednou: `spustit.bat`.

Bez serveru: otevřete `app/index.html` v prohlížeči (Chrome nebo Edge); případy načte z přiloženého `app/data.js`
(znovu ho vytvoří `export.py`, viz níže).

## Nová data a modely

```
pip install pandas scikit-learn joblib
python evaluate.py     <xml_dir> <labels.csv>                 # pravidla vs. štítky registru
python train_full.py   <xml_dir> <labels.csv> treatment_model.joblib
python calibrate.py    <xml_dir> <labels.csv> --train <xml_dir> # parametry pravděpodobností -> calib.json
python export.py       <xml_dir> <labels.csv> app/data.js     # jádro + model -> data aplikace
python stress_test.py                                         # věty v přepsaném stylu
python train_models.py <xml_dir> <labels.csv>                 # vyhodnocení naučených modelů (asi 3 min)
```

Štítky jsou v `..\cdc\data\labels.csv`, XML v `..\cdc\data\raw`, přepsané případy v `data\restyled`.

## Soubory

| Soubor | Účel |
| --- | --- |
| `cdc_engine.py` | načte XML, najde doklady s ověřenými citacemi, sestaví fakta Clavien–Dindo a stupeň |
| `hybrid.py` | spojí tři vrstvy hledání dokladů (pravidla, význam, LLM) |
| `semantic_layer.py` | vrstva 2: věty podle významu (multilingual-e5, Seznam modely) |
| `llm_layer.py` | vrstva 3: lokální LLM přes Ollama, jen pro věty, které pravidla nevysvětlila |
| `probability.py`, `calibrate.py`, `calib.json` | pravděpodobnost stupňů přes strom a její naučené parametry |
| `knowledge.py`, `knowledge.json` | co se systém naučil od lékařů (verdikty k větám) |
| `treatment_model.py`, `treatment_model.joblib` | naučený model jazyka léčby (co lékař v každé větě udělal), druhý názor |
| `train_models.py` | poctivé vyhodnocení: stratifikovaná CV a vynechání typu komplikace |
| `export.py` | spustí vše a zapíše `app/data.js` včetně podobných dřívějších případů |
| `serve.py` | lokální server: aplikace, nahrávání, učení od lékařů, sdílený registr |
| `bridge.py` | most k přístupu 1 (`cdc/`): jeden registr pacientů pro obě aplikace |
| `restyle_benchmark.py` | vytvoří data v „neviděném stylu“ psaní |
| `app/index.html` | aplikace lékaře (fronta, časová osa s přehráváním, schody Clavien–Dindo, čtečka dokumentů, přehled oddělení, export CSV) |
| `spustit.bat` | spustí server Clavi i společnou aplikaci jedním dvojklikem |

## Výsledky na 500 syntetických případech

| Přístup | Viděné typy komplikací (acc / macro-F1) | Neviděné typy komplikací (acc / macro-F1) |
| --- | --- | --- |
| Naučený model, celý text → stupeň | 0,976 / 0,964 | 0,640 / 0,242 |
| Naučený model léčby + strom Clavien–Dindo | – | 0,876 / 0,448 |
| Pravidla + strom Clavien–Dindo | 1,000 / 1,000 | 1,000 / 1,000 |

Pravidla vznikla na stejných syntetických případech, takže jejich skóre je zde optimistické. Na nových datech a jiném
stylu dokumentace bude shoda nižší – proto každý případ potvrzuje lékař.

## Synonyma a čeština: tři vrstvy hledání dokladů

Všechny tři vrstvy vytvářejí jen doklady (jaká léčba, jaká citace). Stupeň počítá strom Clavien–Dindo, takže rozhodnutí
zůstává transparentní a jazykový model si nikdy nemůže stupeň vymyslet.

1. **Pravidla + slovník synonym lékařů** (`cdc_engine.py`): přesné, okamžité.
2. **České porovnání podle významu** (`semantic_layer.py`): větné embeddingy porovnají každou nevysvětlenou větu
   s větami označenými pravidly a s definicemi od lékařů. Jen CPU. Výchozí model `intfloat/multilingual-e5-small`
   (při kalibraci `intfloat/multilingual-e5-large`); čistě české alternativy `Seznam/retromae-small-cs` (CC-BY-4.0)
   a `Seznam/simcse-small-e-czech`.
3. **Lokální LLM přes Ollama** (`llm_layer.py`): jen pro nevysvětlené věty, které zmiňují něco klinického.
   Vrátí kategorii léčby a přesnou citaci, která se ověří ve větě. Model vybírejte podle českého žebříčku BenCzechMark.

### Test na neviděném stylu psaní

`restyle_benchmark.py` přepíše každou větu o léčbě parafrází bez klíčových slov pravidel (pevná banka, která se nikdy
nepřidává do slovníku). Štítky zůstávají stejné. Simuluje to styl psaní jiné nemocnice.

```
pip install torch transformers            # jednou, stačí verze pro CPU
python restyle_benchmark.py data/synthetic data/restyled
python evaluate.py data/restyled labels.csv                                                       # jen pravidla
python hybrid.py eval data/restyled labels.csv --train data/synthetic --sem intfloat/multilingual-e5-small
ollama pull gemma3:12b
python hybrid.py eval data/restyled labels.csv --train data/synthetic --sem intfloat/multilingual-e5-small --llm gemma3:12b --limit 100
```

Dosavadní výsledky na přepsaných datech: samotná pravidla 0,576 accuracy / 0,091 macro-F1; pravidla + náhrada
významové vrstvy znakovými n-gramy 0,710 / 0,423. Výsledky se skutečnými embeddingy a LLM se měří na notebooku.
