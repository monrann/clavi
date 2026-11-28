# Clavi — классификация послеоперационных осложнений по Clavien–Dindo (две модели в одном приложении)

Hack jak Brno 2026, задание «Komplikace mezi řádky» (FN Brno).

Веб-приложение для врача (`dashboard/app.py`). Наверху страницы переключатель моделей — у обоих одинаковый дизайн,
но результаты считаются разным кодом, поэтому их можно сравнить на одном и том же пациенте:

| | **Model A — Rozhodovací strom + strojové učení** | **Model B — Clavi: pravděpodobnostní strom** |
|---|---|---|
| Код | `src/` | `clavi/` (+ адаптер `src/clavi_adapter.py`) |
| Факты | regex с отрицаниями и исключёнными упоминаниями (`facts.py`) | словарь правил + синонимы врачей + знания из исправлений врачей (`cdc_engine.py`, `knowledge.json`) |
| Степень | клиническое дерево CD (`cd_tree.py`) | дерево CD над фактами Clavi (`grade_from_facts`) |
| Второе мнение | 6 ML-моделей (ordinal LR, RF, LightGBM, дерево, текстовая модель, kNN) | модель «языка лечения» (`treatment_model.joblib`) |
| Уверенность | взвешенное согласие моделей + проверка на прошлых случаях (`confidence.py`) | вероятность фактов → дерево → вероятность степеней (`probability.py`, `calib.json`) |
| Расширения | LLM-экстрактор (`llm_extract.py`) | семантический слой (e5) и локальный LLM через Ollama (`config.yaml → clavi`) |
| Регистр / журнал | `data/registry/`, `data/corrections.jsonl` | `data/registry_clavi/`, `data/corrections_clavi.jsonl` |

**Страница результата Model B выглядит как исходное приложение Clavi** (`clavi/app/index.html`), но в дизайне
этого сайта (`dashboard/clavi_view.py`, логика перенесена в `src/clavi_logic.py`):
шапка случая (пациент, операция, «Systém by na komplikaci upozornil D+X»), вердикт с «Potvrdit stupeň» /
«Uložit opravu» и причиной, **Pravděpodobnost stupňů** (полоса + % + где главная неуверенность),
**Průběh hospitalizace** (отделение ORIM/JIP, CRP, температура, «co se stalo», лечение; ползунок и «Přehrát»),
**Proč tento stupeň** (ступени Clavien–Dindo с Ano/Ne/Nevím, «rozhoduje / podpůrný», jistota, доказательства
с источником и кнопками Správně / Není komplikace / Špatně přečteno, «Proč?», вычеркнутые данные),
**Dokumentace** (документ с подсветкой, добавление пропущенного лечения), **Podobné případy z registru**,
**Druhý názor modelu**. На странице «Zpracovaní pacienti» у Model B — **Fronta případů** (фильтры Ke kontrole /
Systém si není jistý / Hotovo / Vše, экспорт CSV в регистр) и **Přehled** (показатели, co se systém naučil,
historie, věty k ověření, rozložení stupňů, co lékaři opravují, shoda s registrem, návrhy na úpravu slovníku).

Для Model A общее: загрузка XML → «Zpracovat» → карточка степени, «Jak jistý je výsledek», зелёная кнопка
«Potvrdit», исправление степени одним кликом, вкладки (дерево с правкой фактов, временная ось, раннее
предупреждение, факты, предобработка, модели, документы, экспорт), страница «Zpracovaní pacienti».

## Запуск (Windows, PowerShell)

```powershell
cd "...\clavi_final\cdc"
pip install -r requirements.txt
$env:PYTHONUTF8=1
python -m streamlit run dashboard\app.py --server.headless true
```
Откройте http://localhost:8501. Модели Model A уже обучены (папка `models/`); Model B использует
`clavi/treatment_model.joblib` и `clavi/calib.json`.

Переобучение:
```powershell
python src\run_all.py                                                      # Model A (все этапы)
python clavi\train_full.py data\raw data\labels.csv clavi\treatment_model.joblib   # Model B, модель языка лечения
python clavi\calibrate.py data\raw data\labels.csv --train data\raw              # Model B, параметры вероятности
```
Если `treatment_model.joblib` не загрузится (другая версия scikit-learn), запустите вторую команду —
до этого Model B работает без второго мнения.

### Полный алгоритм Clavi (Model B) — все три слоя + LLM

Model B использует весь алгоритм Clavi (`clavi/hybrid.py`), слои включены в `config.yaml → clavi:`:

| Слой | Что делает | Что нужно установить |
|---|---|---|
| 1. правила + словарь синонимов + знания врачей | находит лечение по словарю, учитывает прошлые решения врачей (`clavi/knowledge.json`) | ничего |
| модель языка лечения | второе мнение по каждой фразе (`treatment_model.joblib`) | ничего (`joblib` есть в requirements) |
| 2. семантический слой | находит перефразированные фразы по смыслу (e5 embeddings) | `pip install torch --index-url https://download.pytorch.org/whl/cpu` и `pip install transformers` |
| 3. локальный LLM | читает фразы, которые правила не объяснили, и называет лечение с точной цитатой | программа **Ollama** (ollama.com) и `ollama pull qwen2.5:7b` |

На сайте у Model B есть строка состояния слоёв (✓ работает / ✗ выключен + почему) и кнопка «Znovu načíst».
Если чего-то не хватает, работает остальное. В «Upravit fakta» видно, какой слой нашёл факт,
в цитатах — пометка «lokální LLM» / «významová vrstva».

**Обучение от врачей (как в Clavi):** «Potvrdit» сохраняет фразы, найденные LLM или семантическим слоем, как
«ověřeno lékařem» (в следующий раз вероятность 100 % и пример для похожих фраз); снятый факт + «Uložit»
сохраняет фразу как «misread». Всё в `clavi/knowledge.json`, действует для всех следующих пациентов.

Подготовка заранее (скачать модель e5 и посчитать векторы, проверить Ollama):
```powershell
python src\clavi_adapter.py
```
Первый раз e5-large (~2 ГБ) скачивается и считает векторы несколько минут; потом всё берётся из
`clavi/sem_cache_*.npz`. Быстрее: `semantic_model: intfloat/multilingual-e5-small`. LLM на CPU — около
10–20 с на фразу (на пациента до нескольких минут), ответы кешируются в `clavi/llm_cache_<model>.json`.

Полное описание Clavi и его бенчмарков — `clavi/README.md` (папка `clavi/restyled_benchmark` — тексты,
переписанные другим стилем, для проверки устойчивости).

---

# Model A — подробности


Pipeline: XML из больничной системы → хронология → факты с цитатами → **клиническое дерево CD** (решение)
→ независимые модели «второго мнения» → оценка неуверенности → `auto` / `review` → дашборд для врача.

**Главный принцип:** степень всегда ставит прозрачное клиническое дерево. Остальные модели степень не меняют,
они только проверяют её и решают, нужно ли показать случай врачу.

---

## 1. Установка и запуск

```bash
pip install -r requirements.txt

# 1) положить данные
#    data/raw/        все XML-файлы пациентов (в архиве для примера 10 штук — замените на все 500)
#    data/labels.csv  метки (разделитель ;)

# 2) запустить всю цепочку
python3 src/run_all.py

# 3) открыть дашборд
streamlit run dashboard/app.py
```

Отдельный этап: `python3 src/run_all.py --stage train` (предыдущие этапы должны быть уже выполнены).
Быстрая проверка только правил и дерева, без ML: `python3 src/run_pipeline.py data/raw data/labels.csv data/results_rules`.

---

## 2. Последовательность (что запускает `run_all.py`)

| # | Этап | Что делает | Модули | Результат |
|---|---|---|---|---|
| 1 | **prepare** | XML → хронология → факты (regex, по желанию + LLM) → клиническое дерево | `preprocess.py`, `facts.py`, `cd_tree.py`, `llm_extract.py` | `data/work/cases/*.json` |
| 2 | **split** | стратифицированное деление train/test, фиксированный seed | `run_all.py` | `data/work/split.csv` |
| 3 | **train** | обучение всех моделей только на train | `sentence_clf.py`, `features.py`, `case_models.py`, `knn.py`, `conformal.py` | `models/*.pkl` |
| 4 | **predict** | все слои для каждого случая + модуль согласия + правки врачей | `agreement.py` | `data/results/*.result.json` |
| 5 | **evaluate** | метрики на test (и out-of-fold на train) | `run_all.py` | `data/results/metrics.json`, `report.md` |

### Слои системы

```
                 XML
                  │  preprocess.py
                  ▼
        хронология (дни, фазы, строки с ID)
                  │  facts.py (regex)  [+ llm_extract.py, если llm.enabled]
                  ▼
        ФАКТЫ с цитатами ─────────────┐
                  │                   │ features.py
                  ▼                   ▼
   ┌──── КЛИНИЧЕСКОЕ ДЕРЕВО CD    модели на фактах:            ← второе мнение
   │     cd_tree.py               ordinal_logistic, random_forest, lightgbm, decision_tree
   │     = СТЕПЕНЬ + путь         текстовая модель (TF-IDF на тексте)
   │       + цитаты + флаги       kNN похожие случаи
   │                              classifier предложений → «пропущенные факты»
   │                              conformal → множество возможных степеней
   │                                  │
   └──────────────► agreement.py ◄────┘
                    всё согласовано → auto
                    расхождения/неуверенность → review (система не ставит степень, только предлагает)
                         │
                         ▼
                  dashboard/app.py  ← врач исправляет ФАКТЫ → дерево пересчитывает → audit log
```

| Слой | Файл | Алгоритм | Роль |
|---|---|---|---|
| 1 | `facts.py` + `cd_tree.py` | правила + клиническое дерево CD | **решение**, объяснимое, с цитатами |
| 1b | `llm_extract.py` | локальная LLM (Ollama/vLLM) | второй источник фактов (выкл. по умолчанию) |
| 2 | `sentence_clf.py` | TF-IDF символьные n-граммы + логистическая регрессия, weak supervision от regex | находит формулировки, которых нет в словаре |
| 3 | `case_models.py` | порядковая логистическая регрессия (Frank & Hall), **Random Forest**, LightGBM, Decision Tree | второе мнение на фактах (голосуют ordinal + RF; LightGBM и DT — информативно) |
| 4 | `case_models.py` | TF-IDF + логистическая регрессия на тексте | независимое мнение, без фактов |
| 5 | `knn.py` | kNN на эмбеддингах (TF-IDF+LSA или bge-m3) | похожие случаи + голос |
| 6 | `conformal.py` | split/CV conformal prediction | множество степеней с гарантией покрытия |
| 7 | `agreement.py` | правила согласия | `auto` / `review`, причины, приоритет |

Признаки для моделей на фактах: каждый факт (есть/нет, число цитат, число отброшенных упоминаний, день)
+ сводные признаки по уровням CD (`features.tier_summary`): сколько фактов уровня I, II, было ли вмешательство,
общая анестезия, JIP, смерть. Это знание предметной области, но не решение дерева — степень модель выводит сама.

Веса классов (`case_models.class_weight`): `balanced_sqrt` — компромисс. `balanced` заставляет модель
гоняться за единичными редкими случаями, `null` — забывать редкие классы. У текстовой модели свои веса (`text_model.class_weight`).

Важно: модели на фактах **не получают** степень от дерева как признак — иначе их согласие ничего бы не значило.
Для случаев из train предсказания моделей берутся out-of-fold (модель этот случай не видела).

---

## 3. Настройки — `config.yaml`

Все параметры в одном файле: доля test, глубина дерева, параметры LightGBM, порог классификатора предложений,
`alpha` для conformal, какие модели голосуют, насколько строго считать согласие, включать ли LLM.
Изменить → запустить `run_all.py` снова (или кнопкой в дашборде).

Словарь правил (какие слова означают дренаж, антибиотики и т. д.) — в `src/facts.py`, список `FACT_RULES`.

---

## 4. Дашборд (`dashboard/app.py`)

**Роль «Lékař»:**
- список случаев, сверху — `review` с высоким приоритетом;
- степень, статус, CCI, причины неуверенности;
- **Rozhodovací strom** — путь по дереву, у каждого узла цитаты; справа — факты с галочками:
  врач меняет факт → степень пересчитывается сразу → «Uložit opravu» с причиной → запись в audit log;
  «Potvrdit stupeň» — подтвердить без изменений; «Přijmout jako fakt» — принять предложение модели;
- **Časová osa** — ключевые события по дням, эпизоды (отделение/ORIM), CRP и лейкоциты на графике, вся госпитализация в сжатом виде;
- **Druhé názory** — что сказала каждая модель, conformal-множество, похожие случаи;
- **Dokumenty** — исходные документы, строки-доказательства подсвечены;
- **Historie oprav** — все правки по случаю.

**Роль «Výzkumný tým»** дополнительно:
- видит экспертную метку и совпадение;
- редактирует `config.yaml` прямо в дашборде и перезапускает pipeline;
- видит метрики на test, выученное дерево решений и важность признаков LightGBM;
- на экране «Oddělení» — какие факты врачи исправляют чаще всего (где улучшать правила).

Роли сейчас — переключатель, без паролей (для демо). В больнице — вход через больничный AD/LDAP.

Правки врачей учитываются и в `run_all.py --stage predict` (статус `corrected` / `confirmed`).

---

## 5. Как читать результаты (`data/results/report.md`)

Сравнивать настройки лучше по блоку **TRAIN (out-of-fold)**: он больше и стабильнее. На тесте из 30 случаев
один пациент = 3,3 % accuracy. Тест — для финальной проверки, когда настройки выбраны.


- **accuracy, macro-F1** — по всем классам; macro-F1 чувствителен к редким классам;
- **quadratic kappa, MAE (stupně)** — учитывают порядок шкалы: ошибка IIIa↔IIIb меньше, чем 0↔V;
- **Triage** — какая доля случаев решена автоматически и с какой точностью, сколько ошибок дерева ушло врачу;
- **Conformal** — фактическое покрытие (должно быть ≈ 1 − alpha) и средний размер множества.

На маленьких данных (например, 10 файлов) модели слабые, а conformal-множество огромное — тогда почти всё уходит
в `review`. Это правильное поведение: система честно говорит, что не уверена. Осмысленные цифры — на 500 случаях.

---

## 6. Структура

```
config.yaml            все параметры
requirements.txt
src/
  preprocess.py        XML -> хронология
  facts.py             факты (regex) + цитаты; FACT_RULES = словарь
  cd_tree.py           клиническое дерево CD, флаги, CCI, overrides
  llm_extract.py       LLM-экстрактор (Ollama/vLLM) — не тестирован с реальной моделью
  features.py          факты -> признаки
  sentence_clf.py      классификатор предложений (weak supervision)
  case_models.py       DT, порядковая регрессия, LightGBM, текстовая модель
  knn.py               похожие случаи
  conformal.py         conformal prediction
  agreement.py         согласие / triage
  run_all.py           вся цепочка (5 этапов)
  run_pipeline.py      только правила + дерево (быстрая проверка)
dashboard/app.py       дашборд Streamlit
data/raw, data/labels.csv
```
