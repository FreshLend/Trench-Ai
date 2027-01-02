# Trench-Ai **RU** | [EN](README.EN.md)

Модульный open-source фреймворк на Python и PyTorch для обучения с нуля, оффлайн-дистилляции знаний, прогрессивного масштабирования весов, агентного RL-самообучения и zero-copy инференса омнимодальных нейросетей архитектуры `LeviathanOmniMoE`. Использует собственный бинарный контейнер `.ltc` (Leviathan Tensor Container) с 64-байтным выравниванием и загрузкой через `mmap`.

## Особенности

- **Гибридная архитектура 3:1 (`LeviathanOmniMoE`)**: объединяет строгую каузальную рекуррентность `Gated DeltaNet-2` (`ShortConv1d`, `NoPE`, точный параллельный расчёт Chunkwise WY через треугольное обращение при обучении, `O(1)` по памяти на шаг и пооконное квантование состояния `LeapQuant`) со слоями `Sliding Window GQA` (`RoPE theta=500000`, опциональное сжатие KV-кэша в `Q8_0`) и нормализацией `RMSNorm`.
- **Память и векторное мышление**:
  - `EngramMemory`: детерминированная хэш-таблица 2-грамм и 3-грамм с выборкой за `O(1)` и режимами размещения `auto`, `cpu`, `hybrid` (LFU-кэш в VRAM) и `gpu`.
  - `ElasticTitansMemory`: долговременная нейропамять реального времени с упругим EMA-якорем для запоминания фактов диалога без перезаписи основных весов.
  - `Mixture-of-Recursions (MoR)`: обучаемый контроллер остановки (Halting Gate) для многошагового размышления в векторном пространстве на сложных токенах и прогрессивным прогревом глубины.
  - `Matryoshka Block Stacking`: обучение с промежуточным выходом на половине глубины слоёв для запуска лёгкой версии (`--submodel half`) без отдельного обучения.
  - `BitLinear`: опциональные тритные слои 1.58 бита (`--ternary`).
- **Оптимизатор 8-bit Gram MuonAdamW**: 3-шаговая ортогонализация Ньютона-Шульца через меньшую матрицу Грама с перезапуском на 2-й итерации и хранением моментума в `INT8`.
- **Модульная сборка и эволюция поколений**:
  - Обучение базового ствола (`train-base`) с in-memory кэшированием корпусов до 64 МБ или оффлайн-дистилляция по предвычисленным топ-K логитам модели-учителя (`distill-base`).
  - Прогрессивное масштабирование весов со слабого железа на мощное (`upscale`: например, с `potato` до `ultra`) через расширение ширины и добавление слоёв с нулевой инициализацией остаточных связей.
  - Изолированное обучение произвольных модулей навыков, языков и модальностей в папках `data/<module_name>/` без перезаписи базового ствола.
  - Объединение модулей в режимах `moe` (маршрутизация по центроидам), `ties` (`DARE-TIES`) и `hybrid` (`DARE-TIES` в ствол + `MoE`-слоты) с проверкой совместимости `base_id` (`--allow-incompatible`) и фиксацией нового поколения базы (`promote-base`).
- **Агентный RLVR (`rl-grpo`)**: алгоритм `Step-Aware DAPO / Dr. GRPO` с динамической фильтрацией групп с нулевой дисперсией наград, песочницей компиляции кода (`Python`, `Rust`, `HTML/CSS/JS`), выполнением агентных вызовов (`<tool>`, `<python>` -> `<|tool_result|>`) и детектором честности против галлюцинаций.
- **Распределённый рой (`Decoupled DiLoCo + RDA`)**: асинхронное обучение на разнородных устройствах с `INT4`-сжатием дельт, переключением по резервным адресам мастера (`--urls`), регулировкой нагрузки (`--threads`, `--max-load`) и балансировщиком инференса.
- **Нативный контейнер `.ltc`**: схемы `BF16`, `FP16`, `Q8_0`, `INT4`, `T1_58` (упаковка 5 тритов в 1 байт), `UD-Q8` и `UD-Q4` с zero-copy загрузкой через `mmap` и встроенным OpenAI-совместимым API-сервером (`/v1/chat/completions`).

## Установка

Требуется Python 3.10+ и PyTorch.

```bash
pip install trench-ai
```

Для поддержки `.parquet`, медиафайлов (`.png`, `.jpg`, `.mp4`) и JIT-ускорения на CPU:

```bash
pip install "trench-ai[full]"
```

Установка из исходников:

```bash
git clone https://github.com/FreshLend/Trench-Ai.git
cd Trench-Ai
pip install -e .
```

## Быстрый старт

### Интерактивное меню

Запуск без аргументов открывает консольное меню управления:

```bash
trench
```

### Автоматическая загрузка датасетов и запуск обучения

В репозитории доступен готовый манифест открытых датасетов (`datasets.json`) и скрипты для быстрого старта:

```bash
python scripts/download_data.py --dry-run
python scripts/download_data.py --module base
python scripts/train.py --profile auto
```

### Полный цикл работы через CLI

1. **Сборка и фиксация словаря**:
   Поместите текстовые файлы (`.txt`, `.jsonl`, `.jsonl.gz`, `.parquet`) или необработанные медиафайлы (`.wav`, `.png`, `.jpg`, `.mp4`) в папку `data/base/`.
   ```bash
   trench --mode build-vocab
   ```

2. **Обучение омни-медиа VQ-VAE кодека** (опционально, для генерации и распознавания звука, изображений и видео):
   ```bash
   trench --mode train-codec --steps 300
   ```

3. **Обучение базового ствола**:
   ```bash
   trench --mode train-base --profile low --steps 500
   ```
   Или оффлайн-дистилляция от модели-учителя (из шардов `.pt` / `.npz` в `data/distill_logits/`):
   ```bash
   trench --mode distill-base --profile low --steps 500
   ```

4. **Обучение изолированных модулей**:
   Создайте любую папку внутри `data/<module_name>/` (например, `data/coding/` или `data/math/`):
   ```bash
   trench --mode train-module --profile low --module coding --steps 300
   trench --mode train-module --profile low --module math --steps 300
   ```

5. **Сборка модели**:
   ```bash
   trench --mode assemble --profile low --modules all --merge-mode hybrid
   ```

6. **RLVR-оптимизация рассуждений и честности**:
   ```bash
   trench --mode rl-grpo --profile low --model artifacts/leviathan_low_hybrid.pt --steps 100
   ```

7. **Независимый экзамен (Holdout 5% и внешние бенчмарки `benchmarks/*.jsonl`)**:
   ```bash
   trench --mode eval --profile low --model artifacts/leviathan_low_hybrid.pt
   ```

8. **Экспорт в `.ltc`, чат и локальный API-сервер**:
   ```bash
   trench --mode export --profile low --model artifacts/leviathan_low_hybrid.pt --quant UD-Q4
   trench --mode chat --model artifacts/leviathan_low_ud_q4.ltc
   trench --mode serve --model artifacts/leviathan_low_ud_q4.ltc --port 8080
   ```

## Аппаратные профили

| Профиль | Всего параметров | Активных / токен | Размерность (`dim`) | Слои | Эксперты MoE | Контекст | Назначение |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `potato` | `25,293,798` (~25.3M) | `22,639,590` (~22.6M) | 192 | 4 | 4 (top-1) | 256 | Слабые CPU, быстрые тесты пайплайна |
| `very_low` | `101,908,796` (~101.9M) | `80,675,132` (~80.7M) | 384 | 6 | 6 (top-2) | 384 | Многоядерные CPU без GPU |
| `low` | `218,550,162` (~218.6M) | `143,052,690` (~143.1M) | 512 | 8 | 8 (top-2) | 512 | Видеокарты начального уровня (4-6 ГБ VRAM) |
| `medium` | `385,042,802` (~385.0M) | `237,586,802` (~237.6M) | 640 | 10 | 8 (top-2) | 1024 | Видеокарты среднего класса (8-12 ГБ VRAM) |
| `high` | `856,338,950` (~856.3M) | `431,665,670` (~431.7M) | 768 | 12 | 12 (top-2) | 2048 | Производительные GPU (16-24 ГБ VRAM) |
| `ultra` | `1,266,118,992` (~1.27B) | `591,753,552` (~591.8M) | 896 | 14 | 12 (top-2) | 4096 | Топовые GPU и серверы (24-32+ ГБ VRAM) |

## Форматы квантования `.ltc`

| Схема | Описание | Применение |
| :--- | :--- | :--- |
| `BF16` / `FP16` | Нативные 16-битные тензоры без сжатия | Максимальная точность на GPU и CPU |
| `Q8_0` | Групповое 8-битное квантование (блок 64) | Быстрый инференс без потери качества |
| `INT4` | Групповое 4-битное квантование (блок 64) | Максимальное сжатие на слабом железе |
| `T1_58` | Упаковка 5 тритов `{-1, 0, +1}` в 1 байт по основанию 3 | Нативный формат для тритных моделей (`--ternary`) |
| `UD-Q8` | Динамическое смешанное 8-битное квантование | Баланс точности ключевых слоёв и сжатия |
| `UD-Q4` | Динамическое смешанное 4-битное квантование | Рекомендуемый формат для локального запуска |

## Python SDK

```python
from trench import TrenchFactory

factory = TrenchFactory(profile="low", work_dir="./workspace")
factory.build_vocab()
factory.train_base(steps=200)
factory.train_module("coding", steps=150)

assembled = factory.assemble(modules="all", merge_mode="hybrid")
ltc_path = factory.export_ltc(str(assembled), quant="UD-Q4")

runtime = factory.load_runtime(str(ltc_path))
print(runtime.generate_text("Напиши функцию на Python для проверки простого числа."))
runtime.close()
```

## Архитектура репозитория

- `trench/__init__.py` - Высокоуровневый Python SDK (`TrenchFactory`).
- `trench/cli.py` - Единый CLI и интерактивное меню.
- `trench/core/config.py` - Аппаратные профили и управление директориями.
- `trench/core/tokenizer.py` - Омнимодальный токенизатор и обучаемые VQ-VAE кодеки.
- `trench/core/data.py` - Потоковый сканер данных, разделение 95/5 и упаковка последовательностей.
- `trench/core/model.py` - Архитектура `LeviathanOmniMoE`, `Engram`, `Titans`, `MoR` и оптимизатор `MuonAdamW`.
- `trench/core/modular.py` - Обучение базы, дистилляция, `upscale`, сборка модулей и `DAPO / Dr. GRPO`.
- `trench/core/arena.py` - Независимый экзаменатор и мультиязычная песочница проверки кода.
- `trench/core/swarm.py` - Распределённое обучение `Decoupled DiLoCo + RDA` и балансировка инференса.
- `trench/core/ltc_format.py` - Квантователь `.ltc`, zero-copy рантайм через `mmap` и OpenAI API-сервер.
- `datasets.json` - Манифест открытых датасетов для базового ствола и модулей.
- `scripts/download_data.py` - Загрузчик и нормализатор датасетов.
- `scripts/train.py` - Скрипт непрерывного обучения базовой модели или отдельных модулей.

## Лицензия

Проект распространяется под лицензией **MIT**.