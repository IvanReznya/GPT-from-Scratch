# GPT from Scratch · сравнение языковых моделей

Учебный NLP-проект: собственный byte-level BPE, decoder-only Transformer на PyTorch и две частотные модели языка. Цель — проверить, дает ли обучение контекстных представлений преимущество перед локальными частотами на небольшом русскоязычном корпусе.

**Результат:** на четырех тестовых рассказах GPT снижает perplexity на **23,94%** относительно биграмной модели и на **39,07%** относительно триграмной. Это результат одного небольшого эксперимента; подробности и ограничения — в [отчете](REPORT.md).

| Модель | Test NLL ↓ | Test perplexity ↓ |
|---|---:|---:|
| GPT, 167 168 параметров | 4,4288 | **83,83** |
| Биграмная | 4,7025 | 110,22 |
| Триграмная | 4,9243 | 137,59 |

## Запуск

Python 3.10+ и PyTorch. Проверено на Python 3.14 / PyTorch 2.15.0, CPU. Для установки в новом окружении:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Сравнение с существующим GPT-чекпойнтом:

```bash
python train_bigram.py
python train_trigram.py
python evaluate_test.py
python -m unittest discover -s tests -v
```

Отдельная оценка: `python evaluate_gpt.py`, `python evaluate_bigram.py`, `python evaluate_trigram.py`. Общий оценщик сохраняет CSV и JSON с хешами артефактов в `results/comparison/`. Повторный запуск обновляет эти файлы; исходный CSV старого эксперимента сохранен отдельно.

Обучение нового GPT с seed=42:

```bash
python train_gpt.py --epochs 3 --output-dir checkpoints/gpt
python evaluate_test.py --gpt-checkpoint checkpoints/gpt/best_model.pt --tokenizer checkpoints/gpt/tokenizer.json --output-dir results/retrained
```

`train.py` оставлен совместимым входом для обучения GPT. Новый запуск сохраняет веса в `checkpoints/gpt/`, исходные веса `checkpoints/best_model.pt` сохраняются. Если токенизатор отсутствует, обучение GPT строит его только по train; существующий токенизатор можно передать через `--tokenizer`. При замене токенизатора нужно заново обучить обе частотные модели с тем же `--tokenizer`.

## Устройство

- `model/`: GPT, causal multi-head attention, Transformer block, разреженная n-граммная модель.
- `tokenizer/bpe.py`: обучение слияний BPE, кодирование UTF-8 и сохранение словаря.
- `train_gpt.py`, `train_bigram.py`, `train_trigram.py`: независимые точки входа обучения.
- `evaluate_test.py`: единый протокол; `evaluate_*.py` — отдельные точки входа.
- `data/`: train, validation и четыре тестовых рассказа.
- `tests/`: сохранение BPE, нормировка n-граммных вероятностей, учет контекста и причинность attention.
- `results/comparison/`: измеренные метрики и происхождение артефактов.

Проект демонстрирует реализацию модели, подготовку общего baseline, выбор гиперпараметров на validation и анализ результатов. Источник и права на корпус перед публичным распространением следует документировать: в исходном проекте они не указаны.
