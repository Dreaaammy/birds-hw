# Сегментация птиц

U-Net с энкодером ResNet‑18. Лучший средний IoU на полном `val` — **0,89614**. [Веса](https://github.com/Dreaaammy/birds-hw/releases/download/v1.1/best.pt) · [Конфигурация](configs/c_color_9ep.yaml) · [Отчёт](report.md) · [Ответы](answers.md)

## Установка

```bash
git clone https://github.com/Dreaaammy/birds-hw.git
cd birds-hw
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p weights
curl -fL --retry 2 https://github.com/Dreaaammy/birds-hw/releases/download/v1.1/best.pt -o weights/best.pt
```

SHA-256 весов — `141c925ca90a420c6d7fb17190e1ca63d3a050893eb9a21c1fc4eb92b2bd0e29`.

## Маски для новой папки

Укажите папку с фото и отдельную папку для масок. Путь `test/images/wren/bird.1.jpeg` даст `predictions/test/wren/bird.1.png`. Маска сохраняет размер фото и содержит только 0 и 255.

```bash
python predict.py --weights weights/best.pt --images test/images --output predictions/test
```

Флаг `--fast` включает ускорение. Устройство выбирается автоматически, доступны `--device cpu`, `--device mps` и `--device cuda`.

## Проверка на val

Скачайте [архив задания](https://drive.google.com/file/d/10f1H2T-5W-BiqabHHtlZ4ASs19TZmg8R/view) в корень проекта. Оценка читает предсказания из PNG. Ожидаемый результат на 1 406 изображениях — **0,89614**.

```bash
python -m zipfile -e data.zip .
python predict.py --weights weights/best.pt --images data/val/images --output predictions/val
python evaluate.py --predictions predictions/val --gt data/val/gt
```

## Сравнение скорости

Команда сравнивает обычный и ускоренный режимы на полном `val`. Для GPU Apple замените `cpu` на `mps`. [Замеры и границы таймера](report.md#скорость-инференса)

```bash
python benchmark.py --weights weights/best.pt --split data/val --device cpu
```

## Обучение и графики

Для каждого запуска создаётся каталог с `config.yaml`, `history.csv` и лучшим по IoU чекпоинтом `best.pt`. В Colab укажите в `--runs-dir` папку на Google Drive. При первом обучении torchvision скачает веса ImageNet.

```bash
python train.py --config configs/c_color_9ep.yaml --data-root data --runs-dir runs/experiments
python plot.py results/a_bce.csv results/b_dice.csv results/c_color_9ep.csv --output results/curves.png
python -m unittest discover -s tests -v
```

Для трёхэпоховых запусков используйте `a_bce.yaml`, `b_dice.yaml` и `c_color.yaml` из каталога `configs`. Для графика по новым запускам передайте `plot.py` их файлы `history.csv`.
