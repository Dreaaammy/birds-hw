# Сегментация птиц

U-Net с энкодером ResNet‑18. Лучший средний IoU на полном `val` — **0,88313**. [Веса](https://github.com/Dreaaammy/birds-hw/releases/download/v1.0/best.pt) · [Конфигурация](configs/c_color.yaml) · [Отчёт](report.md) · [Ответы](answers.md)

## Установка

```bash
git clone https://github.com/Dreaaammy/birds-hw.git
cd birds-hw
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p weights
curl -fL --retry 2 https://github.com/Dreaaammy/birds-hw/releases/download/v1.0/best.pt -o weights/best.pt
```

SHA-256 весов — `8dac63599f3975ff2b87f623908a2f3f16172bb0ec52964805a9ffcfe09b025c`.

## Маски для новой папки

Укажите папку с фото и отдельную папку для масок. Путь `test/images/wren/bird.1.jpeg` даст `predictions/test/wren/bird.1.png`. Маска сохраняет размер фото и содержит только 0 и 255.

```bash
python predict.py --weights weights/best.pt --images test/images --output predictions/test
```

Флаг `--fast` включает ускорение. Устройство выбирается автоматически, доступны `--device cpu`, `--device mps` и `--device cuda`.

## Проверка на val

Скачайте [архив задания](https://drive.google.com/file/d/10f1H2T-5W-BiqabHHtlZ4ASs19TZmg8R/view) в корень проекта. Оценка читает предсказания из PNG. Ожидаемый результат на 1 406 изображениях — **0,88313**.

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
for config in a_bce b_dice c_color; do
  python train.py --config "configs/$config.yaml" --data-root data --runs-dir runs/experiments
done
python plot.py results/*.csv --output results/curves.png
python -m unittest discover -s tests -v
```

Для графика по новым запускам передайте `plot.py` их файлы `history.csv`.
