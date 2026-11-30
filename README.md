# Сегментация птиц

U-Net с энкодером ResNet‑18. Лучший средний IoU на полном `val` — **0,90301**. [Веса](https://github.com/Dreaaammy/birds-hw/releases/download/v1.2/best.pt) · [Конфигурация](configs/c_color_25ep.yaml) · [Отчёт](report.md) · [Ответы](answers.md)

## Установка

```bash
git clone https://github.com/Dreaaammy/birds-hw.git
cd birds-hw
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p weights
curl -fL --retry 2 https://github.com/Dreaaammy/birds-hw/releases/download/v1.2/best.pt -o weights/best.pt
```

SHA-256 весов — `6fc65a17ef96546abde31d8fedf5e5e0bffaf150138ed4a16173b3906ddd14ae`.

## Маски для новой папки

Укажите папку с фото и отдельную папку для масок. Путь `test/images/wren/bird.1.jpeg` даст `predictions/test/wren/bird.1.png`. Маска сохраняет размер фото и содержит только 0 и 255.

```bash
python predict.py --weights weights/best.pt --images test/images --output predictions/test
```

Флаг `--fast` включает ускорение. Автовыбор проверяет CUDA, затем MPS, затем использует CPU. Для явного выбора передайте `--device cuda`, `--device mps` или `--device cpu`.

## Проверка на val

Сохраните архив задания в корень проекта под именем `data.zip`. Ожидаемый средний IoU по 1 406 сохранённым PNG — **0,90301**. [Скачать архив](https://drive.google.com/file/d/10f1H2T-5W-BiqabHHtlZ4ASs19TZmg8R/view)

```bash
python -m zipfile -e data.zip .
python predict.py --weights weights/best.pt --images data/val/images --output predictions/val
python evaluate.py --predictions predictions/val --gt data/val/gt
```

По умолчанию пиксель `gt ≥ 128` считается птицей. Для проверки других трактовок полутонов добавьте к команде оценки `--gt-threshold 1` или `--gt-threshold 255`. [Влияние порога](report.md#данные-и-модель)

## Сравнение скорости

Команда сравнивает обычный и ускоренный режимы на полном `val`. Для GPU Apple замените `cpu` на `mps`. [Замеры и границы таймера](report.md#скорость-инференса)

```bash
OMP_NUM_THREADS=6 python benchmark.py --weights weights/best.pt --split data/val --device cpu
```

## Обучение и графики

Каждый запуск сохраняет `config.yaml`, `history.csv` и лучший по IoU чекпоинт `best.pt`. Для запусков с инициализацией ImageNet torchvision один раз загружает веса энкодера. В Colab в первой строке команд обучения укажите `runs_root=/content/drive/MyDrive/birds-hw/runs`. Тогда чекпоинты и логи сохранятся на Drive.

Для повтора победившего этапа используйте опубликованные веса эпохи 15. Команда продолжит с эпохи 16 с новым AdamW.

```bash
runs_root=runs
mkdir -p "$runs_root"
run_dir=$(mktemp -d "$runs_root/reproduce.XXXXXX")
curl -fL --retry 2 https://github.com/Dreaaammy/birds-hw/releases/download/v1.2/c15-best.pt -o weights/c15-best.pt
python train.py --config configs/c_color_25ep.yaml --init-weights weights/c15-best.pt --data-root data --runs-dir "$run_dir"
```

Для графика обучите остальные варианты в том же каталоге. Короткие запуски C воспроизводятся с `configs/c_color.yaml` и `configs/c_color_9ep.yaml`.

```bash
for config in a_bce b_dice c_color_15ep; do
  python train.py --config "configs/$config.yaml" --data-root data --runs-dir "$run_dir"
done
python plot.py "$run_dir"/*/history.csv --output "$run_dir/curves.png"
```

Тесты запускаются командой `python -m unittest discover -s tests -v`.
