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

Флаг `--fast` включает ускорение. Автовыбор проверяет CUDA, затем MPS, затем использует CPU. Для явного выбора передайте `--device cuda`, `--device mps` или `--device cpu`.

## Проверка на val

Сохраните архив задания в корень проекта под именем `data.zip`. Ожидаемый средний IoU по 1 406 сохранённым PNG — **0,89614**. [Скачать архив](https://drive.google.com/file/d/10f1H2T-5W-BiqabHHtlZ4ASs19TZmg8R/view)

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

Каждый запуск сохраняет `config.yaml`, `history.csv` и лучший по IoU чекпоинт `best.pt`. При первом обучении torchvision скачает веса ImageNet. В Colab в первой строке команд обучения укажите `runs_root=/content/drive/MyDrive/birds-hw/runs`. Тогда чекпоинты и логи сохранятся на Drive.

Для обучения победителя выполните команды в одной оболочке.

```bash
runs_root=runs
mkdir -p "$runs_root"
run_dir=$(mktemp -d "$runs_root/reproduce.XXXXXX")
python train.py --config configs/c_color_9ep.yaml --data-root data --runs-dir "$run_dir"
```

Чтобы повторить график сравнения, обучите A и B в том же каталоге. График строится по новым логам. Исходный трёхэпоховый C доступен в `configs/c_color.yaml`.

```bash
for config in a_bce b_dice; do
  python train.py --config "configs/$config.yaml" --data-root data --runs-dir "$run_dir"
done
python plot.py "$run_dir"/*/history.csv --output "$run_dir/curves.png"
```

Тесты запускаются командой `python -m unittest discover -s tests -v`.
