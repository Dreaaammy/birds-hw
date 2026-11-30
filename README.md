# Сегментация птиц

U-Net предсказывает один логит для каждого пикселя. Энкодер — ResNet‑18 с весами ImageNet. Декодер обучается с нуля. На каждом уровне он увеличивает карту признаков до размера соответствующего слоя энкодера, объединяет их по каналам и применяет две свёртки. Число каналов на выходе блока совпадает с числом каналов его skip-соединения.

## Установка и веса

Лучший результат на `val` — **IoU 0,88313**. Для предсказания достаточно Python 3.12 и готового чекпоинта. [Веса](https://github.com/Dreaaammy/birds-hw/releases/download/v1.0/best.pt) · [Конфигурация обучения](configs/c_color.yaml) · [Отчёт](report.md) · [Контрольные вопросы](answers.md)

```bash
git clone https://github.com/Dreaaammy/birds-hw.git
cd birds-hw
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p weights
curl -fL --retry 2 https://github.com/Dreaaammy/birds-hw/releases/download/v1.0/best.pt -o weights/best.pt
```

SHA-256 файла `best.pt` — `8dac63599f3975ff2b87f623908a2f3f16172bb0ec52964805a9ffcfe09b025c`.

## Предсказание для новой папки

Передайте корень с фотографиями, например `test/images`, и отдельную папку для результата. Каждая маска — одноканальный PNG исходного размера со значениями 0 и 255. Пример пути для `test/images/wren/bird.1.jpeg` — `predictions/test/wren/bird.1.png`.

```bash
python predict.py --weights weights/best.pt --images test/images --output predictions/test
```

Добавьте `--fast` для ускорения. На MPS и CUDA модель и вход переводятся в FP16, на CPU используется формат памяти `channels_last` с FP32. Устройство выбирается автоматически, его можно задать через `--device`.

## Воспроизведение IoU на val

Скачайте `data.zip` в корень репозитория и выполните команды. На Apple M3 Pro обычный режим дал `images=1406 mean_iou=0.88312781`. Оценка читает сохранённые PNG. [Архив задания](https://drive.google.com/file/d/10f1H2T-5W-BiqabHHtlZ4ASs19TZmg8R/view)

```bash
python -m zipfile -e data.zip .
python predict.py --weights weights/best.pt --images data/val/images --output predictions/val
python evaluate.py --predictions predictions/val --gt data/val/gt
```

## Проверка ускорения

Скрипт сравнивает два режима на одних весах и изображениях, прогревает модель и сохраняет время каждого прохода. Выберите доступное устройство. [Результаты и условия замера](report.md#скорость-инференса)

```bash
python benchmark.py --weights weights/best.pt --split data/val --device cpu
# На Mac с Apple Silicon:
python benchmark.py --weights weights/best.pt --split data/val --device mps
```

## Данные и метрика

Проверены все 8 382 пары в `train` и 1 406 пар в `val`. Пары сопоставляются по подпапке и имени без расширения. Фото переводятся в RGB. В `train` пять одноканальных фото и две маски с альфа-каналом. У маски берётся первый канал.

В архиве встречаются значения 0, 51, 102, 153, 204 и 255. Значения от 128 до 255 считаем птицей, от 0 до 127 — фоном. Граница проходит посередине между метками из условия.

На обучении изображение и маска отражаются вместе. Фото масштабируется билинейно, маска — методом ближайшего соседа. Для валидации сохраняем исходную маску, возвращаем логиты к её размеру и берём пиксели с логитом ≥ 0. Это соответствует вероятности ≥ 0,5. Считаем IoU каждого изображения, затем берём среднее. Две пустые маски дают 1, одна пустая — 0.

## Настройки первого запуска

С конфигурацией `configs/baseline.yaml` после одной эпохи на Apple M3 Pro (MPS) средний IoU на 1 406 изображениях `val` составил **0,83604**. Средняя ошибка обучения BCE — 0,08852.

- Одна эпоха нужна, чтобы проверить полный проход по данным. Пакет из 8 изображений проверен на локальном GPU. Загрузка идёт в основном процессе (`workers: 0`).
- Сторона 256 пикселей — стартовый размер из предобработки на семинаре по Oxford-IIIT Pet. Здесь используем весь кадр, чтобы сохранить птицу целиком. Среднее и стандартное отклонение RGB берём из настроек выбранных весов torchvision.
- Вероятность отражения 0,5 делает исходный и зеркальный варианты равновероятными. Seed 42 повторяет семинар и фиксирует инициализацию, порядок батчей и отражения.
- Используем `BCEWithLogitsLoss` и AdamW. Скорости обучения энкодера и декодера (0,0001 и 0,001) и `weight_decay` (0,0001) взяты из семинарского примера дообучения. Меньший шаг у энкодера нужен, чтобы плавнее обновлять предобученные признаки. [Семинар по Oxford-IIIT Pet](https://drive.google.com/file/d/1Z0yl5fktaVPTIquP0cc5O4SNl1UoQdvx/view)

## Эксперименты

Каждая модель начинает обучение с весов ImageNet и заново инициализированным декодером. Цикл ниже воспроизводит три эксперимента.

```bash
for config in a_bce b_dice c_color; do
  python train.py --config "configs/$config.yaml" --data-root data --runs-dir runs/experiments
done
```

Для короткого базового запуска подставьте `configs/baseline.yaml` в команду обучения. При первом обучении torchvision скачает веса энкодера. Для каждого запуска сохраняются фактическая конфигурация, `history.csv` и лучший по IoU чекпоинт `best.pt`. В Colab укажите `--runs-dir` на подключённом Google Drive.

График можно построить по сохранённым в репозитории логам. Для нового запуска передайте той же команде пути к его файлам `history.csv`. [Таблица и выводы](report.md)

```bash
python plot.py results/*.csv --output results/curves.png
python -m unittest discover -s tests -v
```
