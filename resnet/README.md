# ResNet на CIFAR-100: полный алгоритм и запуск на удалённом GPU

Цель: обучить CIFAR-ResNet (He et al., 2015, раздел 4.2) с нуля на CIFAR-100 **при том же бюджете, что и ViT**
(`vit/`), и сравнить результаты (`compare/REPORT.md`).

Файлы:

| файл | что делает |
|---|---|
| `resnet/model.py` | архитектура (без изменений из Модуля 1, только `num_classes`) |
| `resnet/train.py` | собирает ResNet и SGD, запускает общий цикл обучения |
| `resnet/run.sh` | все запуски ResNet подряд (ResNet-56, ResNet-20) |
| `common/data.py` | загрузка CIFAR-100 и аугментации (общие с ViT) |
| `common/engine.py` | цикл обучения, расписание LR, оценка, чекпоинты, логи (общие с ViT) |
| `compare/compare.py` | таблица и графики ViT против ResNet |

---

## 1. Алгоритм

### 1.1 Данные

- CIFAR-100: 50 000 train / 10 000 test, 100 классов, изображения 32×32×3. Torchvision скачивает его сам в `./data` (~170 МБ).
- Нормализация по каналам: mean = (0.5071, 0.4865, 0.4409), std = (0.2673, 0.2564, 0.2762).
- Аугментации на train (каждый раз заново, для каждой картинки):
  1. `RandomCrop(32, padding=4)`: дополнить нулями до 40×40 и вырезать случайный кусок 32×32;
  2. `RandomHorizontalFlip()`: отразить по горизонтали с вероятностью 0.5;
  3. `RandAugment(num_ops=2, magnitude=9)`: 2 случайные операции (поворот, сдвиг, контраст, posterize, ...) силы 9.
- Test: только нормализация.
- Батч 256, перемешивание каждую эпоху, `drop_last=True` → **195 шагов на эпоху**.

### 1.2 Архитектура (ResNet-6n+2, n = 9 для ResNet-56, n = 3 для ResNet-20)

```
вход (B, 3, 32, 32)
conv3x3(3→16) → BN → ReLU                                  (B, 16, 32, 32)
stage1: n × BasicBlock(16→16, stride 1)                     (B, 16, 32, 32)
stage2: n × BasicBlock(первый: 16→32, stride 2)             (B, 32, 16, 16)
stage3: n × BasicBlock(первый: 32→64, stride 2)             (B, 64,  8,  8)
global average pooling                                      (B, 64)
fc(64→100)                                                  (B, 100) логиты
```

BasicBlock: `out = ReLU( BN(conv3x3(ReLU(BN(conv3x3(x))))) + shortcut(x) )`.

- **Shortcut, вариант A из статьи** (без весов): если stride 2, берётся каждый второй пиксель (`x[:, :, ::2, ::2]`);
  если каналов больше, недостающие каналы дополняются нулями. Поэтому у ResNet и plain-сети одинаковое число параметров.
- Слоёв с весами: 6n conv в блоках + 1 первый conv + 1 fc = 6n+2.
- conv без bias (сразу после него BN, у BN есть свой сдвиг β).
- Инициализация: Kaiming normal (fan_out, ReLU) для conv; BN: γ = 1, β = 0; fc: по умолчанию PyTorch.

| модель | n | параметры | прямой проход, FLOPs/изображение |
|---|---|---|---|
| ResNet-20 | 3 | 0.28 M | 81 M |
| ResNet-56 | 9 | 0.86 M | 251 M |
| ResNet-110 (по желанию) | 18 | 1.73 M | ~505 M |
| *для сравнения: ViT (vit/baseline)* | – | *12.50 M* | *1658 M* |

### 1.3 Функция потерь

Кросс-энтропия со сглаживанием меток ε = 0.1: целевое распределение равно 1 − ε + ε/100 для правильного класса
и ε/100 для остальных 99 классов.

```
L = −Σ_k q_k · log softmax(z)_k
```

### 1.4 Оптимизатор

SGD с моментом Нестерова: lr = 0.1, momentum = 0.9, weight decay = 5e-4.
Weight decay применяется только к весам conv и fc (тензоры с ndim ≥ 2), **не** к γ/β в BatchNorm и не к bias в fc.
Градиенты не обрезаются (у ViT обрезаются до нормы 1.0, но это стандарт только для трансформеров).

```
v ← μ·v + (g + λ·w)          # λ = 5e-4 (0 для BN/bias), μ = 0.9
w ← w − lr · (g + λ·w + μ·v) # Нестеров
```

### 1.5 Расписание learning rate (обновляется на каждом шаге)

Всего T = 200 · 195 = 39 000 шагов, разогрев W = 10 · 195 = 1 950 шагов.

```
lr(t) = 0.1 · (t+1)/W                                  если t < W     (линейный разогрев)
lr(t) = 0.1 · 0.5 · (1 + cos(π · (t−W)/(T−W)))         иначе          (косинус до 0)
```

### 1.6 Ускорение

- bfloat16 autocast (смешанная точность) на GPU Ampere и новее (RTX 30xx/40xx, A100, H100); потери считаются в float32.
  GradScaler для bf16 не нужен. На более старых GPU обучение идёт в fp32.
- `channels_last` для весов и входов (быстрее для свёрток на тензорных ядрах), TF32, `cudnn.benchmark`.

### 1.7 Цикл обучения (псевдокод)

```
seed(0); модель = resnet(depth, 100) на GPU; opt = SGD(...)
если есть runs/resnet/<name>/last.pt: загрузить модель, opt, номер эпохи (продолжить)
for epoch in 1..200:
    model.train()
    for (x, y) in train_loader:                 # 195 шагов
        lr = lr(t) для всех групп параметров
        logits = model(x)                       # bf16
        loss = CE_label_smoothing(logits, y)
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); test_loss, test_acc = оценка на 10 000 тестовых картинок
    дописать строку в log.jsonl; сохранить last.pt
записать summary.json
```

Главная метрика: **top-1 test accuracy на последней (200-й) эпохе**. Лучшая эпоха тоже записывается, но для
выводов не используется: выбирать эпоху по тесту значит подгонять результат под тестовый набор.

### 1.8 Что получается на выходе (`runs/resnet/<name>/`)

| файл | содержимое | забирать с сервера? |
|---|---|---|
| `config.json` | все настройки, параметры, FLOPs, имя GPU, версия torch | да |
| `log.jsonl` | одна строка на эпоху: epoch, lr, train_loss, train_acc, test_loss, test_acc, grad_norm, epoch_time, img_per_s, peak_mem_GB | да |
| `summary.json` | итог: final/best test acc, параметры, время | да |
| `last.pt` | веса и состояние оптимизатора (~7 МБ для ResNet-56) | не обязательно |

---

## 2. Запуск на удалённом GPU: пошагово

Ниже `user@gpu-host` = твой сервер, `~/VitOnCifar100` = папка проекта на нём. Все команды запускаются **из корня
репозитория** (там, где лежат `common/`, `resnet/`, `vit/`).

### Шаг 1. Скопировать проект на сервер

Вариант А, через git (если репозиторий есть на GitHub):
```bash
# локально
git push
# на сервере
git clone <url-репозитория> ~/VitOnCifar100
```

Вариант Б, через rsync с локальной машины (без `.venv`; датасет можно тоже скопировать, тогда его не придётся качать):
```bash
rsync -avz --exclude .venv --exclude .idea --exclude __pycache__ --exclude '*.pt' \
    ~/PycharmProjects/VitOnCifar100/ user@gpu-host:~/VitOnCifar100/
```

### Шаг 2. Окружение

```bash
ssh user@gpu-host
cd ~/VitOnCifar100
nvidia-smi                       # GPU виден? какая версия CUDA у драйвера?
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt  # torch, torchvision, matplotlib
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Должно напечатать `True` и имя GPU. Если `False`: поставь сборку torch под CUDA драйвера, например
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124` (номер cuXXX подбери по
`nvidia-smi` на https://pytorch.org/get-started/locally/).
Если на сервере уже есть conda или docker-образ с PyTorch, можно взять его и доустановить только `matplotlib`.

### Шаг 3. Быстрая проверка (около 1 минуты)

```bash
python -m resnet.model                                             # должно напечатать OK
python resnet/train.py --depth 20 --epochs 1 --max-steps 20 --name smoke
rm -rf runs/resnet/smoke                                           # удалить тестовый запуск
```
Первый запуск скачает CIFAR-100 в `./data`. В выводе должны быть `device: <имя GPU>` и строка `ep 1/1 ...`.

Число процессов загрузки данных по умолчанию 8 (`--workers 8`). Посмотри `nproc`: если ядер меньше 8, добавь
`--workers <nproc>` в команды в `resnet/run.sh`. RandAugment выполняется на CPU, поэтому маленькие ResNet часто
упираются в CPU, а не в GPU: загрузку GPU видно в `nvidia-smi`.

### Шаг 4. Обучение в tmux (переживает разрыв SSH)

```bash
tmux new -s resnet
source .venv/bin/activate
bash resnet/run.sh 2>&1 | tee resnet.log
# отсоединиться: Ctrl-b, затем d. Можно закрывать SSH.
```

Скрипт обучит ResNet-56, затем ResNet-20 (200 эпох каждую). Дополнительно (не тот же бюджет, по желанию):
`EXTRA=1 bash resnet/run.sh` ещё обучит ResNet-110 и ResNet-56 без RandAugment.

Ориентир по времени: на RTX 4050 Laptop быстрый тест дал ~4 200 img/s для ResNet-56 (~12 с на эпоху, **~45 мин** на
200 эпох) и ~8 800 img/s для ResNet-20 (~25 мин). На серверном GPU будет так же или быстрее, если хватает ядер CPU.

### Шаг 5. Следить за обучением

```bash
ssh user@gpu-host
tmux attach -t resnet                              # вернуться в сессию
tail -f ~/VitOnCifar100/resnet.log                 # или просто смотреть лог
tail -n 2 ~/VitOnCifar100/runs/resnet/resnet56/log.jsonl
watch -n 2 nvidia-smi                              # загрузка GPU
```

Если процесс упал или сервер перезагрузился, запусти **ту же команду** ещё раз: каждый запуск продолжит с
`last.pt` с того места, где остановился, а законченные запуски напишут `already finished` и пропустятся.

### Шаг 6. Забрать результаты

С локальной машины (без весов, только логи, около 100 КБ):
```bash
cd ~/PycharmProjects/VitOnCifar100
rsync -avz --exclude '*.pt' user@gpu-host:~/VitOnCifar100/runs/resnet/ runs/resnet/
rsync -avz user@gpu-host:~/VitOnCifar100/resnet.log .        # консольный лог, по желанию
```
С весами: убери `--exclude '*.pt'`. Без rsync: `scp -r user@gpu-host:~/VitOnCifar100/runs/resnet runs/`.

Или через git (на сервере): `git add runs/resnet && git commit -m "ResNet results" && git push`, локально `git pull`
(`*.pt` в `.gitignore`, поэтому закоммитятся только логи).

Проверка, что всё на месте:
```bash
cat runs/resnet/resnet56/summary.json runs/resnet/resnet20/summary.json
```

### Шаг 7. Сравнение с ViT (локально)

Когда есть и `runs/vit/baseline`, и `runs/resnet/*`:
```bash
python compare/compare.py vit/baseline resnet/resnet20 resnet/resnet56
```
Получишь `runs/compare/vit-baseline_vs_resnet-resnet20_vs_resnet-resnet56.md` (таблица) и `.png` (4 графика).
Вставь их в `compare/REPORT.md` и заполни раздел анализа.

Скрипт сам предупредит (`WARNING`), если запуски отличаются по бюджету (epochs, bs, randaug, label_smoothing,
warmup) или если какой-то запуск не дошёл до 200 эпох.

---

## 3. Частые проблемы

| симптом | решение |
|---|---|
| `CUDA out of memory` | не должно случаться (ResNet-56 при батче 256 занимает лишь несколько ГБ, см. `peak_mem_GB` в логе); проверь, не занят ли GPU другим процессом (`nvidia-smi`) |
| GPU загружен на 30–50 % | упор в CPU (RandAugment): увеличь `--workers` до числа ядер |
| `Too many open files` / ошибки DataLoader | уменьши `--workers` до 4 |
| нет интернета на сервере | скопируй `data/` локально через rsync (шаг 1Б), torchvision не станет качать заново |
| в логе `GPU has no native bf16` (V100, T4 и старше) | это нормально: AMP отключается сам, обучение идёт в fp32, медленнее, точность та же |
| хочешь начать запуск заново | `rm -rf runs/resnet/<name>` и запусти снова |
