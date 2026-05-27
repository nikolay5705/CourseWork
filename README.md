# Порівняльний аналіз методів 3D-реконструкції

**Курсова робота — Мороз Микола Олександрович, ПА-23-1**  
Дніпровський національний університет імені Олеся Гончара  
Факультет прикладної математики та інформаційних технологій

---

## Про проєкт

Програмне середовище для порівняльного аналізу п'яти методів 3D-реконструкції у комп'ютерному зорі:

| # | Алгоритм | Скрипт |
|---|----------|--------|
| 1 | SfM + PMVS (розріджена хмара точок) | `scripts/run_sfm.py` |
| 2 | SfM + PatchMatch MVS (щільна хмара) | `scripts/run_patchmatch.py` |
| 3 | Stereo SGM (стерео-пара) | `scripts/run_stereo.py` |
| 4 | NeRF — TinyNeRF демонстрація | `scripts/run_nerf_tsdf.py` |
| 5 | Open3D TSDF (RGB-D реконструкція) | `scripts/run_nerf_tsdf.py` |

---

## Вимоги

- **Python 3.11.6** — обов'язково. `open3d==0.18.0` підтримує лише цю версію.
- Платформа: macOS Apple Silicon M2 Pro (основна). Linux/Windows теоретично сумісні.
- ~2 ГБ вільного місця.

---

## Встановлення

```bash
# 1. Клонувати репозиторій
git clone <repo-url>
cd coursework

# 2. Створити та активувати віртуальне середовище
python3.11 -m venv venv
source venv/bin/activate        # macOS / Linux
# venv\Scripts\activate         # Windows

# 3. Встановити залежності
pip install -r requirements.txt
```

---

## Запуск алгоритмів

### Алгоритм 1 — SfM + PMVS

Structure from Motion: розріджена 3D-реконструкція з набору фотографій.

**Вхідні дані:** 56 фотографій кружки GoT у `data/raw/images/` (iPhone 15 Pro Max, 4032×3024 пікс).

```bash
python main.py sfm --images data/raw/images/ --fx 4838 --fy 4838 --cx 2016 --cy 1512
```

**Результат:** `outputs/sfm/result.ply` (20 797 точок), `outputs/sfm/poses.json`, `outputs/sfm/screenshot.png`.  
**Час виконання:** ~162 сек.

---

### Алгоритм 2 — SfM + PatchMatch MVS

> **Увага: цей алгоритм потребує попереднього запуску Алгоритму 1 (SfM).**  
> Скрипт зчитує пози камер з файлу `outputs/sfm/poses.json`, що генерується SfM.  
> Якщо запустити PatchMatch без SfM — алгоритм завершиться з помилкою про відсутній файл поз.

Щільна MVS-реконструкція: будує хмару у 406 разів щільнішу за розріджений SfM.

**Вхідні дані:** ті ж 54 фотографії + `outputs/sfm/poses.json` (з Алгоритму 1).

```bash
# Спочатку — обов'язково запустити Алгоритм 1:
python main.py sfm --images data/raw/images/ --fx 4838 --fy 4838 --cx 2016 --cy 1512

# Потім — PatchMatch MVS:
python main.py patchmatch --scale 0.25 --patch-size 11 --no-vis
```

**Результат:** `outputs/sfm_patchmatch/result.ply` (7 554 700 точок).  
**Час виконання:** ~36 сек.

---

### Алгоритм 3 — Stereo SGM

Semi-Global Matching: щільна реконструкція зі стерео-пари (два знімки з горизонтальним зсувом 15 см).

**Вхідні дані:** `data/raw/images/left.jpg` та `data/raw/images/right.jpg` (iPhone 15 Pro Max, 4284×5712 пікс).

```bash
python main.py stereo \
  --left  data/raw/images/left.jpg \
  --right data/raw/images/right.jpg \
  --focal 4838 --baseline 0.15 --max-z 200.0 --num-disp 64
```

**Результат:** `outputs/stereo/disparity.png` (карта диспаратності), `outputs/stereo/result.ply` (9 463 504 точки).  
**Час виконання:** ~11 сек — найшвидший серед усіх методів.

---

### Алгоритм 4 — NeRF (TinyNeRF демонстрація)

Демонстрація трьох ключових компонентів Neural Radiance Fields на NumPy без GPU:
- positional encoding (координати: 3 → 39 вимірів)
- стратифікована вибірка точок вздовж променів
- volume rendering (синтез кольору та карти глибини)

> Повноцінне навчання NeRF для реального об'єкта потребує GPU та 15–30 хвилин. Даний режим — лише демонстрація математики методу.

```bash
python main.py nerf
```

**Результат:** `outputs/nerf_tsdf/demo_cloud.ply`, числові характеристики у консолі.  
**Час виконання:** < 1 сек.

---

### Алгоритм 5 — Open3D TSDF

Об'ємна реконструкція: інтеграція 20 синтетичних RGB-D кадрів (імітація Intel RealSense D435) у TSDF-об'єм через `ScalableTSDFVolume`, видобуток поверхні методом Marching Cubes.

```bash
python main.py tsdf --mode demo
```

**Результат:** `outputs/nerf_tsdf/demo_cloud.ply` (2 167 635 точок), `outputs/nerf_tsdf/demo_screenshot.png`.  
**Час виконання:** ~3 сек.

---

## Порівняльний аналіз (усі методи разом)

```bash
python main.py compare
```

Генерує `outputs/metrics/comparison.csv` та `outputs/metrics/comparison_chart.png`.  
Не потребує реальних даних — можна запускати першим для перевірки середовища.

---

## Зведені результати

| Метод | Кількість точок | Час (сек) | Вхідні дані |
|-------|----------------|-----------|-------------|
| SfM + PMVS | 20 797 | 162 | 56 фото |
| SfM + PatchMatch MVS | 7 554 700 | 36 | 54 фото + poses.json |
| Stereo SGM | 9 463 504 | 11 | 2 фото (стерео-пара) |
| NeRF (TinyNeRF demo) | демо | < 1 | синт. промені |
| Open3D TSDF | 2 167 635 | ~3 | 20 синт. RGB-D кадрів |

---

## Структура проєкту

```
coursework/
├── main.py                    # Єдина точка входу (CLI)
├── requirements.txt
├── configs/
│   ├── sfm.yaml
│   ├── stereo.yaml
│   └── nerf.yaml
├── src/
│   ├── sfm/                   # features.py, geometry.py, reconstruction.py
│   ├── stereo/                # sgm.py
│   ├── nerf/                  # tiny_nerf.py
│   ├── fusion/                # tsdf.py
│   ├── evaluation/            # metrics.py
│   └── utils/                 # io.py, visualization.py
├── scripts/
│   ├── run_sfm.py
│   ├── run_patchmatch.py      # потребує outputs/sfm/poses.json
│   ├── run_stereo.py
│   ├── run_nerf_tsdf.py
│   └── compare_methods.py
├── data/
│   └── raw/
│       └── images/            # вхідні фото (не в репозиторії)
├── outputs/                   # результати (не в репозиторії)
└── tests/
    └── test_basic.py
```

---

## Тести

```bash
python -m pytest tests/ -v
```

---

## Допомога

```bash
python main.py --help
```
