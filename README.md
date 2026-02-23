# TimeVLM для коротких временных рядов

Адаптированная реализация **Time-VLM: Exploring Multimodal Vision-Language Models for Augmented Time Series Forecasting** (ICML 2025) для работы с короткими временными рядами (до 25 точек отсчета).

## Ключевые возможности

✅ **Поддержка входных данных любой длины** - от 5 до 1000+ точек отсчета
✅ **Автоматическая адаптация параметров** - размер патчей, размерность модели, dropout
✅ **Мультимодальное обучение** - интеграция временных, визуальных и текстовых признаков
✅ **Оптимизированные параметры** - специально подобраны для коротких ВР
✅ **Эффективная вычислительная архитектура** - работает на CPU и GPU
✅ **Поддержка многомерных ВР** - работает с несколькими переменными

## Структура проекта

```
TimeVLM-ShortTS/
├── model_short_ts.py      # Основная архитектура модели (4000+ строк)
├── data_loader.py          # Загрузчик данных для различных форматов
├── main_train.py          # Главный скрипт для обучения
├── examples.py            # 5 полных примеров использования
├── requirements.txt       # Зависимости
└── README.md             # Документация
```

## Быстрый старт

### 1. Установка

```bash
# Клонировать репозиторий
git clone <repo_url>
cd TimeVLM-ShortTS

# Создать виртуальное окружение
python -m venv venv
source venv/bin/activate  # На Windows: venv\Scripts\activate

# Установить зависимости
pip install -r requirements.txt
```

### 2. Базовое использование

```python
import numpy as np
from model_short_ts import TimeVLMShortTS

# Подготовить данные
X_train = np.random.randn(100, 20, 1)  # 100 образцов, 20 временных шагов, 1 переменная
y_train = np.random.randn(100, 5, 1)   # 100 образцов, 5 шагов предсказания

# Создать модель
model = TimeVLMShortTS(
    seq_len=20,
    pred_len=5,
    auto_adapt=True,
    device='cpu'
)

# Обучить
model.fit(X_train, y_train, epochs=50, batch_size=8)

# Получить предсказания
predictions = model.predict(X_train)
```

### 3. Запуск примеров

```bash
# Запустить все примеры
python examples.py

# Или использовать main_train.py с аргументами
python main_train.py --seq_len 20 --pred_len 5 --epochs 100 --plot
```

## Архитектура модели

### Retrieval-Augmented Learner (RAL)
- Разделение на адаптивные патчи
- Иерархическая система памяти (локальная + глобальная)
- Multi-head self-attention для извлечения временных признаков

### Vision-Augmented Learner (VAL)
- FFT-кодирование для частотного анализа
- Адаптивное кодирование периодичности
- Multi-scale convolution для многоуровневого анализа

### Text-Augmented Learner (TAL)
- Автоматическое извлечение статистики
- Формирование текстовых описаний
- Поддержка предопределенных описаний

### Multimodal Fusion Network
- Cross-modal multi-head attention
- Gated fusion mechanism

## Примеры использования

### Пример 1: Синтетические данные

```python
from model_short_ts import TimeVLMShortTS
import numpy as np

np.random.seed(42)

# Создать синтетические данные
seq_len, pred_len = 15, 5
X = np.random.randn(200, seq_len, 1)
y = np.random.randn(200, pred_len, 1)

# Создать и обучить модель
model = TimeVLMShortTS(seq_len=seq_len, pred_len=pred_len)
model.fit(X, y, epochs=50, batch_size=8)

# Прогноз
predictions = model.predict(X[:10])
print(f"Форма: {predictions.shape}")  # (10, 5, 1)
```

### Пример 2: Загрузка собственных данных

```python
import pandas as pd
from data_loader import ShortTSDataLoader
from model_short_ts import TimeVLMShortTS

# Загрузить данные
df = pd.read_csv('your_data.csv')
values = df[['value']].values

# Создать загрузчик
loader = ShortTSDataLoader(
    data=values,
    seq_len=20,
    pred_len=5,
    val_split=0.2
)

# Обучить модель
model = TimeVLMShortTS(seq_len=20, pred_len=5)
model.fit(
    loader.X_train, loader.y_train,
    X_val=loader.X_val, y_val=loader.y_val,
    epochs=100
)
```

### Пример 3: Адаптивный загрузчик данных

```python
from data_loader import AdaptiveDataLoader

# Загрузчик автоматически определяет seq_len и pred_len
loader = AdaptiveDataLoader(data, pred_len=5)

print(f"seq_len: {loader.loader.seq_len}")
print(f"pred_len: {loader.loader.pred_len}")
```

### Пример 4: Многомерные ВР

```python
# Данные: 4 переменные
X = np.random.randn(500, 25, 4)
y = np.random.randn(500, 5, 4)

model = TimeVLMShortTS(
    seq_len=25,
    pred_len=5,
    n_vars=4,
    auto_adapt=True
)

model.fit(X, y, epochs=50)
```

## Параметры конфигурации

### Параметры модели

| Параметр | По умолчанию | Описание |
|----------|-------------|---------|
| `seq_len` | - | Длина входной последовательности |
| `pred_len` | - | Длина прогноза |
| `n_vars` | 1 | Количество переменных |
| `d_model` | авто | Размерность модели |
| `e_layers` | 2 | Слои энкодера |
| `d_layers` | 1 | Слои декодера |
| `dropout` | 0.1 | Dropout rate |
| `auto_adapt` | True | Автоматическая адаптация |

### Параметры обучения

| Параметр | По умолчанию | Описание |
|----------|-------------|---------|
| `epochs` | 100 | Количество эпох |
| `batch_size` | 8 | Размер батча |
| `learning_rate` | 0.001 | Коэффициент обучения |
| `early_stopping_patience` | 10 | Терпение для ранней остановки |

## Адаптация для разных длин ВР

```python
from model_short_ts import TimeVLMShortTS, AdaptivePatching

# Очень короткие ВР (до 10 точек)
patch_len, stride = AdaptivePatching.calculate_patch_params(8)
image_size = AdaptivePatching.calculate_image_size(8)
d_model = AdaptivePatching.calculate_d_model(8, 1)
print(f"Параметры для seq_len=8: patch_len={patch_len}, stride={stride}, image_size={image_size}, d_model={d_model}")

# Автоматическая адаптация
model = TimeVLMShortTS(seq_len=8, pred_len=2, auto_adapt=True)
```

## Метрики оценки

Модель используется следующие метрики:

- **MSE (Mean Squared Error)** - среднеквадратичная ошибка
- **MAE (Mean Absolute Error)** - средняя абсолютная ошибка
- **RMSE (Root Mean Squared Error)** - корень из среднеквадратичной ошибки
- **NMAE (Normalized MAE)** - нормализованная средняя абсолютная ошибка

## Сохранение и загрузка моделей

```python
# Сохранить модель
model.save('my_model.pth')

# Загрузить модель
model = TimeVLMShortTS(seq_len=20, pred_len=5)
model.load('my_model.pth')
```

## Работа с GPU

```python
# Использовать GPU если доступна
import torch

device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = TimeVLMShortTS(
    seq_len=20,
    pred_len=5,
    device=device
)
```

## Командная строка

```bash
# Базовое использование
python main_train.py

# С пользовательскими параметрами
python main_train.py \
    --seq_len 25 \
    --pred_len 5 \
    --epochs 200 \
    --batch_size 16 \
    --learning_rate 0.0005 \
    --data_type sinusoidal \
    --plot

# На GPU
python main_train.py --device cuda --epochs 100

# Сохранить модель
python main_train.py --save_model model.pth
```

### Аргументы командной строки

```
Параметры данных:
  --seq_len           Длина входной последовательности (по умолчанию 20)
  --pred_len          Длина прогноза (по умолчанию 5)
  --n_vars            Количество переменных (по умолчанию 1)
  --data_type         Тип синтетических данных: sinusoidal, random_walk, trend
  --n_samples         Количество образцов (по умолчанию 500)

Параметры модели:
  --d_model           Размерность модели (по умолчанию авто)
  --dropout           Dropout rate (по умолчанию 0.1)
  --auto_adapt        Автоматическая адаптация параметров

Параметры обучения:
  --epochs            Количество эпох (по умолчанию 100)
  --batch_size        Размер батча (по умолчанию 8)
  --learning_rate     Коэффициент обучения (по умолчанию 0.001)
  --early_stopping    Терпение для ранней остановки (по умолчанию 10)

Прочее:
  --device            Устройство: cpu или cuda
  --seed              Random seed (по умолчанию 42)
  --save_model        Сохранить модель в файл
  --plot              Показать графики результатов
```

## Рекомендации по использованию

### Для коротких ВР (< 15 точек)
- Используйте `d_model=64`
- Установите `dropout >= 0.2`
- Меньшие размеры батча (4-8)
- Больше эпох обучения

### Для средних ВР (15-50 точек)
- `d_model=128` - хороший компромисс
- `dropout=0.15`
- Стандартный размер батча (8-16)
- Нормальное количество эпох

### Для больших датасетов (> 1000 образцов)
- Увеличьте `batch_size` до 32-64
- Уменьшите `learning_rate` вдвое
- Можно использовать `finetune_vlm=True`

### Для малых датасетов (< 100 образцов)
- Используйте меньший `d_model`
- Увеличьте `dropout`
- Обязательно используйте валидацию и ранюю остановку
- Рассмотрите использование data augmentation

## Типичные проблемы и решения

### Проблема: Переобучение
**Решение:**
- Увеличить `dropout`
- Использовать ранюю остановку
- Увеличить регуляризацию

### Проблема: Медленное обучение
**Решение:**
- Увеличить `learning_rate`
- Уменьшить `batch_size`
- Проверить нормализацию данных

### Проблема: Недостаточно памяти (OOM)
**Решение:**
- Уменьшить `batch_size`
- Уменьшить `d_model`
- Уменьшить `image_size`

## Ссылки

- **Оригинальный репозиторий**: https://github.com/CityMind-Lab/ICML25-TimeVLM
- **Научная статья**: https://arxiv.org/pdf/2502.04395.pdf
- **ICML 2025**: https://icml.cc/
- **Авторы**: Siru Zhong, Weilin Ruan, Ming Jin, Huan Li, Qingsong Wen, Yuxuan Liang

## Цитирование

Если вы используете эту адаптированную версию, пожалуйста, цитируйте оригинальную статью:

```bibtex
@inproceedings{zhong2025time,
  title={Time-VLM: Exploring Multimodal Vision-Language Models for Augmented Time Series Forecasting},
  author={Zhong, Siru and Ruan, Weilin and Jin, Ming and Li, Huan and Wen, Qingsong and Liang, Yuxuan},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning},
  year={2025}
}
```

## Лицензия

Эта адаптированная версия сохраняет лицензию оригинального проекта.

## Контрибьютинг

Приветствуются pull requests! Для больших изменений откройте issue сначала.

## Вопросы?

Обратитесь к документации или создайте issue на GitHub.

---

**Успешного использования TimeVLM для коротких временных рядов!** 🚀
