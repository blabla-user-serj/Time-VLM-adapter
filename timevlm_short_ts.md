# TimeVLM для коротких временных рядов (до 25 точек отсчета)

Адаптированная реализация TimeVLM для работы с короткими временными рядами (до 25 точек отсчета).

## Структура проекта

```
TimeVLM-ShortTS/
├── main.py                 # Основной скрипт для обучения и предсказания
├── model.py               # Основная архитектура модели
├── components/
│   ├── ral.py            # Retrieval-Augmented Learner
│   ├── val.py            # Vision-Augmented Learner
│   ├── tal.py            # Text-Augmented Learner
│   └── fusion.py         # Multimodal fusion
├── data_loader.py        # Загрузчик данных для коротких ВР
├── utils.py              # Вспомогательные функции
├── config.yaml           # Конфигурация
└── requirements.txt      # Зависимости
```

## Ключевые адаптации для коротких ВР

### 1. **Динамическая обработка длины последовательности**
- Функция автоматически определяет рациональный размер патчей
- Для ВР < 25: patch_len = 2-5, stride = 1-2
- Для ВР 25-50: patch_len = 4-8, stride = 2-3
- Для ВР > 50: patch_len = 8-16, stride = 4-8

### 2. **Адаптивный размер изображения**
- Вместо фиксированного размера 64x64, используется адаптивный:
- Для коротких ВР: 32x32 или 48x48
- Для средних ВР: 56x56
- Для длинных ВР: 64x64 или выше

### 3. **Оптимизированные гиперпараметры**
- Меньше слоев энкодера (e_layers = 1-2)
- Меньше слоев декодера (d_layers = 1)
- Уменьшенная размерность модели (d_model = 64-128)
- Повышенный dropout для предотвращения переобучения

### 4. **Специальная обработка короткого контекста**
- Условная нормализация в зависимости от длины ВР
- Адаптивная периодичность для кодирования
- Интеллектуальное создание текстовых описаний для коротких ВР

## Установка

```bash
# Создать виртуальное окружение
python -m venv venv
source venv/bin/activate  # На Windows: venv\\Scripts\\activate

# Установить зависимости
pip install -r requirements.txt
```

## Использование

### Базовый пример

```python
from model import TimeVLMShortTS
import torch
import numpy as np

# Создать модель
model = TimeVLMShortTS(
    seq_len=15,          # Длина входной последовательности
    pred_len=5,          # Длина прогноза
    d_model=64,          # Размерность модели
    vlm_type='vilt',     # Тип VLM
    device='cuda'
)

# Подготовить данные
x_train = np.random.randn(100, 15, 1)  # 100 образцов, 15 временных шагов, 1 переменная
y_train = np.random.randn(100, 5, 1)   # 100 образцов, 5 шагов предсказания, 1 переменная

# Обучить модель
model.fit(x_train, y_train, epochs=50, batch_size=16)

# Получить предсказания
x_test = np.random.randn(10, 15, 1)
predictions = model.predict(x_test)
print(f"Форма предсказаний: {predictions.shape}")  # (10, 5, 1)
```

### Пример с загрузкой собственных данных

```python
import pandas as pd
from model import TimeVLMShortTS
from data_loader import ShortTSDataLoader

# Загрузить временной ряд
df = pd.read_csv('your_data.csv')
values = df[['value']].values  # Форма: (N, 1)

# Создать загрузчик данных
data_loader = ShortTSDataLoader(
    data=values,
    seq_len=15,
    pred_len=5,
    val_split=0.2
)

# Создать и обучить модель
model = TimeVLMShortTS(
    seq_len=15,
    pred_len=5,
    d_model=128,
    vlm_type='vilt'
)

# Обучение
history = model.fit(
    data_loader.X_train,
    data_loader.y_train,
    epochs=100,
    batch_size=8,
    validation_data=(data_loader.X_val, data_loader.y_val)
)

# Предсказание
predictions = model.predict(data_loader.X_test)
```

### Работа с разными длинами ВР

```python
from model import TimeVLMShortTS

# Для очень коротких ВР (до 10 точек)
model_very_short = TimeVLMShortTS(
    seq_len=8,
    pred_len=2,
    d_model=64,
    image_size=32,
    dropout=0.3,
    auto_adapt=True
)

# Для средних ВР (15-25 точек)
model_short = TimeVLMShortTS(
    seq_len=20,
    pred_len=5,
    d_model=128,
    image_size=48,
    dropout=0.2,
    auto_adapt=True
)

# Для более длинных ВР (до 50 точек)
model_medium = TimeVLMShortTS(
    seq_len=40,
    pred_len=10,
    d_model=256,
    image_size=64,
    dropout=0.1,
    auto_adapt=True
)
```

## Архитектура модели

### Retrieval-Augmented Learner (RAL)
- Разделение на адаптивные патчи
- Иерархическая система памяти (локальная и глобальная)
- Multi-head self-attention для взаимодействия с памятью
- Адаптивная длина патчей в зависимости от входной последовательности

### Vision-Augmented Learner (VAL)
- FFT-кодирование для частотного анализа
- Адаптивное кодирование периодичности
- Multi-scale convolution для многоуровневого анализа
- Динамическая интерполяция и нормализация изображения

### Text-Augmented Learner (TAL)
- Автоматическое извлечение статистики ВР
- Формирование текстовых описаний
- Поддержка предопределенных описаний для специфических доменов
- Адаптивная генерация промптов для коротких ВР

### Multimodal Fusion Network
- Cross-modal multi-head attention
- Gated fusion mechanism
- Адаптивное взвешивание модальностей

## Параметры конфигурации

```yaml
# Параметры данных
seq_len: 15              # Длина входной последовательности
pred_len: 5             # Длина прогноза
n_vars: 1               # Количество переменных

# Параметры модели
d_model: 128            # Размерность модели (меньше для коротких ВР)
e_layers: 2             # Слои энкодера (уменьшено для коротких ВР)
d_layers: 1             # Слои декодера
n_heads: 8              # Количество голов внимания

# Параметры VAL
image_size: 48          # Размер изображения (адаптивный)
channels: 3             # Каналы изображения (RGB)

# Параметры обучения
learning_rate: 0.001
batch_size: 8           # Меньше для коротких ВР
dropout: 0.2
epochs: 100

# VLM параметры
vlm_type: 'vilt'        # vilt, clip, blip-2
freeze_vlm: true        # Замораживать VLM веса
finetune_vlm: false     # Дообучать VLM

# Адаптация для коротких ВР
auto_adapt: true        # Автоматическая адаптация гиперпараметров
patch_len: null         # null = автоматический расчет
stride: null            # null = автоматический расчет
periodicity: null       # null = автоматический расчет
norm_const: 0.4         # Константа нормализации
```

## Особенности для коротких временных рядов

### 1. Адаптивная разбивка на патчи
```python
def calculate_patch_params(seq_len):
    if seq_len <= 10:
        return patch_len=2, stride=1
    elif seq_len <= 20:
        return patch_len=3, stride=1
    elif seq_len <= 50:
        return patch_len=5, stride=2
    else:
        return patch_len=8, stride=4
```

### 2. Условное кодирование периодичности
- Для коротких ВР используются более гибкие параметры периодичности
- Автоматическое определение основной частоты
- Обработка случаев без явной периодичности

### 3. Оптимизированная текстовая генерация
- Использование более простых текстовых описаний для коротких ВР
- Усиление статистических метрик
- Интеллектуальное определение тренда

### 4. Предотвращение переобучения
- Динамическое увеличение dropout для коротких ВР
- Ранняя остановка (early stopping)
- Регуляризация L2

## Примеры использования

### Пример 1: Прогноз электропотребления

```python
import numpy as np
from model import TimeVLMShortTS
from data_loader import ShortTSDataLoader

# Данные: 24 часа электропотребления (15-минутные интервалы)
# Форма: (96, 1) - 96 точек за день
electricity_data = np.random.randn(1000, 96, 1)

# Создать модель для предсказания следующих 12 часов (48 точек)
model = TimeVLMShortTS(
    seq_len=96,    # История за день
    pred_len=48,   # Прогноз на 12 часов
    d_model=256,
    auto_adapt=True
)

# Обучить
model.fit(electricity_data[:800], electricity_data[:800, 48:, :], 
          epochs=100, batch_size=16)

# Предсказать
predictions = model.predict(electricity_data[800:])
```

### Пример 2: Финансовое прогнозирование

```python
# Данные: цены акций за последние 20 дней
stock_prices = np.random.randn(500, 20, 1)

model = TimeVLMShortTS(
    seq_len=20,
    pred_len=5,    # Прогноз на 5 дней
    d_model=128,
    dropout=0.3    # Повышенный dropout для финансовых данных
)

predictions = model.fit_and_predict(
    stock_prices,
    test_split=0.2,
    epochs=50
)
```

### Пример 3: Биомедицинские сигналы

```python
# Данные: биосигналы (ЭКГ, ЭЭГ) с 25 точками отсчета
biomedical_signals = np.random.randn(1000, 25, 4)  # 4 канала

model = TimeVLMShortTS(
    seq_len=25,
    pred_len=5,
    d_model=64,     # Меньше параметров для малого датасета
    n_vars=4,       # 4 переменные
    auto_adapt=True
)

model.fit(biomedical_signals, epochs=100, batch_size=8)
predictions = model.predict(biomedical_signals[-100:])
```

## Рекомендации по использованию

1. **Для очень коротких ВР (< 10 точек)**:
   - Используйте `d_model=64` или меньше
   - Установите `dropout >= 0.3`
   - Рассмотрите использование `finetune_vlm=True` для обучения VLM

2. **Для средних коротких ВР (10-25 точек)**:
   - `d_model=128` - хороший компромисс
   - `dropout=0.2` - стандартный уровень
   - `auto_adapt=True` - для автоматической оптимизации

3. **Для больших датасетов**:
   - Увеличьте `batch_size` до 32-64
   - Уменьшите `learning_rate` вдвое
   - Используйте `finetune_vlm=True` для лучшей производительности

4. **Для малых датасетов**:
   - Используйте меньший `d_model`
   - Увеличьте `dropout`
   - Используйте `early_stopping` для предотвращения переобучения

## Тестирование

```bash
# Запустить тесты
python -m pytest tests/

# Запустить специфический тест
python -m pytest tests/test_short_ts.py -v

# С покрытием кода
python -m pytest tests/ --cov=model
```

## Лицензия

Адаптированная версия TimeVLM с сохранением оригинальной лицензии.

## Ссылки

- Оригинальный репозиторий: https://github.com/CityMind-Lab/ICML25-TimeVLM
- Научная статья: https://arxiv.org/pdf/2502.04395.pdf
- ICML 2025: https://icml.cc/
