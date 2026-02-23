#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Примеры использования TimeVLM для коротких временных рядов
"""

import numpy as np
import torch
from model_short_ts import TimeVLMShortTS
from data_loader import ShortTSDataLoader, AdaptiveDataLoader


# ============================================================================
# ПРИМЕР 1: Базовый пример с синтетическими данными
# ============================================================================

def example_1_basic():
    """Базовый пример с синтетическими данными"""
    print("=" * 80)
    print("ПРИМЕР 1: Базовый пример с синтетическими данными")
    print("=" * 80)
    
    # Генерировать синтетические данные
    np.random.seed(42)
    n_samples = 100
    seq_len = 20
    pred_len = 5
    
    # Создать ВР: синусоида + тренд + шум
    t = np.arange(n_samples + seq_len + pred_len)
    X = np.sin(2 * np.pi * t / 30) + 0.01 * t + np.random.randn(len(t)) * 0.2
    X = X.reshape(-1, 1)  # Форма: (N, 1)
    
    # Создать загрузчик данных
    data_loader = ShortTSDataLoader(
        data=X,
        seq_len=seq_len,
        pred_len=pred_len,
        val_split=0.2,
        test_split=0.1,
        normalize=True
    )
    
    # Создать модель
    model = TimeVLMShortTS(
        seq_len=seq_len,
        pred_len=pred_len,
        n_vars=1,
        auto_adapt=True,
        device='cpu'
    )
    
    print(f"Параметры модели:")
    print(f"  - d_model: {model.d_model}")
    print(f"  - image_size: {model.image_size}")
    print(f"  - dropout: {model.dropout}")
    
    # Обучить модель
    print("\nОбучение модели...")
    history = model.fit(
        data_loader.X_train,
        data_loader.y_train,
        X_val=data_loader.X_val,
        y_val=data_loader.y_val,
        epochs=50,
        batch_size=8,
        learning_rate=0.001,
        early_stopping_patience=10
    )
    
    # Получить предсказания
    print("\nПолучение предсказаний...")
    predictions = model.predict(data_loader.X_test)
    
    # Вычислить ошибку
    mse = np.mean((data_loader.y_test - predictions) ** 2)
    mae = np.mean(np.abs(data_loader.y_test - predictions))
    
    print(f"\nРезультаты:")
    print(f"  - MSE: {mse:.6f}")
    print(f"  - MAE: {mae:.6f}")
    print(f"  - Форма предсказаний: {predictions.shape}")
    print(f"  - Пример предсказания: {predictions[0].flatten()}\n")


# ============================================================================
# ПРИМЕР 2: Работа с разными длинами последовательностей
# ============================================================================

def example_2_variable_lengths():
    """Работа с разными длинами последовательностей"""
    print("=" * 80)
    print("ПРИМЕР 2: Работа с разными длинами последовательностей")
    print("=" * 80)
    
    np.random.seed(42)
    
    # Параметры для тестирования
    configs = [
        {'seq_len': 5, 'pred_len': 2, 'name': 'Очень короткие'},
        {'seq_len': 15, 'pred_len': 5, 'name': 'Короткие'},
        {'seq_len': 25, 'pred_len': 5, 'name': 'Средние'},
        {'seq_len': 50, 'pred_len': 10, 'name': 'Длинные'},
    ]
    
    for config in configs:
        seq_len = config['seq_len']
        pred_len = config['pred_len']
        name = config['name']
        
        print(f"\n{name} ВР (seq_len={seq_len}, pred_len={pred_len}):")
        
        # Генерировать данные
        X = np.random.randn(200, seq_len, 1)
        y = np.random.randn(200, pred_len, 1)
        
        # Создать модель
        model = TimeVLMShortTS(
            seq_len=seq_len,
            pred_len=pred_len,
            n_vars=1,
            auto_adapt=True,
            device='cpu'
        )
        
        print(f"  - d_model: {model.d_model}")
        print(f"  - image_size: {model.image_size}")
        print(f"  - patch_len: {model.ral.patch_len}")
        print(f"  - stride: {model.ral.stride}")
        
        # Быстрое обучение для демонстрации
        model.fit(X, y, epochs=5, batch_size=16, verbose=False)
        
        predictions = model.predict(X[:10])
        mse = np.mean((y[:10] - predictions) ** 2)
        print(f"  - MSE на тестовом наборе: {mse:.6f}\n")


# ============================================================================
# ПРИМЕР 3: Использование адаптивного загрузчика данных
# ============================================================================

def example_3_adaptive_loader():
    """Использование адаптивного загрузчика данных"""
    print("=" * 80)
    print("ПРИМЕР 3: Использование адаптивного загрузчика данных")
    print("=" * 80)
    
    np.random.seed(42)
    
    # Генерировать ВР
    t = np.arange(300)
    trend = t / 50
    seasonal = 5 * np.sin(2 * np.pi * t / 30)
    noise = np.random.randn(len(t)) * 0.5
    ts_data = trend + seasonal + noise
    
    # Использовать адаптивный загрузчик
    print("Использование адаптивного загрузчика...")
    adaptive_loader = AdaptiveDataLoader(
        data=ts_data,
        pred_len=None,  # Автоматически определится
        normalize=True,
        random_state=42
    )
    
    print(f"Автоматически определены параметры:")
    print(f"  - seq_len: {adaptive_loader.loader.seq_len}")
    print(f"  - pred_len: {adaptive_loader.loader.pred_len}")
    print(f"  - n_samples: {len(adaptive_loader.X_train)}")
    
    # Создать и обучить модель
    model = TimeVLMShortTS(
        seq_len=adaptive_loader.loader.seq_len,
        pred_len=adaptive_loader.loader.pred_len,
        n_vars=1,
        auto_adapt=True,
        device='cpu'
    )
    
    print(f"\nОбучение модели...")
    model.fit(
        adaptive_loader.X_train,
        adaptive_loader.y_train,
        epochs=30,
        batch_size=8,
        verbose=False
    )
    
    predictions = model.predict(adaptive_loader.X_test)
    mse = np.mean((adaptive_loader.y_test - predictions) ** 2)
    print(f"MSE на тестовом наборе: {mse:.6f}\n")


# ============================================================================
# ПРИМЕР 4: Многомерные временные ряды
# ============================================================================

def example_4_multivariate():
    \"\"\"Работа с многомерными ВР\"\"\"
    print(\"=\" * 80)
    print(\"ПРИМЕР 4: Многомерные временные ряды\")
    print(\"=\" * 80)
    
    np.random.seed(42)
    
    # Многомерные данные: 4 переменные
    n_samples = 500
    seq_len = 20
    pred_len = 5
    n_vars = 4
    
    # Генерировать данные
    X_data = np.random.randn(n_samples + seq_len + pred_len, n_vars)
    
    # Создать загрузчик данных
    data_loader = ShortTSDataLoader(
        data=X_data,
        seq_len=seq_len,
        pred_len=pred_len,
        normalize=True
    )
    
    # Создать модель для многомерных ВР
    model = TimeVLMShortTS(
        seq_len=seq_len,
        pred_len=pred_len,
        n_vars=n_vars,
        auto_adapt=True,
        device='cpu'
    )
    
    print(f\"Параметры многомерной модели:\")
    print(f\"  - n_vars: {n_vars}\")
    print(f\"  - d_model: {model.d_model}\")
    print(f\"  - Форма входа: {data_loader.X_train.shape}\")
    
    # Обучить модель
    print(f\"\\nОбучение модели для {n_vars} переменных...\")
    model.fit(
        data_loader.X_train,
        data_loader.y_train,
        epochs=20,
        batch_size=16,
        verbose=False
    )
    
    predictions = model.predict(data_loader.X_test)
    
    print(f\"Результаты:\")
    print(f\"  - Форма предсказаний: {predictions.shape}\")
    
    # Ошибки по переменным
    for i in range(n_vars):
        mse_i = np.mean((data_loader.y_test[:, :, i] - predictions[:, :, i]) ** 2)
        print(f\"  - MSE переменной {i}: {mse_i:.6f}\\n\")


# ============================================================================
# ПРИМЕР 5: Сохранение и загрузка модели
# ============================================================================

def example_5_save_load():
    \"\"\"Сохранение и загрузка модели\"\"\"
    print(\"=\" * 80)
    print(\"ПРИМЕР 5: Сохранение и загрузка модели\")
    print(\"=\" * 80)
    
    np.random.seed(42)
    
    seq_len = 20
    pred_len = 5
    
    # Генерировать данные
    X_train = np.random.randn(100, seq_len, 1)
    y_train = np.random.randn(100, pred_len, 1)
    X_test = np.random.randn(20, seq_len, 1)
    
    # Создать и обучить первую модель
    print(\"Создание первой модели и обучение...\")
    model1 = TimeVLMShortTS(
        seq_len=seq_len,
        pred_len=pred_len,
        auto_adapt=True,
        device='cpu'
    )
    
    model1.fit(X_train, y_train, epochs=10, batch_size=16, verbose=False)
    predictions1 = model1.predict(X_test)
    
    # Сохранить модель
    model_path = 'timevlm_model.pth'
    print(f\"Сохранение модели в {model_path}...\")
    model1.save(model_path)
    
    # Загрузить модель
    print(f\"Загрузка модели из {model_path}...\")
    model2 = TimeVLMShortTS(
        seq_len=seq_len,
        pred_len=pred_len,
        auto_adapt=True,
        device='cpu'
    )
    model2.load(model_path)
    
    # Проверить, что предсказания совпадают
    predictions2 = model2.predict(X_test)
    
    difference = np.abs(predictions1 - predictions2).max()
    print(f\"Максимальная разница между предсказаниями: {difference:.2e}\")
    print(f\"Модели совпадают: {difference < 1e-6}\")
    
    # Удалить сохраненный файл
    import os
    os.remove(model_path)
    print(f\"Файл {model_path} удален\\n\")


# ============================================================================
# Главная функция
# ============================================================================

def main():
    \"\"\"Запустить все примеры\"\"\"
    print(\"\\n\")
    print(\"#\" * 80)
    print(\"#\" + \" \" * 78 + \"#\")
    print(\"#\" + \"TimeVLM для коротких временных рядов - Примеры использования\".center(78) + \"#\")
    print(\"#\" + \" \" * 78 + \"#\")
    print(\"#\" * 80)
    print(\"\\n\")
    
    # Запустить примеры
    example_1_basic()
    example_2_variable_lengths()
    example_3_adaptive_loader()
    example_4_multivariate()
    example_5_save_load()
    
    print(\"=\" * 80)
    print(\"Все примеры выполнены успешно!\")
    print(\"=\" * 80)


if __name__ == \"__main__\":
    main()
