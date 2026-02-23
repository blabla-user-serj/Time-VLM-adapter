#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Data Loader для коротких временных рядов
Поддерживает различные форматы входных данных
"""

import numpy as np
import torch
from typing import Optional, Tuple, Union
from sklearn.preprocessing import StandardScaler, MinMaxScaler


class ShortTSDataLoader:
    """Загрузчик данных для коротких ВР с поддержкой различных форматов"""
    
    def __init__(
        self,
        data: np.ndarray,
        seq_len: int,
        pred_len: int,
        val_split: float = 0.2,
        test_split: float = 0.1,
        scaler_type: str = 'standard',
        normalize: bool = True,
        shuffle: bool = True,
        random_state: Optional[int] = None
    ):
        """
        Args:
            data: Входные данные формы (N, n_vars) или (N, 1)
            seq_len: Длина входной последовательности
            pred_len: Длина предсказания
            val_split: Доля валидационных данных
            test_split: Доля тестовых данных
            scaler_type: Тип нормализации ('standard' или 'minmax')
            normalize: Применять ли нормализацию
            shuffle: Перемешивать ли данные
            random_state: Seed для воспроизводимости
        """
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.normalize = normalize
        self.random_state = random_state
        
        if random_state is not None:
            np.random.seed(random_state)
        
        # Проверить входные данные
        if len(data.shape) == 1:
            data = data.reshape(-1, 1)
        
        self.n_vars = data.shape[1]
        
        # Нормализация
        if normalize:
            if scaler_type == 'standard':
                self.scaler = StandardScaler()
            else:
                self.scaler = MinMaxScaler()
            
            self.data = self.scaler.fit_transform(data)
        else:
            self.scaler = None
            self.data = data
        
        # Создать последовательности
        self.X, self.y = self._create_sequences(self.data)
        
        # Перемешивание
        if shuffle:
            idx = np.random.permutation(len(self.X))
            self.X = self.X[idx]
            self.y = self.y[idx]
        
        # Разделение
        n_total = len(self.X)
        n_test = int(n_total * test_split)
        n_val = int(n_total * val_split)
        n_train = n_total - n_test - n_val
        
        self.X_train = self.X[:n_train]
        self.y_train = self.y[:n_train]
        
        self.X_val = self.X[n_train:n_train+n_val]
        self.y_val = self.y[n_train:n_train+n_val]
        
        self.X_test = self.X[n_train+n_val:]
        self.y_test = self.y[n_train+n_val:]
    
    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Создать последовательности из временного ряда"""
        X, y = [], []
        
        for i in range(len(data) - self.seq_len - self.pred_len + 1):
            X.append(data[i:i+self.seq_len])
            y.append(data[i+self.seq_len:i+self.seq_len+self.pred_len])
        
        return np.array(X), np.array(y)
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """Обратная трансформация нормализованных данных"""
        if self.scaler is None:
            return data
        
        # Восстановить исходный масштаб
        if len(data.shape) == 3:  # (batch, pred_len, n_vars)
            batch_size, pred_len, n_vars = data.shape
            data_2d = data.reshape(-1, n_vars)
            data_restored = self.scaler.inverse_transform(data_2d)
            return data_restored.reshape(batch_size, pred_len, n_vars)
        else:
            return self.scaler.inverse_transform(data)
    
    def get_train_loader(self, batch_size: int = 8, shuffle: bool = True):
        """Получить DataLoader для обучения"""
        return self._get_loader(self.X_train, self.y_train, batch_size, shuffle)
    
    def get_val_loader(self, batch_size: int = 8):
        """Получить DataLoader для валидации"""
        return self._get_loader(self.X_val, self.y_val, batch_size, shuffle=False)
    
    def get_test_loader(self, batch_size: int = 8):
        """Получить DataLoader для тестирования"""
        return self._get_loader(self.X_test, self.y_test, batch_size, shuffle=False)
    
    @staticmethod
    def _get_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool):
        """Создать DataLoader"""
        X_tensor = torch.from_numpy(X).float()
        y_tensor = torch.from_numpy(y).float()
        
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        return torch.utils.data.DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle
        )


class AdaptiveDataLoader:
    """Адаптивный загрузчик данных, автоматически определяющий параметры"""
    
    def __init__(
        self,
        data: np.ndarray,
        pred_len: Optional[int] = None,
        seq_len_ratio: float = 0.7,
        **kwargs
    ):
        """
        Args:
            data: Входные данные
            pred_len: Длина предсказания (если None, рассчитывается автоматически)
            seq_len_ratio: Доля seq_len от размера данных
            **kwargs: Дополнительные аргументы для ShortTSDataLoader
        """
        
        if len(data.shape) == 1:
            data = data.reshape(-1, 1)
        
        n_samples = data.shape[0]
        
        # Автоматически определить seq_len
        seq_len = max(5, int(n_samples * seq_len_ratio / 10) * 10)
        
        # Автоматически определить pred_len
        if pred_len is None:
            pred_len = max(1, seq_len // 4)
        
        # Убедиться, что хватает данных
        if n_samples < seq_len + pred_len + 10:
            raise ValueError(
                f"Недостаточно данных. Требуется минимум {seq_len + pred_len + 10} "
                f"точек, получено {n_samples}"
            )
        
        self.loader = ShortTSDataLoader(
            data=data,
            seq_len=seq_len,
            pred_len=pred_len,
            **kwargs
        )
    
    def __getattr__(self, name):
        """Делегировать методы базовому загрузчику"""
        return getattr(self.loader, name)


# Пример использования
if __name__ == "__main__":
    # Создать синтетические данные
    np.random.seed(42)
    
    # Синтетический временной ряд
    n_samples = 500
    trend = np.linspace(0, 10, n_samples)
    seasonal = 5 * np.sin(2 * np.pi * np.arange(n_samples) / 50)
    noise = np.random.randn(n_samples) * 0.5
    ts_data = trend + seasonal + noise
    
    print("Создание загрузчика данных...")
    data_loader = ShortTSDataLoader(
        data=ts_data,
        seq_len=20,
        pred_len=5,
        val_split=0.2,
        test_split=0.1,
        normalize=True
    )
    
    print(f"Размеры данных:")
    print(f"  Train: {data_loader.X_train.shape}, {data_loader.y_train.shape}")
    print(f"  Val: {data_loader.X_val.shape}, {data_loader.y_val.shape}")
    print(f"  Test: {data_loader.X_test.shape}, {data_loader.y_test.shape}")
    
    # Тест адаптивного загрузчика
    print("\n\nТест адаптивного загрузчика...")
    adaptive_loader = AdaptiveDataLoader(ts_data, normalize=True)
    print(f"Автоматически определены параметры:")
    print(f"  seq_len: {adaptive_loader.loader.seq_len}")
    print(f"  pred_len: {adaptive_loader.loader.pred_len}")
    print(f"  Train: {adaptive_loader.X_train.shape}")
