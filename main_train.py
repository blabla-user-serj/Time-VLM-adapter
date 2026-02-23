#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Главный скрипт для обучения и использования TimeVLM для коротких ВР
"""

import argparse
import json
import numpy as np
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional
import logging

# Импортировать компоненты
from model_short_ts import TimeVLMShortTS
from data_loader import ShortTSDataLoader, AdaptiveDataLoader


# Настройка логирования
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TimeVLMTrainer:
    """Тренер для обучения TimeVLM на коротких ВР"""
    
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int = 1,
        d_model: Optional[int] = None,
        dropout: float = 0.1,
        device: str = 'cpu',
        auto_adapt: bool = True
    ):
        """
        Args:
            seq_len: Длина входной последовательности
            pred_len: Длина предсказания
            n_vars: Количество переменных
            d_model: Размерность модели
            dropout: Dropout rate
            device: Устройство ('cpu' или 'cuda')
            auto_adapt: Автоматически адаптировать параметры
        """
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.device = device
        
        logger.info(f"Создание модели TimeVLM (seq_len={seq_len}, pred_len={pred_len})")
        
        self.model = TimeVLMShortTS(
            seq_len=seq_len,
            pred_len=pred_len,
            n_vars=n_vars,
            d_model=d_model,
            dropout=dropout,
            device=device,
            auto_adapt=auto_adapt
        )
        
        logger.info(f"Параметры модели:")
        logger.info(f"  - d_model: {self.model.d_model}")
        logger.info(f"  - image_size: {self.model.image_size}")
        logger.info(f"  - dropout: {self.model.dropout}")
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 8,
        learning_rate: float = 0.001,
        early_stopping_patience: int = 10
    ) -> dict:
        """Обучить модель"""
        logger.info(f"Начало обучения ({epochs} эпох, batch_size={batch_size})")
        
        history = self.model.fit(
            X_train, y_train,
            X_val=X_val, y_val=y_val,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            early_stopping_patience=early_stopping_patience,
            verbose=True
        )
        
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Получить предсказания"""
        logger.info(f"Получение предсказаний для {len(X)} образцов")
        return self.model.predict(X)
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        """Оценить производительность модели"""
        mse = np.mean((y_true - y_pred) ** 2)
        mae = np.mean(np.abs(y_true - y_pred))
        rmse = np.sqrt(mse)
        
        # Normalized metrics
        y_true_range = y_true.max() - y_true.min()
        nmae = mae / (y_true_range + 1e-5) if y_true_range > 0 else mae
        
        metrics = {
            'mse': float(mse),
            'mae': float(mae),
            'rmse': float(rmse),
            'nmae': float(nmae)
        }
        
        logger.info(f"Метрики оценки:")
        for key, value in metrics.items():
            logger.info(f"  - {key}: {value:.6f}")
        
        return metrics
    
    def save(self, path: str):
        """Сохранить модель"""
        self.model.save(path)
        logger.info(f"Модель сохранена в {path}")
    
    def load(self, path: str):
        """Загрузить модель"""
        self.model.load(path)
        logger.info(f"Модель загружена из {path}")


def generate_synthetic_data(
    n_samples: int = 500,
    seq_len: int = 20,
    pred_len: int = 5,
    n_vars: int = 1,
    data_type: str = 'sinusoidal',
    random_state: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Сгенерировать синтетические данные для демонстрации"""
    
    if random_state is not None:
        np.random.seed(random_state)
    
    if data_type == 'sinusoidal':
        # Синусоидальные данные с тренда и шумом
        t = np.arange(n_samples + seq_len + pred_len)
        data = np.sin(2 * np.pi * t / 50) + 0.1 * t / 100 + np.random.randn(len(t)) * 0.2
    elif data_type == 'random_walk':
        # Случайное блуждание
        data = np.cumsum(np.random.randn(n_samples + seq_len + pred_len) * 0.5)
    elif data_type == 'trend':
        # Тренд с сезонностью
        t = np.arange(n_samples + seq_len + pred_len)
        trend = t / 100
        seasonal = 5 * np.sin(2 * np.pi * t / 20)
        data = trend + seasonal + np.random.randn(len(t)) * 0.5
    else:
        raise ValueError(f"Неизвестный тип данных: {data_type}")
    
    # Создать последовательности
    data_loader = ShortTSDataLoader(
        data=data.reshape(-1, n_vars),
        seq_len=seq_len,
        pred_len=pred_len,
        normalize=True,
        random_state=random_state
    )
    
    return (
        data_loader.X_train, data_loader.y_train,
        data_loader.X_val, data_loader.y_val,
        data_loader.X_test, data_loader.y_test
    )


def plot_results(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[str] = None
):
    """Визуализировать результаты"""
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # График первого образца
    axes[0].plot(y_true[0], 'o-', label='True', linewidth=2, markersize=6)
    axes[0].plot(y_pred[0], 's--', label='Predicted', linewidth=2, markersize=6)
    axes[0].set_title('Первый образец')
    axes[0].set_xlabel('Время')
    axes[0].set_ylabel('Значение')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Ошибки предсказания
    errors = np.abs(y_true - y_pred).mean(axis=(1, 2))
    axes[1].hist(errors, bins=30, alpha=0.7, edgecolor='black')
    axes[1].set_title('Распределение абсолютных ошибок')
    axes[1].set_xlabel('MAE')
    axes[1].set_ylabel('Частота')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        logger.info(f"График сохранен в {save_path}")
    
    plt.show()


def main():
    """Главная функция"""
    parser = argparse.ArgumentParser(
        description='TimeVLM для коротких временных рядов'
    )
    
    # Параметры данных
    parser.add_argument('--seq_len', type=int, default=20, help='Длина входной последовательности')
    parser.add_argument('--pred_len', type=int, default=5, help='Длина предсказания')
    parser.add_argument('--n_vars', type=int, default=1, help='Количество переменных')
    
    # Параметры модели
    parser.add_argument('--d_model', type=int, default=None, help='Размерность модели')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--auto_adapt', action='store_true', help='Автоматическая адаптация')
    
    # Параметры обучения
    parser.add_argument('--epochs', type=int, default=100, help='Количество эпох')
    parser.add_argument('--batch_size', type=int, default=8, help='Размер батча')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Коэффициент обучения')
    parser.add_argument('--early_stopping', type=int, default=10, help='Терпение для early stopping')
    
    # Параметры данных
    parser.add_argument('--data_type', choices=['sinusoidal', 'random_walk', 'trend'], 
                       default='sinusoidal', help='Тип синтетических данных')
    parser.add_argument('--n_samples', type=int, default=500, help='Количество образцов')
    
    # Прочее
    parser.add_argument('--device', default='cpu', help='Устройство (cpu или cuda)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--save_model', type=str, default=None, help='Сохранить модель в файл')
    parser.add_argument('--plot', action='store_true', help='Показать графики')
    
    args = parser.parse_args()
    
    # Установить seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    logger.info("=" * 80)
    logger.info("TimeVLM для коротких временных рядов")
    logger.info("=" * 80)
    
    # Генерировать синтетические данные
    logger.info(f"\nГенерация синтетических данных ({args.data_type})...")
    X_train, y_train, X_val, y_val, X_test, y_test = generate_synthetic_data(
        n_samples=args.n_samples,
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        n_vars=args.n_vars,
        data_type=args.data_type,
        random_state=args.seed
    )
    
    # Создать и обучить модель
    trainer = TimeVLMTrainer(
        seq_len=args.seq_len,
        pred_len=args.pred_len,
        n_vars=args.n_vars,
        d_model=args.d_model,
        dropout=args.dropout,
        device=args.device,
        auto_adapt=args.auto_adapt
    )
    
    logger.info("\nОбучение модели...")
    history = trainer.train(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        early_stopping_patience=args.early_stopping
    )
    
    # Получить предсказания
    logger.info("\nПолучение предсказаний на тестовом наборе...")
    y_pred = trainer.predict(X_test)
    
    # Оценить производительность
    logger.info("\nОценка производительности...")
    metrics = trainer.evaluate(y_test, y_pred)
    
    # Сохранить модель
    if args.save_model:
        trainer.save(args.save_model)
    
    # Визуализировать результаты
    if args.plot:
        plot_results(y_test, y_pred, save_path='results.png')
    
    # Вывести итоговую информацию
    logger.info("\n" + "=" * 80)
    logger.info("Итоговая информация")
    logger.info("=" * 80)
    logger.info(f"Размеры данных:")
    logger.info(f"  Train: {X_train.shape}, {y_train.shape}")
    logger.info(f"  Val: {X_val.shape}, {y_val.shape}")
    logger.info(f"  Test: {X_test.shape}, {y_test.shape}")
    logger.info(f"\nМетрики оценки:")
    for key, value in metrics.items():
        logger.info(f"  {key}: {value:.6f}")


if __name__ == "__main__":
    main()
