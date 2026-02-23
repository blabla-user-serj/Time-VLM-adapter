#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Адаптированная реализация TimeVLM для коротких временных рядов (до 25 точек отсчета)
Поддержка входных данных любой длины с автоматической адаптацией параметров
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Union, List
import warnings
from pathlib import Path


class AdaptivePatching:
    """Автоматическая адаптация параметров патчей к длине последовательности"""
    
    @staticmethod
    def calculate_patch_params(seq_len: int) -> Tuple[int, int]:
        """
        Рассчитать оптимальные параметры патчей на основе длины последовательности
        
        Args:
            seq_len: Длина входной последовательности
            
        Returns:
            Кортеж (patch_len, stride)
        """
        if seq_len <= 5:
            return 2, 1
        elif seq_len <= 10:
            return 3, 1
        elif seq_len <= 15:
            return 4, 1
        elif seq_len <= 25:
            return 5, 2
        elif seq_len <= 50:
            return 8, 3
        else:
            return 16, 4
    
    @staticmethod
    def calculate_image_size(seq_len: int) -> int:
        """Адаптивный размер изображения"""
        if seq_len <= 10:
            return 32
        elif seq_len <= 25:
            return 48
        elif seq_len <= 50:
            return 56
        else:
            return 64
    
    @staticmethod
    def calculate_d_model(seq_len: int, n_vars: int) -> int:
        """Адаптивная размерность модели"""
        base_dim = min(128, max(64, seq_len * n_vars * 2))
        return base_dim
    
    @staticmethod
    def calculate_dropout(seq_len: int, dataset_size: int = 1000) -> float:
        """Адаптивный dropout на основе размера данных"""
        if dataset_size < 100:
            base_dropout = 0.4
        elif dataset_size < 500:
            base_dropout = 0.3
        else:
            base_dropout = 0.2
        
        # Увеличить dropout для очень коротких ВР
        if seq_len <= 10:
            base_dropout = min(0.5, base_dropout + 0.1)
        
        return base_dropout


class RetrievalAugmentedLearner(nn.Module):
    """Retrieval-Augmented Learner для извлечения временных признаков"""
    
    def __init__(
        self,
        seq_len: int,
        d_model: int,
        n_vars: int,
        patch_len: Optional[int] = None,
        stride: Optional[int] = None,
        dropout: float = 0.1,
        n_heads: int = 4
    ):
        super().__init__()
        
        # Автоматическое определение параметров патчей
        if patch_len is None or stride is None:
            patch_len, stride = AdaptivePatching.calculate_patch_params(seq_len)
        
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_vars = n_vars
        self.patch_len = patch_len
        self.stride = stride
        self.n_heads = n_heads
        
        # Рассчитать количество патчей
        self.n_patches = (seq_len - patch_len) // stride + 1
        
        # Встраивание патчей
        self.patch_embedding = nn.Linear(patch_len * n_vars, d_model)
        self.position_embedding = nn.Embedding(self.n_patches, d_model)
        
        # Локальная и глобальная память
        self.n_queries = max(4, self.n_patches // 2)
        self.local_memory = nn.Parameter(torch.randn(self.n_queries, d_model))
        self.global_memory = nn.Parameter(torch.randn(self.n_queries, d_model))
        
        # Multi-head attention
        self.attention = nn.MultiheadAttention(
            d_model, 
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        
        # Gating механизм для слияния памятей
        self.gate = nn.Parameter(torch.tensor(0.5))
        
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass для RAL
        
        Args:
            x: Входной тензор формы (batch, seq_len, n_vars)
            
        Returns:
            Временные признаки формы (batch, n_queries, d_model)
        """
        batch_size = x.size(0)
        
        # Разбивка на патчи
        patches = []
        for i in range(self.n_patches):
            start = i * self.stride
            end = start + self.patch_len
            if end <= self.seq_len:
                patch = x[:, start:end, :].reshape(batch_size, -1)
                patches.append(patch)
        
        if not patches:
            return torch.zeros(batch_size, self.n_queries, self.d_model, device=x.device)
        
        patches = torch.stack(patches, dim=1)  # (batch, n_patches, patch_len*n_vars)
        
        # Встраивание патчей
        patch_embeddings = self.patch_embedding(patches)  # (batch, n_patches, d_model)
        
        # Добавить позиционное встраивание
        positions = torch.arange(self.n_patches, device=x.device).unsqueeze(0)
        pos_embed = self.position_embedding(positions)
        patch_embeddings = patch_embeddings + pos_embed
        
        # Локальная память через attention
        local_mem = self.local_memory.unsqueeze(0).expand(batch_size, -1, -1)
        local_output, _ = self.attention(local_mem, patch_embeddings, patch_embeddings)
        
        # Глобальная память через attention
        global_mem = self.global_memory.unsqueeze(0).expand(batch_size, -1, -1)
        global_output, _ = self.attention(global_mem, patch_embeddings, patch_embeddings)
        
        # Слияние локальной и глобальной памяти
        gate = torch.sigmoid(self.gate)
        fused = gate * local_output + (1 - gate) * global_output
        
        return self.dropout(self.norm(fused))


class VisionAugmentedLearner(nn.Module):
    """Vision-Augmented Learner для преобразования ВР в изображения"""
    
    def __init__(
        self,
        seq_len: int,
        n_vars: int,
        image_size: Optional[int] = None,
        dropout: float = 0.1
    ):
        super().__init__()
        
        if image_size is None:
            image_size = AdaptivePatching.calculate_image_size(seq_len)
        
        self.seq_len = seq_len
        self.n_vars = n_vars
        self.image_size = image_size
        
        # 1D convolution для локальных зависимостей
        self.conv1d = nn.Conv1d(in_channels=2, out_channels=64, kernel_size=3, padding=1)

        # 2D convolutions для многомасштабного анализа
        self.conv2d_1 = nn.Conv2d(64, 32, kernel_size=3, padding=1)
        self.conv2d_2 = nn.Conv2d(32, 3, kernel_size=3, padding=1)
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
    
    def frequency_encoding(self, x: torch.Tensor) -> torch.Tensor:
        """FFT кодирование для извлечения частотных компонент"""
        # x shape: (batch, seq_len, n_vars)
        batch_size, seq_len, n_vars = x.size()
        
        # Применить FFT для каждой переменной
        x_fft = torch.fft.rfft(x, dim=1)
        freq_magnitude = torch.abs(x_fft)
        
        # Привести к исходной длине через интерполяцию
        freq_magnitude = F.interpolate(
            freq_magnitude.permute(0, 2, 1),
            size=seq_len,
            mode='linear',
            align_corners=False
        ).permute(0, 2, 1)
        
        return freq_magnitude
    
    def periodicity_encoding(self, x):
        """
        Кодирование периодичности (сезонность)
        
        Args:
            x: (batch_size, seq_len, n_vars)
        
        Returns:
            (batch_size, seq_len, n_vars * 2)
        """
        batch_size, seq_len, n_vars = x.shape
        device = x.device
        dtype = x.dtype
        
        # Создать временной индекс
        t = torch.arange(seq_len, device=device, dtype=dtype)
        
        # Периодичность (в нашем случае - годовая, т.е. 12 месяцев)
        periodicity = 12.0
        
        # Sin и cos кодирование
        sin_encoding = torch.sin(2 * np.pi * t / periodicity)  # (seq_len,)
        cos_encoding = torch.cos(2 * np.pi * t / periodicity)  # (seq_len,)
        
        # Объединить и расширить для batch размера
        encodings = torch.stack([sin_encoding, cos_encoding], dim=-1)  # (seq_len, 2)
        encodings = encodings.unsqueeze(0)  # (1, seq_len, 2)
        encodings = encodings.expand(batch_size, -1, -1)  # (batch_size, seq_len, 2)
        
        # Повторить для каждой переменной
        if n_vars > 1:
            encodings = encodings.repeat(1, 1, n_vars)  # (batch_size, seq_len, n_vars*2)
        
        return encodings  # (batch_size, seq_len, 2 или n_vars*2)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass для VAL
        
        Args:
            x: Входной тензор формы (batch, seq_len, n_vars)
            
        Returns:
            Изображение формы (batch, 3, image_size, image_size)
        """
        batch_size, seq_len, n_vars = x.size()
        
        # Кодирование частот
        freq_encoded = self.frequency_encoding(x)
        
        # Кодирование периодичности
        #period_encoded = self.periodicity_encoding(x)
        
        # Объединить: исходные данные + частоты + периодичность
        combined = torch.cat([x, freq_encoded], dim=-1)
        
        # 1D convolution
        combined = combined.permute(0, 2, 1)  # (batch, 3*n_vars, seq_len)
        conv1d_out = self.relu(self.conv1d(combined))
        conv1d_out = self.dropout(conv1d_out)
        
        # Переформатировать для 2D convolution
        # conv1d_out: (batch, 64, seq_len)
        h_hidden = conv1d_out.size(1)
        conv1d_out = conv1d_out.mean(dim=2, keepdim=True)  # (batch, 64, 1)
        
        # Создать 2D тензор: (batch, 64, 8, 8) для начального размера
        conv1d_out = conv1d_out.view(batch_size, h_hidden, 1, 1)
        conv1d_out = F.interpolate(conv1d_out, size=(8, 8), mode='bilinear', align_corners=False)
        
        # 2D convolutions
        conv2d_1_out = self.relu(self.conv2d_1(conv1d_out))
        conv2d_1_out = self.dropout(conv2d_1_out)
        
        conv2d_2_out = self.conv2d_2(conv2d_1_out)
        
        # Интерполяция до целевого размера
        image = F.interpolate(
            conv2d_2_out,
            size=(self.image_size, self.image_size),
            mode='bilinear',
            align_corners=False
        )
        
        # Нормализация
        image = (image - image.min()) / (image.max() - image.min() + 1e-5)
        image = image * 255.0
        
        return image


class TextAugmentedLearner(nn.Module):
    """Text-Augmented Learner для генерации текстовых описаний"""
    
    def __init__(self, d_model: int = 768):
        super().__init__()
        self.d_model = d_model
        
        # Простой текстовый энкодер
        self.text_encoder = nn.Sequential(
            nn.Linear(10, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model)
        )
    
    def extract_statistics(self, x: torch.Tensor) -> torch.Tensor:
        """Извлечение статистических признаков из ВР"""
        batch_size = x.size(0)
        
        min_val = x.min(dim=1)[0]
        max_val = x.max(dim=1)[0]
        mean_val = x.mean(dim=1)
        std_val = x.std(dim=1)
        median_val = torch.median(x, dim=1)[0]
        
        # Определить тренд
        if x.size(1) > 1:
            diff = x[:, 1:] - x[:, :-1]
            trend = diff.mean(dim=1)
        else:
            trend = torch.zeros(batch_size, x.size(2), device=x.device)
        
        # Определить волатильность
        volatility = x.std(dim=1) if x.size(1) > 1 else torch.zeros_like(mean_val)
        
        # Объединить в один вектор признаков (10 элементов)
        stats = torch.cat([
            min_val,
            max_val,
            mean_val,
            std_val,
            median_val,
            trend,
            volatility,
            torch.zeros_like(min_val)  # placeholder для нескольких пустых слотов
        ], dim=-1)
        
        # Убедиться, что размер = 10
        if stats.size(-1) > 10:
            stats = stats[..., :10]
        else:
            stats = F.pad(stats, (0, 10 - stats.size(-1)))
        
        return stats
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass для TAL
        
        Args:
            x: Входной тензор формы (batch, seq_len, n_vars)
            
        Returns:
            Текстовые признаки формы (batch, d_model)
        """
        # Извлечь статистику
        stats = self.extract_statistics(x)
        
        # Энкодировать
        text_features = self.text_encoder(stats)
        
        return text_features


class MultimodalFusion(nn.Module):
    """Слияние мультимодальных признаков (временные, визуальные, текстовые)"""
    
    def __init__(
        self,
        d_model: int,
        vlm_hidden_dim: int = 768,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.d_model = d_model
        self.vlm_hidden_dim = vlm_hidden_dim
        
        # Проекции для выравнивания размеров
        self.temporal_proj = nn.Linear(d_model, d_model)
        self.multimodal_proj = nn.Linear(vlm_hidden_dim, d_model)
        
        # Cross-modal attention
        self.cross_attention = nn.MultiheadAttention(
            d_model,
            num_heads=4,
            dropout=dropout,
            batch_first=True
        )
        
        # Gated fusion
        self.gate_layer = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.Sigmoid()
        )
        
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)
    
    def forward(
        self,
        temporal_features: torch.Tensor,
        multimodal_features: torch.Tensor
    ) -> torch.Tensor:
        """
        Слияние временных и мультимодальных признаков
        
        Args:
            temporal_features: (batch, n_queries, d_model)
            multimodal_features: (batch, seq_len, vlm_hidden_dim)
            
        Returns:
            Слитые признаки (batch, n_queries, d_model)
        """
        # Проекции
        temporal = self.temporal_proj(temporal_features)
        multimodal = self.multimodal_proj(multimodal_features)
        
        # Cross-modal attention
        attn_out, _ = self.cross_attention(
            temporal, multimodal, multimodal
        )
        
        # Residual connection и normalization
        attn_out = self.norm(temporal + attn_out)
        
        # Gated fusion
        gate_input = torch.cat([temporal, attn_out], dim=-1)
        gate = self.gate_layer(gate_input)
        
        if attn_out.shape != multimodal.shape:
            print(f"[WARNING] Shape mismatch: {attn_out.shape} vs {multimodal.shape}")
            # Приведи к меньшему размеру
            min_size = min(attn_out.shape[1], multimodal.shape[1])
            attn_out = attn_out[:, :min_size, :]
            multimodal = multimodal[:, :min_size, :]

        fused = gate * attn_out + (1 - gate) * multimodal
        
        return self.dropout(fused)


class SimpleVLMEncoder(nn.Module):
    """Простой VLM энкодер для тестирования без зависимостей"""
    
    def __init__(self, input_dim: int = 3, output_dim: int = 768):
        super().__init__()
        
        # Vision encoder - простая CNN
        self.vision_encoder = nn.Sequential(
            nn.Conv2d(input_dim, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, output_dim)
        )
        
        # Text encoder
        self.text_encoder = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Linear(512, output_dim)
        )
    
    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        """Энкодирование изображения"""
        return self.vision_encoder(image)
    
    def encode_text(self, text_features: torch.Tensor) -> torch.Tensor:
        """Энкодирование текста"""
        return self.text_encoder(text_features)


class TimeVLMShortTS(nn.Module):
    """
    Адаптированный TimeVLM для коротких временных рядов
    Поддержка входных данных любой длины
    """
    
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int = 1,
        d_model: Optional[int] = None,
        e_layers: int = 2,
        d_layers: int = 1,
        n_heads: int = 4,
        image_size: Optional[int] = None,
        patch_len: Optional[int] = None,
        stride: Optional[int] = None,
        dropout: float = 0.1,
        vlm_type: str = 'simple',
        auto_adapt: bool = True,
        device: str = 'cpu'
    ):
        super().__init__()
        
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.device = device
        self.vlm_type = vlm_type
        
        # Автоматическая адаптация параметров
        if auto_adapt:
            if d_model is None:
                d_model = AdaptivePatching.calculate_d_model(seq_len, n_vars)
            if image_size is None:
                image_size = AdaptivePatching.calculate_image_size(seq_len)
            if dropout < 0.1 and seq_len <= 15:
                dropout = min(0.3, dropout + 0.1)
        
        self.d_model = d_model or 128
        self.image_size = image_size or 64
        self.dropout = dropout
        
        # Компоненты Time-VLM
        self.ral = RetrievalAugmentedLearner(
            seq_len=seq_len,
            d_model=self.d_model,
            n_vars=n_vars,
            patch_len=patch_len,
            stride=stride,
            dropout=dropout,
            n_heads=n_heads
        )
        
        self.val = VisionAugmentedLearner(
            seq_len=seq_len,
            n_vars=n_vars,
            image_size=image_size,
            dropout=dropout
        )
        
        self.tal = TextAugmentedLearner(d_model=768)
        
        # VLM энкодер (простой VLM для демонстрации)
        self.vlm_encoder = SimpleVLMEncoder(input_dim=3, output_dim=768)
        
        # Мультимодальное слияние
        self.fusion = MultimodalFusion(
            d_model=self.d_model,
            vlm_hidden_dim=768,
            dropout=dropout
        )
        
        # Предсказатель
        self.predictor = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.d_model, pred_len * n_vars)
        )
        
        self.to(device)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass для TimeVLM
        
        Args:
            x: Входной тензор формы (batch, seq_len, n_vars)
            
        Returns:
            Предсказания формы (batch, pred_len, n_vars)
        """
        batch_size = x.size(0)
        
        # Retrieval-Augmented Learner
        temporal_features = self.ral(x)  # (batch, n_queries, d_model)
        
        # Vision-Augmented Learner
        image = self.val(x)  # (batch, 3, image_size, image_size)
        vision_features = self.vlm_encoder.encode_image(image)  # (batch, 768)
        vision_features = vision_features.unsqueeze(1)  # (batch, 1, 768)
        
        # Text-Augmented Learner
        text_stats = self.tal(x)  # (batch, 768)
        text_features = self.vlm_encoder.encode_text(text_stats)  # (batch, 768)
        text_features = text_features.unsqueeze(1)  # (batch, 1, 768)
        
        # Объединить визуальные и текстовые признаки
        multimodal_features = torch.cat([vision_features, text_features], dim=1)  # (batch, 2, 768)
        
        # Multimodal Fusion
        fused = self.fusion(temporal_features, multimodal_features)  # (batch, n_queries, d_model)
        
        # Применить global average pooling
        fused_pooled = fused.mean(dim=1)  # (batch, d_model)
        
        # Предсказание
        predictions = self.predictor(fused_pooled)  # (batch, pred_len * n_vars)
        predictions = predictions.reshape(batch_size, self.pred_len, self.n_vars)
        
        return predictions
    
    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 8,
        learning_rate: float = 0.001,
        early_stopping_patience: int = 10,
        verbose: bool = True
    ) -> dict:
        """
        Обучение модели
        
        Args:
            X_train: Обучающие данные (N, seq_len, n_vars)
            y_train: Целевые значения (N, pred_len, n_vars)
            X_val: Валидационные данные (опционально)
            y_val: Целевые значения валидации (опционально)
            epochs: Количество эпох
            batch_size: Размер батча
            learning_rate: Коэффициент обучения
            early_stopping_patience: Терпение для early stopping
            verbose: Печать прогресса
            
        Returns:
            История обучения
        """
        # Преобразовать в тензоры
        X_train = torch.from_numpy(X_train).float().to(self.device)
        y_train = torch.from_numpy(y_train).float().to(self.device)
        
        if X_val is not None:
            X_val = torch.from_numpy(X_val).float().to(self.device)
            y_val = torch.from_numpy(y_val).float().to(self.device)
        
        # Оптимизатор и функция потерь
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()
        
        # История
        history = {
            'train_loss': [],
            'val_loss': []
        }
        
        best_val_loss = float('inf')
        patience_counter = 0
        
        # Обучение
        for epoch in range(epochs):
            # Обучающий шаг
            train_loss = 0
            n_batches = 0
            
            for i in range(0, len(X_train), batch_size):
                batch_X = X_train[i:i+batch_size]
                batch_y = y_train[i:i+batch_size]
                
                optimizer.zero_grad()
                
                predictions = self(batch_X)
                loss = criterion(predictions, batch_y)
                
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                n_batches += 1
            
            train_loss /= n_batches
            history['train_loss'].append(train_loss)
            
            # Валидационный шаг
            if X_val is not None:
                with torch.no_grad():
                    val_predictions = self(X_val)
                    val_loss = criterion(val_predictions, y_val).item()
                    history['val_loss'].append(val_loss)
                
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs}: "
                          f"Train Loss = {train_loss:.6f}, "
                          f"Val Loss = {val_loss:.6f}")
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= early_stopping_patience:
                        if verbose:
                            print(f"Early stopping at epoch {epoch+1}")
                        break
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1}/{epochs}: Train Loss = {train_loss:.6f}")
        
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Получить предсказания
        
        Args:
            X: Входные данные (N, seq_len, n_vars)
            
        Returns:
            Предсказания (N, pred_len, n_vars)
        """
        self.eval()
        
        X_tensor = torch.from_numpy(X).float().to(self.device)
        
        with torch.no_grad():
            predictions = self(X_tensor)
        
        return predictions.cpu().numpy()
    
    def save(self, path: str):
        """Сохранить модель"""
        torch.save(self.state_dict(), path)
    
    def load(self, path: str):
        """Загрузить модель"""
        self.load_state_dict(torch.load(path, map_location=self.device))


# Пример использования
if __name__ == "__main__":
    # Создать синтетические данные
    np.random.seed(42)
    torch.manual_seed(42)
    
    seq_len = 20
    pred_len = 5
    n_vars = 1
    n_samples = 100
    
    # Генерировать синтетические ВР
    X = np.random.randn(n_samples, seq_len, n_vars)
    y = np.random.randn(n_samples, pred_len, n_vars)
    
    # Разделить на обучение и тест
    X_train, y_train = X[:80], y[:80]
    X_test, y_test = X[80:], y[80:]
    
    # Создать модель
    print("Создание модели TimeVLM для коротких ВР...")
    model = TimeVLMShortTS(
        seq_len=seq_len,
        pred_len=pred_len,
        n_vars=n_vars,
        auto_adapt=True,
        device='cpu'
    )
    
    print(f"Модель создана с параметрами:")
    print(f"  - seq_len: {seq_len}")
    print(f"  - pred_len: {pred_len}")
    print(f"  - d_model: {model.d_model}")
    print(f"  - image_size: {model.image_size}")
    print(f"  - dropout: {model.dropout}")
    
    # Обучить модель
    print("\nОбучение модели...")
    history = model.fit(
        X_train, y_train,
        X_val=X_test, y_val=y_test,
        epochs=50,
        batch_size=8,
        learning_rate=0.001
    )
    
    # Получить предсказания
    print("\nПолучение предсказаний...")
    predictions = model.predict(X_test)
    print(f"Форма предсказаний: {predictions.shape}")
    print(f"Пример предсказания:\n{predictions[0]}")
    
    print("\nУспешно завершено!")
