"""
Training modules for dog breed identification
"""

from .model_architecture import DogBreedClassifier, EnsembleModel, create_model
from .train_model import DogBreedTrainer
from .continuous_trainer import ContinuousTrainer
from .callbacks import (
    EarlyStopping, ModelCheckpoint, TensorBoardLogger, 
    WandbLogger, CosineAnnealingWarmRestarts, EMA
)
from .learning_rate_finder import LRFinder, CyclicLRFinder

__all__ = [
    'DogBreedClassifier',
    'EnsembleModel',
    'create_model',
    'DogBreedTrainer',
    'ContinuousTrainer',
    'EarlyStopping',
    'ModelCheckpoint',
    'TensorBoardLogger',
    'WandbLogger',
    'CosineAnnealingWarmRestarts',
    'EMA',
    'LRFinder',
    'CyclicLRFinder'
]