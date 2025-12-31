import yaml
import os
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict, Any

@dataclass
class ModelConfig:
    architecture: str
    pretrained: bool
    num_classes: int
    dropout_rate: float
    fc_hidden_size: int
    
@dataclass
class OptimizerConfig:
    name: str
    learning_rate: float
    weight_decay: float
    momentum: float
    
@dataclass
class SchedulerConfig:
    name: str
    T_0: int
    T_mult: int
    eta_min: float
    
@dataclass
class AugmentationConfig:
    resize: Tuple[int, int]
    random_crop: Optional[Tuple[int, int]]
    horizontal_flip: bool
    rotation_limit: int
    brightness_limit: float
    contrast_limit: float
    
@dataclass
class TrainingConfig:
    batch_size: int
    num_epochs: int
    num_workers: int
    pin_memory: bool
    mixed_precision: bool
    
@dataclass
class Config:
    model: ModelConfig
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    augmentation: Dict[str, AugmentationConfig]
    training: TrainingConfig
    paths: Dict[str, str]
    settings: Dict[str, Any]
    advanced: Dict[str, Any]
    
    @classmethod
    def from_yaml(cls, config_path: str) -> 'Config':
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        return cls(
            model=ModelConfig(**config_dict['model']),
            optimizer=OptimizerConfig(**config_dict['optimizer']),
            scheduler=SchedulerConfig(**config_dict['scheduler']),
            augmentation={
                'train': AugmentationConfig(**config_dict['augmentation']['train']),
                'val': AugmentationConfig(**config_dict['augmentation']['val'])
            },
            training=TrainingConfig(**config_dict['training']),
            paths=config_dict['paths'],
            settings=config_dict['settings'],
            advanced=config_dict['advanced']
        )
    
    def save(self, config_path: str):
        config_dict = {
            'model': self.model.__dict__,
            'optimizer': self.optimizer.__dict__,
            'scheduler': self.scheduler.__dict__,
            'augmentation': {
                'train': self.augmentation['train'].__dict__,
                'val': self.augmentation['val'].__dict__
            },
            'training': self.training.__dict__,
            'paths': self.paths,
            'settings': self.settings,
            'advanced': self.advanced
        }
        
        with open(config_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)