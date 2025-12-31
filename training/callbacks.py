import torch
import torch.nn as nn
import os
import numpy as np
from typing import Dict, List, Any, Optional
from abc import ABC, abstractmethod
import json
from datetime import datetime

class Callback(ABC):
    """Base callback class"""
    
    def on_epoch_begin(self, epoch: int, logs: Dict = None):
        pass
    
    def on_epoch_end(self, epoch: int, logs: Dict = None):
        pass
    
    def on_batch_begin(self, batch: int, logs: Dict = None):
        pass
    
    def on_batch_end(self, batch: int, logs: Dict = None):
        pass
    
    def on_train_begin(self, logs: Dict = None):
        pass
    
    def on_train_end(self, logs: Dict = None):
        pass

class EarlyStopping(Callback):
    """Early stopping callback"""
    
    def __init__(
        self,
        monitor: str = 'val_loss',
        min_delta: float = 0,
        patience: int = 10,
        verbose: bool = True,
        mode: str = 'min',
        restore_best_weights: bool = True
    ):
        self.monitor = monitor
        self.min_delta = min_delta
        self.patience = patience
        self.verbose = verbose
        self.mode = mode
        self.restore_best_weights = restore_best_weights
        
        self.wait = 0
        self.stopped_epoch = 0
        self.best_weights = None
        
        if mode == 'min':
            self.monitor_op = np.less
            self.best = np.inf
        elif mode == 'max':
            self.monitor_op = np.greater
            self.best = -np.inf
        else:
            raise ValueError(f"Mode {mode} is unknown")
        
        self.min_delta *= -1 if self.monitor_op == np.greater else 1
    
    def on_train_begin(self, logs: Dict = None):
        self.wait = 0
        self.stopped_epoch = 0
        self.best = np.inf if self.mode == 'min' else -np.inf
    
    def on_epoch_end(self, epoch: int, train_logs: Dict, val_logs: Dict, model: nn.Module, optimizer):
        current = val_logs.get(self.monitor)
        
        if current is None:
            return False
        
        if self.monitor_op(current - self.min_delta, self.best):
            self.best = current
            self.wait = 0
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                if self.restore_best_weights and self.best_weights is not None:
                    model.load_state_dict(self.best_weights)
                if self.verbose:
                    print(f"\nEarly stopping triggered at epoch {epoch + 1}")
                return True
        
        return False
    
    def on_train_end(self, logs: Dict = None):
        if self.stopped_epoch > 0:
            print(f"Training stopped early at epoch {self.stopped_epoch + 1}")

class ModelCheckpoint(Callback):
    """Save model checkpoints"""
    
    def __init__(
        self,
        filepath: str,
        monitor: str = 'val_loss',
        verbose: bool = True,
        save_best_only: bool = True,
        save_weights_only: bool = False,
        mode: str = 'min',
        period: int = 1
    ):
        self.filepath = filepath
        self.monitor = monitor
        self.verbose = verbose
        self.save_best_only = save_best_only
        self.save_weights_only = save_weights_only
        self.mode = mode
        self.period = period
        
        if mode == 'min':
            self.monitor_op = np.less
            self.best = np.inf
        elif mode == 'max':
            self.monitor_op = np.greater
            self.best = -np.inf
        else:
            raise ValueError(f"Mode {mode} is unknown")
        
        self.epochs_since_last_save = 0
        
    def on_epoch_end(self, epoch: int, train_logs: Dict, val_logs: Dict, model: nn.Module, optimizer):
        self.epochs_since_last_save += 1
        
        if self.epochs_since_last_save < self.period:
            return
        
        self.epochs_since_last_save = 0
        
        filepath = self.filepath.format(epoch=epoch + 1, **val_logs)
        
        if self.save_best_only:
            current = val_logs.get(self.monitor)
            if current is None:
                print(f"Warning: Can save best model only with {self.monitor} available")
                return
            
            if self.monitor_op(current, self.best):
                if self.verbose:
                    print(f"\n{self.monitor} improved from {self.best:.4f} to {current:.4f}. Saving model...")
                self.best = current
                
                if self.save_weights_only:
                    torch.save(model.state_dict(), filepath)
                else:
                    torch.save({
                        'epoch': epoch,
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'best_metric': self.best,
                        'val_logs': val_logs
                    }, filepath)
            else:
                if self.verbose:
                    print(f"\n{self.monitor} did not improve from {self.best:.4f}")
        else:
            if self.verbose:
                print(f"\nSaving model to {filepath}")
            
            if self.save_weights_only:
                torch.save(model.state_dict(), filepath)
            else:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_logs': val_logs
                }, filepath)

class TensorBoardLogger(Callback):
    """TensorBoard logging callback"""
    
    def __init__(self, log_dir: str):
        from torch.utils.tensorboard import SummaryWriter
        
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=log_dir)
        self.global_step = 0
    
    def on_epoch_end(self, epoch: int, train_logs: Dict, val_logs: Dict, model: nn.Module, optimizer):
        # Log metrics
        for key, value in train_logs.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(f'train/{key}', value, epoch)
        
        for key, value in val_logs.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(f'val/{key}', value, epoch)
        
        # Log learning rate
        for i, param_group in enumerate(optimizer.param_groups):
            self.writer.add_scalar(f'lr/group_{i}', param_group['lr'], epoch)
        
        # Log histograms of parameters (every 5 epochs)
        if epoch % 5 == 0:
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.writer.add_histogram(name, param.data.cpu().numpy(), epoch)
        
        self.writer.flush()
    
    def on_train_end(self, logs: Dict = None):
        self.writer.close()

class WandbLogger(Callback):
    """Weights & Biases logging callback"""
    
    def __init__(self, project: str = 'dog-breed-classification', config: Dict = None):
        try:
            import wandb
            self.wandb = wandb
        except ImportError:
            print("WandB not installed. Install with: pip install wandb")
            return
        
        self.wandb.init(project=project, config=config)
    
    def on_epoch_end(self, epoch: int, train_logs: Dict, val_logs: Dict, model: nn.Module, optimizer):
        logs = {}
        
        for key, value in train_logs.items():
            if isinstance(value, (int, float)):
                logs[f'train_{key}'] = value
        
        for key, value in val_logs.items():
            if isinstance(value, (int, float)):
                logs[f'val_{key}'] = value
        
        self.wandb.log(logs, step=epoch)
    
    def on_train_end(self, logs: Dict = None):
        self.wandb.finish()

class CosineAnnealingWarmRestarts:
    """Cosine annealing with warm restarts scheduler"""
    
    def __init__(self, optimizer, T_0=10, T_mult=2, eta_min=1e-6):
        from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts as CAWR
        
        self.scheduler = CAWR(
            optimizer,
            T_0=T_0,
            T_mult=T_mult,
            eta_min=eta_min
        )
    
    def step(self):
        self.scheduler.step()
    
    def state_dict(self):
        return self.scheduler.state_dict()
    
    def load_state_dict(self, state_dict):
        self.scheduler.load_state_dict(state_dict)

class ReduceLROnPlateau(Callback):
    """Reduce learning rate on plateau"""
    
    def __init__(
        self,
        optimizer,
        monitor: str = 'val_loss',
        factor: float = 0.1,
        patience: int = 10,
        verbose: bool = True,
        mode: str = 'min',
        min_delta: float = 1e-4,
        cooldown: int = 0,
        min_lr: float = 0
    ):
        from torch.optim.lr_scheduler import ReduceLROnPlateau
        
        self.scheduler = ReduceLROnPlateau(
            optimizer,
            mode=mode,
            factor=factor,
            patience=patience,
            verbose=verbose,
            threshold=min_delta,
            cooldown=cooldown,
            min_lr=min_lr
        )
        self.monitor = monitor
    
    def on_epoch_end(self, epoch: int, train_logs: Dict, val_logs: Dict, model: nn.Module, optimizer):
        current = val_logs.get(self.monitor)
        if current is not None:
            self.scheduler.step(current)

class GradientAccumulation(Callback):
    """Gradient accumulation for larger effective batch sizes"""
    
    def __init__(self, accumulation_steps: int = 4):
        self.accumulation_steps = accumulation_steps
        self.counter = 0
    
    def on_batch_end(self, batch: int, logs: Dict = None):
        self.counter += 1
        
        if self.counter % self.accumulation_steps == 0:
            # Zero gradients will be handled by the optimizer
            pass

class EMA(Callback):
    """Exponential Moving Average callback"""
    
    def __init__(self, model, decay=0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # Register shadow parameters
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def on_batch_end(self, batch: int, logs: Dict = None):
        # Update shadow parameters
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data
    
    def apply_shadow(self):
        """Apply shadow parameters to model"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self):
        """Restore original parameters"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}

class CSVLogger(Callback):
    """Log training metrics to CSV file"""
    
    def __init__(self, filename: str, separator: str = ',', append: bool = False):
        self.filename = filename
        self.separator = separator
        self.append = append
        self.keys = None
        self.file = None
    
    def on_train_begin(self, logs: Dict = None):
        if self.append and os.path.exists(self.filename):
            with open(self.filename, 'r') as f:
                self.keys = f.readline().strip().split(self.separator)
        else:
            self.keys = None
        
        self.file = open(self.filename, 'a' if self.append else 'w')
    
    def on_epoch_end(self, epoch: int, train_logs: Dict, val_logs: Dict, model: nn.Module, optimizer):
        # Combine logs
        logs = {'epoch': epoch}
        logs.update({f'train_{k}': v for k, v in train_logs.items()})
        logs.update({f'val_{k}': v for k, v in val_logs.items()})
        
        # Add learning rate
        logs['lr'] = optimizer.param_groups[0]['lr']
        
        # Write header if needed
        if self.keys is None:
            self.keys = list(logs.keys())
            self.file.write(self.separator.join(self.keys) + '\n')
        
        # Write row
        row = [str(logs.get(key, '')) for key in self.keys]
        self.file.write(self.separator.join(row) + '\n')
        self.file.flush()
    
    def on_train_end(self, logs: Dict = None):
        if self.file:
            self.file.close()