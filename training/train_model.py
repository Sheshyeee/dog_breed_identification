import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
import numpy as np
import os
import time
from tqdm import tqdm
import wandb
from typing import Dict, List, Tuple, Optional, Callable

from .callbacks import (
    EarlyStopping,
    ModelCheckpoint,
    TensorBoardLogger,
    WandbLogger,
    CosineAnnealingWarmRestarts
)
from .learning_rate_finder import LRFinder
from utils.metrics import calculate_metrics, plot_confusion_matrix
from utils.visualizations import plot_training_history

class DogBreedTrainer:
    """Advanced trainer for dog breed classification"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config,
        device: str = 'cuda'
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Move model to device
        self.model = self.model.to(device)
        
        # Setup optimizer
        self.optimizer = self._create_optimizer()
        
        # Setup scheduler
        self.scheduler = self._create_scheduler()
        
        # Mixed precision training
        self.scaler = GradScaler() if config.training.mixed_precision else None
        
        # EMA (Exponential Moving Average)
        self.use_ema = config.advanced.get('ema_decay', 0) > 0
        if self.use_ema:
            self.ema_decay = config.advanced['ema_decay']
            self.ema_model = self._create_ema_model()
        
        # Callbacks
        self.callbacks = self._setup_callbacks()
        
        # Training state
        self.current_epoch = 0
        self.best_accuracy = 0.0
        self.history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'learning_rates': []
        }
        
        # Gradient clipping
        self.gradient_clipping = config.advanced.get('gradient_clipping', 0)
        
    def _create_optimizer(self):
        """Create optimizer with parameter groups"""
        # Separate parameters for different learning rates
        param_groups = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            
            # Different learning rates for different parts
            if 'backbone' in name and 'classifier' not in name:
                # Backbone parameters
                param_groups.append({
                    'params': param,
                    'lr': self.config.optimizer.learning_rate * 0.1,  # Lower LR for backbone
                    'weight_decay': self.config.optimizer.weight_decay
                })
            else:
                # Classifier parameters
                param_groups.append({
                    'params': param,
                    'lr': self.config.optimizer.learning_rate,
                    'weight_decay': self.config.optimizer.weight_decay
                })
        
        if self.config.optimizer.name.lower() == 'adamw':
            return optim.AdamW(
                param_groups,
                lr=self.config.optimizer.learning_rate,
                weight_decay=self.config.optimizer.weight_decay
            )
        elif self.config.optimizer.name.lower() == 'sgd':
            return optim.SGD(
                param_groups,
                lr=self.config.optimizer.learning_rate,
                momentum=self.config.optimizer.momentum,
                weight_decay=self.config.optimizer.weight_decay,
                nesterov=True
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.config.optimizer.name}")
    
    def _create_scheduler(self):
        """Create learning rate scheduler"""
        if self.config.scheduler.name == 'CosineAnnealingWarmRestarts':
            return CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=self.config.scheduler.T_0,
                T_mult=self.config.scheduler.T_mult,
                eta_min=self.config.scheduler.eta_min
            )
        elif self.config.scheduler.name == 'OneCycleLR':
            return optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=self.config.optimizer.learning_rate,
                epochs=self.config.training.num_epochs,
                steps_per_epoch=len(self.train_loader)
            )
        else:
            return None
    
    def _create_ema_model(self):
        """Create EMA model"""
        ema_model = type(self.model)(
            model_name=self.config.model.architecture,
            num_classes=self.config.model.num_classes,
            pretrained=False
        ).to(self.device)
        
        # Copy weights
        ema_model.load_state_dict(self.model.state_dict())
        
        # Freeze EMA model
        for param in ema_model.parameters():
            param.requires_grad = False
            
        return ema_model
    
    def _setup_callbacks(self):
        """Setup training callbacks"""
        callbacks = []
        
        # Early stopping
        callbacks.append(
            EarlyStopping(
                patience=self.config.settings.early_stopping_patience,
                min_delta=1e-4,
                verbose=True
            )
        )
        
        # Model checkpoint
        checkpoint_dir = os.path.join(self.config.paths.checkpoint_dir, 'best')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        callbacks.append(
            ModelCheckpoint(
                checkpoint_dir,
                monitor='val_accuracy',
                save_best_only=self.config.settings.save_best_only,
                verbose=True
            )
        )
        
        # TensorBoard logger
        if self.config.settings.use_tensorboard:
            callbacks.append(
                TensorBoardLogger(self.config.paths.log_dir)
            )
        
        # WandB logger
        if self.config.settings.use_wandb:
            callbacks.append(
                WandbLogger(project='dog-breed-classification')
            )
        
        return callbacks
    
    def find_optimal_lr(self, num_iter=100, end_lr=10):
        """Find optimal learning rate"""
        lr_finder = LRFinder(self.model, self.optimizer, self.device)
        lr_finder.range_test(
            self.train_loader,
            end_lr=end_lr,
            num_iter=num_iter
        )
        optimal_lr = lr_finder.get_optimal_lr()
        lr_finder.plot()
        return optimal_lr
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.current_epoch + 1}")
        
        for batch_idx, (images, targets) in enumerate(pbar):
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            # Mixed precision training
            if self.scaler is not None:
                with autocast():
                    logits, loss = self.model(images, targets)
                
                self.scaler.scale(loss).backward()
                
                # Gradient clipping
                if self.gradient_clipping > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.gradient_clipping
                    )
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits, loss = self.model(images, targets)
                loss.backward()
                
                # Gradient clipping
                if self.gradient_clipping > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(),
                        self.gradient_clipping
                    )
                
                self.optimizer.step()
            
            # Update EMA model
            if self.use_ema:
                self._update_ema_model()
            
            # Clear gradients
            self.optimizer.zero_grad()
            
            # Update metrics
            total_loss += loss.item()
            _, predicted = logits.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            accuracy = 100. * correct / total
            pbar.set_postfix({
                'loss': total_loss / (batch_idx + 1),
                'acc': accuracy
            })
            
            # Update learning rate if scheduler is step-based
            if self.scheduler and isinstance(self.scheduler, optim.lr_scheduler.OneCycleLR):
                self.scheduler.step()
        
        # Update learning rate if scheduler is epoch-based
        if self.scheduler and not isinstance(self.scheduler, optim.lr_scheduler.OneCycleLR):
            self.scheduler.step()
        
        epoch_loss = total_loss / len(self.train_loader)
        epoch_accuracy = 100. * correct / total
        
        return {
            'loss': epoch_loss,
            'accuracy': epoch_accuracy
        }
    
    def validate(self) -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for images, targets in tqdm(self.val_loader, desc="Validation"):
                images = images.to(self.device)
                targets = targets.to(self.device)
                
                # Use EMA model if available
                if self.use_ema:
                    logits = self.ema_model(images)
                else:
                    logits = self.model(images)
                
                loss = F.cross_entropy(logits, targets)
                
                total_loss += loss.item()
                _, predicted = logits.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
        
        epoch_loss = total_loss / len(self.val_loader)
        epoch_accuracy = 100. * correct / total
        
        # Calculate additional metrics
        metrics = calculate_metrics(all_targets, all_predictions)
        
        return {
            'loss': epoch_loss,
            'accuracy': epoch_accuracy,
            **metrics
        }
    
    def _update_ema_model(self):
        """Update EMA model weights"""
        with torch.no_grad():
            for ema_param, model_param in zip(
                self.ema_model.parameters(),
                self.model.parameters()
            ):
                ema_param.data.mul_(self.ema_decay).add_(
                    model_param.data, alpha=1 - self.ema_decay
                )
    
    def train(self, start_epoch: int = 0):
        """Main training loop"""
        print(f"Starting training on {self.device}")
        
        for epoch in range(start_epoch, self.config.training.num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_accuracy'].append(train_metrics['accuracy'])
            self.history['val_loss'].append(val_metrics['loss'])
            self.history['val_accuracy'].append(val_metrics['accuracy'])
            self.history['learning_rates'].append(
                self.optimizer.param_groups[0]['lr']
            )
            
            # Print epoch summary
            print(f"\nEpoch {epoch + 1}/{self.config.training.num_epochs}")
            print(f"Train Loss: {train_metrics['loss']:.4f}, "
                  f"Train Acc: {train_metrics['accuracy']:.2f}%")
            print(f"Val Loss: {val_metrics['loss']:.4f}, "
                  f"Val Acc: {val_metrics['accuracy']:.2f}%")
            print(f"Learning Rate: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Update best accuracy
            if val_metrics['accuracy'] > self.best_accuracy:
                self.best_accuracy = val_metrics['accuracy']
                print(f"New best accuracy: {self.best_accuracy:.2f}%")
            
            # Run callbacks
            stop_training = False
            for callback in self.callbacks:
                callback_result = callback.on_epoch_end(
                    epoch,
                    train_metrics,
                    val_metrics,
                    self.model,
                    self.optimizer
                )
                
                if callback_result and isinstance(callback, EarlyStopping):
                    stop_training = True
            
            # Save checkpoint periodically
            if (epoch + 1) % self.config.settings.checkpoint_frequency == 0:
                self.save_checkpoint(epoch)
            
            # Early stopping
            if stop_training:
                print(f"Early stopping triggered at epoch {epoch + 1}")
                break
        
        # Save final model
        self.save_checkpoint(self.current_epoch, is_final=True)
        
        # Plot training history
        plot_training_history(self.history)
        
        return self.history
    
    def save_checkpoint(self, epoch: int, is_final: bool = False):
        """Save training checkpoint"""
        checkpoint_dir = self.config.paths.checkpoint_dir
        
        if is_final:
            checkpoint_path = os.path.join(checkpoint_dir, 'final_model.pth')
        else:
            checkpoint_path = os.path.join(
                checkpoint_dir,
                f'checkpoint_epoch_{epoch+1}.pth'
            )
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_accuracy': self.best_accuracy,
            'history': self.history,
            'config': self.config.__dict__ if hasattr(self.config, '__dict__') else self.config
        }
        
        # Add EMA model state if available
        if self.use_ema:
            checkpoint['ema_model_state_dict'] = self.ema_model.state_dict()
        
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint"""
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # Load model state
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Load scheduler state
        if self.scheduler and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Load EMA model state
        if self.use_ema and 'ema_model_state_dict' in checkpoint:
            self.ema_model.load_state_dict(checkpoint['ema_model_state_dict'])
        
        # Load training state
        self.current_epoch = checkpoint['epoch']
        self.best_accuracy = checkpoint['best_accuracy']
        self.history = checkpoint['history']
        
        print(f"Checkpoint loaded from epoch {self.current_epoch}")
        print(f"Best accuracy: {self.best_accuracy:.2f}%")
        
        return self.current_epoch