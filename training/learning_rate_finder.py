import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from typing import Optional, Tuple
import matplotlib.pyplot as plt

class LRFinder:
    """
    Learning Rate Finder
    Based on: https://arxiv.org/abs/1506.01186
    """
    
    def __init__(self, model: nn.Module, optimizer, device: str = 'cuda'):
        self.model = model
        self.optimizer = optimizer
        self.device = device
        
        # Save original state
        self.model_state = model.state_dict().copy()
        self.optimizer_state = optimizer.state_dict().copy()
        
        # Results
        self.history = {'lr': [], 'loss': []}
        
    def range_test(
        self,
        train_loader: DataLoader,
        start_lr: float = 1e-7,
        end_lr: float = 10,
        num_iter: int = 100,
        smooth_f: float = 0.05,
        diverge_th: float = 5
    ):
        """
        Perform learning rate range test
        
        Args:
            train_loader: Training data loader
            start_lr: Starting learning rate
            end_lr: Ending learning rate
            num_iter: Number of iterations
            smooth_f: Smoothing factor for loss
            diverge_th: Threshold for divergence
        """
        # Reset model and optimizer
        self.model.load_state_dict(self.model_state)
        self.optimizer.load_state_dict(self.optimizer_state)
        
        # Move model to device
        self.model.to(self.device)
        self.model.train()
        
        # Initialize
        self.history = {'lr': [], 'loss': []}
        best_loss = float('inf')
        
        # LR multiplier
        lr_mult = (end_lr / start_lr) ** (1 / num_iter)
        
        # Update optimizer LR
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = start_lr
        
        # Iterate
        iterator = iter(train_loader)
        smooth_loss = None
        
        for iteration in range(num_iter):
            try:
                data, target = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                data, target = next(iterator)
            
            data, target = data.to(self.device), target.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(data)
            
            if isinstance(output, tuple):
                output, loss = output
            else:
                loss = nn.functional.cross_entropy(output, target)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Update LR for next iteration
            for param_group in self.optimizer.param_groups:
                param_group['lr'] *= lr_mult
            
            # Update loss
            current_lr = self.optimizer.param_groups[0]['lr']
            current_loss = loss.item()
            
            # Smooth loss
            if smooth_loss is None:
                smooth_loss = current_loss
            else:
                smooth_loss = smooth_f * current_loss + (1 - smooth_f) * smooth_loss
            
            # Save history
            self.history['lr'].append(current_lr)
            self.history['loss'].append(smooth_loss)
            
            # Check for divergence
            if smooth_loss > diverge_th * best_loss:
                print(f"Loss diverged at LR: {current_lr:.2e}")
                break
            
            if smooth_loss < best_loss:
                best_loss = smooth_loss
            
            if iteration % (num_iter // 10) == 0:
                print(f"Iteration {iteration}/{num_iter}: LR={current_lr:.2e}, Loss={smooth_loss:.4f}")
        
        return self.history
    
    def get_optimal_lr(self, skip_start: int = 10, skip_end: int = 5) -> float:
        """
        Get optimal learning rate from range test
        
        Returns:
            Optimal learning rate (minimum gradient point)
        """
        if not self.history['lr']:
            raise ValueError("Run range_test() first")
        
        lrs = self.history['lr']
        losses = self.history['loss']
        
        # Skip beginning and end
        if skip_start > 0:
            lrs = lrs[skip_start:]
            losses = losses[skip_start:]
        
        if skip_end > 0:
            lrs = lrs[:-skip_end]
            losses = losses[:-skip_end]
        
        # Find point with minimum gradient
        min_grad_idx = None
        min_grad = float('inf')
        
        for i in range(1, len(lrs)):
            grad = (losses[i] - losses[i-1]) / (lrs[i] - lrs[i-1])
            if abs(grad) < min_grad:
                min_grad = abs(grad)
                min_grad_idx = i
        
        if min_grad_idx is not None:
            optimal_lr = lrs[min_grad_idx]
        else:
            # Fallback: choose LR at minimum loss
            min_loss_idx = np.argmin(losses)
            optimal_lr = lrs[min_loss_idx]
        
        return optimal_lr
    
    def plot(
        self,
        skip_start: int = 10,
        skip_end: int = 5,
        log_lr: bool = True,
        show_lr: Optional[float] = None
    ):
        """
        Plot learning rate range test results
        
        Args:
            skip_start: Number of points to skip at start
            skip_end: Number of points to skip at end
            log_lr: Use log scale for x-axis
            show_lr: Mark specific LR on plot
        """
        if not self.history['lr']:
            raise ValueError("Run range_test() first")
        
        lrs = self.history['lr']
        losses = self.history['loss']
        
        # Skip points
        if skip_start > 0:
            lrs = lrs[skip_start:]
            losses = losses[skip_start:]
        
        if skip_end > 0:
            lrs = lrs[:-skip_end]
            losses = losses[:-skip_end]
        
        # Create plot
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        
        if log_lr:
            ax.semilogx(lrs, losses)
        else:
            ax.plot(lrs, losses)
        
        # Mark optimal LR
        optimal_lr = self.get_optimal_lr(skip_start, skip_end)
        min_loss_idx = np.argmin(losses)
        
        ax.axvline(x=optimal_lr, color='red', linestyle='--', alpha=0.5, label=f'Optimal LR: {optimal_lr:.2e}')
        ax.axvline(x=lrs[min_loss_idx], color='green', linestyle='--', alpha=0.5, label=f'Min Loss LR: {lrs[min_loss_idx]:.2e}')
        
        # Mark suggested LR if provided
        if show_lr is not None:
            ax.axvline(x=show_lr, color='blue', linestyle='--', alpha=0.5, label=f'Suggested LR: {show_lr:.2e}')
        
        ax.set_xlabel('Learning Rate')
        ax.set_ylabel('Loss')
        ax.set_title('Learning Rate Range Test')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def save_plot(self, filename: str, **kwargs):
        """Save plot to file"""
        fig = self.plot(**kwargs)
        fig.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close(fig)
    
    def save_results(self, filename: str):
        """Save results to CSV file"""
        import pandas as pd
        
        df = pd.DataFrame({
            'learning_rate': self.history['lr'],
            'loss': self.history['loss']
        })
        
        df.to_csv(filename, index=False)
        print(f"Results saved to {filename}")

class CyclicLRFinder(LRFinder):
    """Cyclic Learning Rate Finder"""
    
    def range_test(
        self,
        train_loader: DataLoader,
        base_lr: float = 1e-4,
        max_lr: float = 1,
        step_size: int = 1000,
        mode: str = 'triangular',
        gamma: float = 1.0
    ):
        """
        Perform cyclic learning rate test
        
        Args:
            train_loader: Training data loader
            base_lr: Base learning rate
            max_lr: Maximum learning rate
            step_size: Number of iterations per half cycle
            mode: 'triangular', 'triangular2', or 'exp_range'
            gamma: Constant in 'exp_range' mode
        """
        from torch.optim.lr_scheduler import CyclicLR
        
        # Reset model and optimizer
        self.model.load_state_dict(self.model_state)
        self.optimizer.load_state_dict(self.optimizer_state)
        
        # Move model to device
        self.model.to(self.device)
        self.model.train()
        
        # Create cyclic LR scheduler
        scheduler = CyclicLR(
            self.optimizer,
            base_lr=base_lr,
            max_lr=max_lr,
            step_size_up=step_size,
            mode=mode,
            gamma=gamma
        )
        
        # Initialize
        self.history = {'lr': [], 'loss': []}
        iterator = iter(train_loader)
        
        # Run for 2 cycles
        total_iterations = 2 * step_size
        
        for iteration in range(total_iterations):
            try:
                data, target = next(iterator)
            except StopIteration:
                iterator = iter(train_loader)
                data, target = next(iterator)
            
            data, target = data.to(self.device), target.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(data)
            
            if isinstance(output, tuple):
                output, loss = output
            else:
                loss = nn.functional.cross_entropy(output, target)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            scheduler.step()
            
            # Record
            current_lr = self.optimizer.param_groups[0]['lr']
            self.history['lr'].append(current_lr)
            self.history['loss'].append(loss.item())
            
            if iteration % (total_iterations // 10) == 0:
                print(f"Iteration {iteration}/{total_iterations}: LR={current_lr:.2e}, Loss={loss.item():.4f}")
        
        return self.history