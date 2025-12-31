#!/usr/bin/env python3
"""
Continuous Training Script for Dog Breed Identification
Run this script to resume training from the last checkpoint
"""

import torch
import argparse
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import Config
from data_preparation.data_preprocessor import create_data_loaders
from training.continuous_trainer import ContinuousTrainer

def parse_args():
    parser = argparse.ArgumentParser(description='Continue training dog breed classifier')
    parser.add_argument('--config', type=str, default='configs/training_config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Specific checkpoint to load (optional)')
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu', 'mps'],
                       help='Device to use for training')
    parser.add_argument('--epochs', type=int, default=None,
                       help='Override number of epochs')
    parser.add_argument('--batch-size', type=int, default=None,
                       help='Override batch size')
    return parser.parse_args()

def setup_environment():
    """Setup training environment"""
    # Create necessary directories
    os.makedirs('checkpoints', exist_ok=True)
    os.makedirs('logs', exist_ok=True)
    os.makedirs('data', exist_ok=True)
    
    # Set random seeds for reproducibility
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(42)
        torch.cuda.manual_seed_all(42)
    
    # Enable CuDNN auto-tuner
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True

def main():
    args = parse_args()
    
    # Setup environment
    setup_environment()
    
    # Check device availability
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, switching to CPU")
        args.device = 'cpu'
    elif args.device == 'mps' and not torch.backends.mps.is_available():
        print("MPS not available, switching to CPU")
        args.device = 'cpu'
    
    print(f"Using device: {args.device}")
    if args.device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA version: {torch.version.cuda}")
    
    # Load configuration
    print(f"Loading configuration from {args.config}")
    config = Config.from_yaml(args.config)
    
    # Override config if needed
    if args.epochs:
        config.training.num_epochs = args.epochs
    if args.batch_size:
        config.training.batch_size = args.batch_size
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader, test_loader = create_data_loaders(config)
    
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    if test_loader:
        print(f"Test samples: {len(test_loader.dataset)}")
    
    # Initialize continuous trainer
    print("Initializing continuous trainer...")
    trainer = ContinuousTrainer(
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
        device=args.device
    )
    
    # Load specific checkpoint if provided
    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f"Loading specific checkpoint: {args.checkpoint}")
        # This would need to be integrated with the trainer
    
    # Start/Restart training
    print("\n" + "="*60)
    print("DOG BREED CLASSIFICATION - CONTINUOUS TRAINING")
    print("="*60)
    print("This trainer supports:")
    print("  • Automatic resume from last checkpoint")
    print("  • Keyboard interruption recovery")
    print("  • Periodic checkpoint saving")
    print("  • EMA (Exponential Moving Average)")
    print("  • Mixed precision training")
    print("="*60 + "\n")
    
    # Create Colab notebook for easy Google Colab usage
    trainer.create_colab_notebook()
    
    # Start training with auto-recovery
    history = trainer.train_with_auto_recovery()
    
    if history:
        print("\nTraining completed!")
        print(f"Best validation accuracy: {trainer.trainer.best_accuracy:.2f}%")
        
        # Save final metrics
        metrics_path = os.path.join(config.paths.checkpoint_dir, 'final_metrics.json')
        import json
        with open(metrics_path, 'w') as f:
            json.dump({
                'best_accuracy': trainer.trainer.best_accuracy,
                'final_epoch': trainer.trainer.current_epoch,
                'history': history
            }, f, indent=2)
        
        print(f"Metrics saved to: {metrics_path}")

if __name__ == '__main__':
    main()