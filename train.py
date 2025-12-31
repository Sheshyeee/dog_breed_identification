#!/usr/bin/env python3
"""
Initial Training Script for Dog Breed Identification
"""

import torch
import argparse
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.config import Config
from data_preparation.data_preprocessor import create_data_loaders
from training.train_model import DogBreedTrainer
from training.model_architecture import create_model

def main():
    parser = argparse.ArgumentParser(description='Train dog breed classifier')
    parser.add_argument('--config', type=str, default='configs/training_config.yaml')
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()
    
    # Load config
    config = Config.from_yaml(args.config)
    
    # Create data loaders
    train_loader, val_loader, _ = create_data_loaders(config)
    
    # Create model
    model = create_model(config)
    
    # Create trainer
    trainer = DogBreedTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=args.device
    )
    
    # Optional: Find optimal learning rate
    # optimal_lr = trainer.find_optimal_lr()
    # print(f"Optimal learning rate: {optimal_lr}")
    
    # Train
    history = trainer.train()
    
    print(f"Training completed! Best accuracy: {trainer.best_accuracy:.2f}%")

if __name__ == '__main__':
    main()