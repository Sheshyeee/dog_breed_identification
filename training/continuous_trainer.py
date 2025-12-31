import torch
import os
import json
from datetime import datetime
from pathlib import Path
from .train_model import DogBreedTrainer

class ContinuousTrainer:
    """Continuous training with interruption recovery"""
    
    def __init__(self, config, train_loader, val_loader, device='cuda'):
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        # Create checkpoint directory
        self.checkpoint_dir = Path(config.paths.checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Training state file
        self.state_file = self.checkpoint_dir / 'training_state.json'
        
        # Initialize trainer
        self.trainer = None
        
    def find_latest_checkpoint(self):
        """Find the latest checkpoint file"""
        checkpoint_files = list(self.checkpoint_dir.glob('checkpoint_epoch_*.pth'))
        
        if not checkpoint_files:
            return None
        
        # Sort by epoch number
        checkpoint_files.sort(key=lambda x: int(x.stem.split('_')[-1]))
        
        return checkpoint_files[-1]
    
    def load_training_state(self):
        """Load training state from file"""
        if not self.state_file.exists():
            return None
        
        with open(self.state_file, 'r') as f:
            state = json.load(f)
        
        return state
    
    def save_training_state(self, epoch, metrics):
        """Save current training state"""
        state = {
            'last_epoch': epoch,
            'last_update': datetime.now().isoformat(),
            'best_accuracy': metrics.get('best_accuracy', 0),
            'metrics': metrics
        }
        
        with open(self.state_file, 'w') as f:
            json.dump(state, f, indent=2)
    
    def prepare_for_training(self, start_epoch=0):
        """Prepare everything for training"""
        from training.model_architecture import create_model
        
        # Create model
        model = create_model(self.config)
        
        # Create trainer
        self.trainer = DogBreedTrainer(
            model=model,
            train_loader=self.train_loader,
            val_loader=self.val_loader,
            config=self.config,
            device=self.device
        )
        
        # Try to resume from checkpoint
        latest_checkpoint = self.find_latest_checkpoint()
        
        if latest_checkpoint:
            print(f"Found checkpoint: {latest_checkpoint}")
            resume = input("Do you want to resume from this checkpoint? (y/n): ")
            
            if resume.lower() == 'y':
                start_epoch = self.trainer.load_checkpoint(str(latest_checkpoint))
                print(f"Resuming training from epoch {start_epoch + 1}")
            else:
                print("Starting training from scratch")
        elif self.state_file.exists():
            # Check if we have partial training state
            state = self.load_training_state()
            if state and state['last_epoch'] > 0:
                resume = input(
                    f"Found training state from epoch {state['last_epoch']}. Resume? (y/n): "
                )
                
                if resume.lower() == 'y':
                    # We'll need to recreate the state
                    print("Please load the corresponding checkpoint file.")
                    checkpoint_path = input(
                        "Enter checkpoint path or press Enter to start from scratch: "
                    )
                    
                    if checkpoint_path and os.path.exists(checkpoint_path):
                        start_epoch = self.trainer.load_checkpoint(checkpoint_path)
        
        return start_epoch
    
    def train_with_auto_recovery(self):
        """Train with automatic recovery on interruption"""
        try:
            # Prepare training
            start_epoch = self.prepare_for_training()
            
            # Start training
            print(f"\n{'='*50}")
            print(f"Starting continuous training")
            print(f"Device: {self.device}")
            print(f"Total epochs: {self.config.training.num_epochs}")
            print(f"Starting epoch: {start_epoch + 1}")
            print(f"{'='*50}\n")
            
            # Train
            history = self.trainer.train(start_epoch=start_epoch)
            
            # Save final state
            self.save_training_state(
                self.trainer.current_epoch,
                {
                    'best_accuracy': self.trainer.best_accuracy,
                    'final_epoch': self.trainer.current_epoch,
                    'completed': True
                }
            )
            
            print("\nTraining completed successfully!")
            return history
            
        except KeyboardInterrupt:
            print("\n\nTraining interrupted by user!")
            
            # Save checkpoint before exiting
            if self.trainer:
                print("Saving checkpoint before exit...")
                self.trainer.save_checkpoint(self.trainer.current_epoch)
                self.save_training_state(
                    self.trainer.current_epoch,
                    {
                        'best_accuracy': self.trainer.best_accuracy,
                        'interrupted': True,
                        'last_saved_epoch': self.trainer.current_epoch
                    }
                )
            
            print("Checkpoint saved. You can resume later using continue_training.py")
            return None
            
        except Exception as e:
            print(f"\n\nError during training: {e}")
            
            # Try to save checkpoint on error
            if self.trainer:
                try:
                    print("Attempting to save recovery checkpoint...")
                    self.trainer.save_checkpoint(self.trainer.current_epoch)
                    
                    recovery_file = self.checkpoint_dir / f'recovery_epoch_{self.trainer.current_epoch}.pth'
                    torch.save({
                        'epoch': self.trainer.current_epoch,
                        'error': str(e),
                        'timestamp': datetime.now().isoformat()
                    }, recovery_file)
                    
                    print(f"Recovery checkpoint saved: {recovery_file}")
                except:
                    print("Could not save recovery checkpoint")
            
            raise
    
    def create_colab_notebook(self):
        """Create a Colab notebook for training"""
        notebook_content = '''# Dog Breed Identification - Colab Training
        
        ## Setup
        ```python
        # Clone repository
        !git clone https://github.com/yourusername/dog-breed-identification.git
        %cd dog-breed-identification
        
        # Install requirements
        !pip install -r requirements.txt
        
        # Mount Google Drive for checkpoints
        from google.colab import drive
        drive.mount('/content/drive')
        
        # Setup paths
        import sys
        sys.path.append('/content/dog-breed-identification')
        
        # Import necessary modules
        from data_preparation.data_preprocessor import DogBreedDataset
        from training.continuous_trainer import ContinuousTrainer
        from utils.config import Config
        
        # Load configuration
        config = Config.from_yaml('configs/training_config.yaml')
        
        # Update paths for Colab
        config.paths.checkpoint_dir = '/content/drive/MyDrive/dog_breed_checkpoints'
        config.paths.data_dir = '/content/dog_breed_data'
        
        # Create data loaders
        train_loader, val_loader = create_data_loaders(config)
        
        # Initialize continuous trainer
        trainer = ContinuousTrainer(config, train_loader, val_loader, device='cuda')
        ```
        
        ## Start/Resume Training
        ```python
        # This will automatically resume from last checkpoint
        history = trainer.train_with_auto_recovery()
        ```
        
        ## Monitor Training
        ```python
        # TensorBoard
        %load_ext tensorboard
        %tensorboard --logdir /content/drive/MyDrive/dog_breed_checkpoints/logs
        ```
        '''
        
        notebook_path = self.checkpoint_dir / 'colab_training.ipynb'
        with open(notebook_path, 'w') as f:
            f.write(notebook_content)
        
        print(f"Colab notebook created: {notebook_path}")