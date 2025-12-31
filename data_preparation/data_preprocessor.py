import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import os
from PIL import Image
import numpy as np
from typing import Tuple, Optional, List, Callable
import pandas as pd
from sklearn.model_selection import train_test_split

class DogBreedDataset(Dataset):
    """Dataset for dog breed classification"""
    
    def __init__(
        self,
        data_dir: str,
        transform: Optional[Callable] = None,
        split: str = 'train',
        augmentation_config: Optional[dict] = None
    ):
        self.data_dir = data_dir
        self.transform = transform
        self.split = split
        self.augmentation_config = augmentation_config
        
        # Load image paths and labels
        self.image_paths = []
        self.labels = []
        self.label_to_idx = {}
        self.idx_to_label = {}
        
        self._load_data()
        
        # Create albumentations transform if config provided
        if augmentation_config and transform is None:
            self.transform = self._create_albumentations_transform(augmentation_config)
    
    def _load_data(self):
        """Load dataset from directory structure"""
        breeds = sorted([d for d in os.listdir(self.data_dir) 
                        if os.path.isdir(os.path.join(self.data_dir, d))])
        
        self.label_to_idx = {breed: idx for idx, breed in enumerate(breeds)}
        self.idx_to_label = {idx: breed for breed, idx in self.label_to_idx.items()}
        
        for breed in breeds:
            breed_dir = os.path.join(self.data_dir, breed)
            if os.path.isdir(breed_dir):
                for img_name in os.listdir(breed_dir):
                    if img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
                        self.image_paths.append(os.path.join(breed_dir, img_name))
                        self.labels.append(self.label_to_idx[breed])
    
    def _create_albumentations_transform(self, config: dict):
        """Create albumentations transform from config"""
        if self.split == 'train':
            return A.Compose([
                A.Resize(*config['resize']),
                A.RandomCrop(*config['random_crop']),
                A.HorizontalFlip(p=0.5 if config['horizontal_flip'] else 0),
                A.Rotate(limit=config['rotation_limit'], p=0.5),
                A.RandomBrightnessContrast(
                    brightness_limit=config['brightness_limit'],
                    contrast_limit=config['contrast_limit'],
                    p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=config.get('hue_shift_limit', 0),
                    sat_shift_limit=config.get('saturation_limit', 0),
                    p=0.5
                ),
                A.CoarseDropout(
                    max_holes=config.get('cutout_holes', 8),
                    max_height=config.get('cutout_size', 16),
                    max_width=config.get('cutout_size', 16),
                    p=0.5 if config.get('cutout', False) else 0
                ),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
        else:
            return A.Compose([
                A.Resize(*config['resize']),
                A.CenterCrop(*config.get('center_crop', config['resize'])),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load image
        try:
            if self.transform is not None and hasattr(self.transform, '__call__'):
                # For albumentations
                image = cv2.imread(img_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                if self.transform:
                    augmented = self.transform(image=image)
                    image = augmented['image']
            else:
                # For torchvision transforms
                image = Image.open(img_path).convert('RGB')
                if self.transform:
                    image = self.transform(image)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a dummy image
            image = torch.zeros(3, 224, 224)
        
        return image, label

def create_data_loaders(config) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """Create train, validation, and test data loaders"""
    
    # Create datasets
    train_dataset = DogBreedDataset(
        data_dir=config.paths.train_dir,
        augmentation_config=config.augmentation['train'],
        split='train'
    )
    
    val_dataset = DogBreedDataset(
        data_dir=config.paths.val_dir,
        augmentation_config=config.augmentation['val'],
        split='val'
    )
    
    test_dataset = None
    if hasattr(config.paths, 'test_dir') and os.path.exists(config.paths.test_dir):
        test_dataset = DogBreedDataset(
            data_dir=config.paths.test_dir,
            augmentation_config=config.augmentation['val'],
            split='test'
        )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.training.batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=config.training.pin_memory
    )
    
    test_loader = None
    if test_dataset:
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.training.batch_size,
            shuffle=False,
            num_workers=config.training.num_workers,
            pin_memory=config.training.pin_memory
        )
    
    return train_loader, val_loader, test_loader

def download_stanford_dogs_dataset(data_dir: str = './data'):
    """Download and extract Stanford Dogs dataset"""
    import tarfile
    import urllib.request
    import shutil
    
    os.makedirs(data_dir, exist_ok=True)
    
    # Stanford Dogs dataset URLs
    images_url = "http://vision.stanford.edu/aditya86/ImageNetDogs/images.tar"
    annotations_url = "http://vision.stanford.edu/aditya86/ImageNetDogs/annotation.tar"
    
    print("Downloading Stanford Dogs dataset...")
    
    # Download images
    images_tar = os.path.join(data_dir, 'images.tar')
    if not os.path.exists(images_tar):
        print("Downloading images...")
        urllib.request.urlretrieve(images_url, images_tar)
    
    # Download annotations
    annotations_tar = os.path.join(data_dir, 'annotation.tar')
    if not os.path.exists(annotations_tar):
        print("Downloading annotations...")
        urllib.request.urlretrieve(annotations_url, annotations_tar)
    
    # Extract files
    print("Extracting images...")
    with tarfile.open(images_tar, 'r') as tar:
        tar.extractall(data_dir)
    
    print("Extracting annotations...")
    with tarfile.open(annotations_tar, 'r') as tar:
        tar.extractall(data_dir)
    
    # Organize into train/val splits
    organize_dataset_structure(data_dir)
    
    print("Dataset preparation complete!")

def organize_dataset_structure(data_dir: str, val_split: float = 0.2):
    """Organize dataset into train/val structure"""
    images_dir = os.path.join(data_dir, 'Images')
    annotations_dir = os.path.join(data_dir, 'Annotation')
    
    # Create train/val directories
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    
    # Get all breeds
    breeds = [d for d in os.listdir(images_dir) 
             if os.path.isdir(os.path.join(images_dir, d))]
    
    for breed in breeds:
        breed_images_dir = os.path.join(images_dir, breed)
        images = [f for f in os.listdir(breed_images_dir) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        # Split images
        train_images, val_images = train_test_split(
            images, test_size=val_split, random_state=42
        )
        
        # Create breed directories
        breed_train_dir = os.path.join(train_dir, breed)
        breed_val_dir = os.path.join(val_dir, breed)
        os.makedirs(breed_train_dir, exist_ok=True)
        os.makedirs(breed_val_dir, exist_ok=True)
        
        # Copy images
        for img in train_images:
            src = os.path.join(breed_images_dir, img)
            dst = os.path.join(breed_train_dir, img)
            shutil.copy2(src, dst)
        
        for img in val_images:
            src = os.path.join(breed_images_dir, img)
            dst = os.path.join(breed_val_dir, img)
            shutil.copy2(src, dst)
    
    print(f"Dataset organized into:")
    print(f"  Train: {train_dir}")
    print(f"  Val: {val_dir}")