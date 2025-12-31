import os
import shutil
import random
from sklearn.model_selection import train_test_split
from typing import List, Tuple, Dict
import pandas as pd

class DataSplitter:
    """Split dataset into train/val/test sets"""
    
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        random.seed(random_seed)
    
    def split_by_folder_structure(
        self,
        source_dir: str,
        output_dir: str,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15
    ) -> Dict[str, List[str]]:
        """
        Split dataset organized by breed folders
        """
        # Validate ratios
        total = train_ratio + val_ratio + test_ratio
        assert abs(total - 1.0) < 1e-9, f"Ratios must sum to 1.0, got {total}"
        
        # Get all breeds
        breeds = [
            d for d in os.listdir(source_dir)
            if os.path.isdir(os.path.join(source_dir, d))
        ]
        
        print(f"Found {len(breeds)} breeds")
        
        # Create output directories
        splits = {'train': [], 'val': [], 'test': []}
        
        for split in splits.keys():
            split_dir = os.path.join(output_dir, split)
            os.makedirs(split_dir, exist_ok=True)
        
        for breed in breeds:
            breed_dir = os.path.join(source_dir, breed)
            
            # Get all images for this breed
            images = []
            for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                images.extend([
                    f for f in os.listdir(breed_dir)
                    if f.lower().endswith(ext)
                ])
            
            if not images:
                print(f"Warning: No images found for breed '{breed}'")
                continue
            
            # Remove duplicates
            images = list(set(images))
            
            if len(images) < 10:
                print(f"Warning: Breed '{breed}' has only {len(images)} images")
                # Use all for training if very few
                train_images = images
                val_images = []
                test_images = []
            else:
                # Split images
                train_images, temp_images = train_test_split(
                    images,
                    test_size=(val_ratio + test_ratio),
                    random_state=self.random_seed
                )
                
                val_images, test_images = train_test_split(
                    temp_images,
                    test_size=test_ratio/(val_ratio + test_ratio),
                    random_state=self.random_seed
                )
            
            # Copy images to respective directories
            for split_name, split_images in [
                ('train', train_images),
                ('val', val_images),
                ('test', test_images)
            ]:
                split_breed_dir = os.path.join(output_dir, split_name, breed)
                os.makedirs(split_breed_dir, exist_ok=True)
                
                for img in split_images:
                    src = os.path.join(breed_dir, img)
                    dst = os.path.join(split_breed_dir, img)
                    
                    try:
                        shutil.copy2(src, dst)
                        splits[split_name].append(dst)
                    except Exception as e:
                        print(f"Error copying {src}: {e}")
            
            print(f"  {breed}: {len(train_images)} train, {len(val_images)} val, {len(test_images)} test")
        
        # Print summary
        print(f"\nSplit completed:")
        for split_name, files in splits.items():
            print(f"  {split_name}: {len(files)} images")
        
        return splits
    
    def split_by_csv(
        self,
        csv_path: str,
        images_dir: str,
        output_dir: str,
        id_col: str = 'id',
        label_col: str = 'breed'
    ) -> Dict[str, pd.DataFrame]:
        """
        Split dataset defined in CSV file
        """
        df = pd.read_csv(csv_path)
        
        # Create stratified splits
        from sklearn.model_selection import StratifiedShuffleSplit
        
        sss = StratifiedShuffleSplit(
            n_splits=1,
            test_size=0.3,
            random_state=self.random_seed
        )
        
        train_idx, temp_idx = next(sss.split(df, df[label_col]))
        train_df = df.iloc[train_idx]
        temp_df = df.iloc[temp_idx]
        
        # Split temp into val and test
        sss2 = StratifiedShuffleSplit(
            n_splits=1,
            test_size=0.5,
            random_state=self.random_seed
        )
        
        val_idx, test_idx = next(sss2.split(temp_df, temp_df[label_col]))
        val_df = temp_df.iloc[val_idx]
        test_df = temp_df.iloc[test_idx]
        
        # Create directories and copy images
        splits = {
            'train': train_df,
            'val': val_df,
            'test': test_df
        }
        
        for split_name, split_df in splits.items():
            split_dir = os.path.join(output_dir, split_name)
            os.makedirs(split_dir, exist_ok=True)
            
            # Create breed directories
            for breed in split_df[label_col].unique():
                breed_dir = os.path.join(split_dir, str(breed))
                os.makedirs(breed_dir, exist_ok=True)
            
            # Copy images
            print(f"Copying {split_name} images...")
            for _, row in split_df.iterrows():
                img_id = row[id_col]
                breed = row[label_col]
                
                # Find image file
                img_file = None
                for ext in ['.jpg', '.jpeg', '.png']:
                    candidate = os.path.join(images_dir, f"{img_id}{ext}")
                    if os.path.exists(candidate):
                        img_file = candidate
                        break
                
                if img_file and os.path.exists(img_file):
                    dst = os.path.join(split_dir, str(breed), os.path.basename(img_file))
                    shutil.copy2(img_file, dst)
        
        return splits
    
    def create_class_weight_dict(self, train_dir: str) -> Dict[int, float]:
        """
        Create class weights for imbalanced datasets
        """
        import numpy as np
        
        class_counts = {}
        
        for breed in os.listdir(train_dir):
            breed_dir = os.path.join(train_dir, breed)
            if os.path.isdir(breed_dir):
                num_images = len([
                    f for f in os.listdir(breed_dir)
                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))
                ])
                class_counts[breed] = num_images
        
        total_samples = sum(class_counts.values())
        num_classes = len(class_counts)
        
        # Calculate weights: inverse of frequency
        class_weights = {}
        for idx, (breed, count) in enumerate(class_counts.items()):
            weight = total_samples / (num_classes * count)
            class_weights[idx] = weight
        
        return class_weights

def create_train_val_test_splits(
    data_dir: str,
    output_dir: str = None,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15
):
    """Convenience function to create splits"""
    if output_dir is None:
        output_dir = os.path.join(data_dir, 'splits')
    
    splitter = DataSplitter(random_seed=42)
    splits = splitter.split_by_folder_structure(
        data_dir, output_dir, train_ratio, val_ratio, test_ratio
    )
    
    return splits

if __name__ == "__main__":
    # Example usage
    splitter = DataSplitter()
    splits = splitter.split_by_folder_structure(
        source_dir='./data/stanford_dogs/Images',
        output_dir='./data/stanford_dogs/splits',
        train_ratio=0.7,
        val_ratio=0.15,
        test_ratio=0.15
    )