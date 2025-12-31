import os
import tarfile
import urllib.request
import shutil
from tqdm import tqdm
import zipfile

class DatasetDownloader:
    """Download and prepare dog breed datasets"""
    
    DATASETS = {
        'stanford_dogs': {
            'urls': [
                'http://vision.stanford.edu/aditya86/ImageNetDogs/images.tar',
                'http://vision.stanford.edu/aditya86/ImageNetDogs/annotation.tar'
            ],
            'files': ['images.tar', 'annotation.tar']
        },
        'dog_breed_identification': {
            'urls': [
                'https://www.kaggle.com/c/dog-breed-identification/data'
            ],
            'requires_kaggle': True
        }
    }
    
    @staticmethod
    def download_with_progress(url, filename):
        """Download file with progress bar"""
        def progress_hook(count, block_size, total_size):
            if total_size > 0:
                percent = int(count * block_size * 100 / total_size)
                print(f"\rDownloading: {percent}%", end='')
        
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename, progress_hook)
        print()
    
    @staticmethod
    def download_stanford_dogs(output_dir='./data/stanford_dogs'):
        """Download Stanford Dogs dataset"""
        os.makedirs(output_dir, exist_ok=True)
        
        for url, filename in zip(
            DatasetDownloader.DATASETS['stanford_dogs']['urls'],
            DatasetDownloader.DATASETS['stanford_dogs']['files']
        ):
            filepath = os.path.join(output_dir, filename)
            
            if not os.path.exists(filepath):
                DatasetDownloader.download_with_progress(url, filepath)
            
            # Extract tar file
            print(f"Extracting {filename}...")
            with tarfile.open(filepath, 'r') as tar:
                tar.extractall(output_dir)
        
        print("Stanford Dogs dataset downloaded successfully!")
        return output_dir
    
    @staticmethod
    def download_kaggle_dataset(dataset_name, output_dir='./data'):
        """Download dataset from Kaggle (requires kaggle API)"""
        try:
            import kaggle
            from kaggle.api.kaggle_api_extended import KaggleApi
            
            api = KaggleApi()
            api.authenticate()
            
            print(f"Downloading {dataset_name} from Kaggle...")
            api.competition_download_files(
                dataset_name, 
                path=output_dir,
                quiet=False
            )
            
            # Extract zip file
            zip_path = os.path.join(output_dir, f"{dataset_name}.zip")
            if os.path.exists(zip_path):
                print(f"Extracting {zip_path}...")
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(output_dir)
            
            return output_dir
            
        except ImportError:
            print("Kaggle API not installed. Install with: pip install kaggle")
            print("You also need to setup Kaggle API key.")
            return None
    
    @staticmethod
    def organize_images_by_breed(source_dir, target_dir):
        """Organize images into breed folders"""
        import pandas as pd
        from sklearn.model_selection import train_test_split
        
        # Create directories
        train_dir = os.path.join(target_dir, 'train')
        val_dir = os.path.join(target_dir, 'val')
        test_dir = os.path.join(target_dir, 'test')
        
        for dir_path in [train_dir, val_dir, test_dir]:
            os.makedirs(dir_path, exist_ok=True)
        
        # Look for labels file
        labels_file = None
        for file in os.listdir(source_dir):
            if 'labels' in file.lower() or file.endswith('.csv'):
                labels_file = os.path.join(source_dir, file)
                break
        
        if labels_file and os.path.exists(labels_file):
            # CSV format with image names and breeds
            df = pd.read_csv(labels_file)
            
            for breed in df['breed'].unique():
                breed_images = df[df['breed'] == breed]['id'].tolist()
                
                # Split images
                train_imgs, temp_imgs = train_test_split(
                    breed_images, test_size=0.3, random_state=42
                )
                val_imgs, test_imgs = train_test_split(
                    temp_imgs, test_size=0.5, random_state=42
                )
                
                # Create breed directories
                for split_name, split_images in [
                    ('train', train_imgs),
                    ('val', val_imgs),
                    ('test', test_imgs)
                ]:
                    breed_split_dir = os.path.join(target_dir, split_name, breed)
                    os.makedirs(breed_split_dir, exist_ok=True)
                    
                    # Copy images
                    for img_name in split_images:
                        # Try different extensions
                        for ext in ['.jpg', '.jpeg', '.png']:
                            src_path = os.path.join(source_dir, f"{img_name}{ext}")
                            if os.path.exists(src_path):
                                dst_path = os.path.join(breed_split_dir, f"{img_name}{ext}")
                                shutil.copy2(src_path, dst_path)
                                break
        
        return train_dir, val_dir, test_dir

if __name__ == "__main__":
    # Example usage
    downloader = DatasetDownloader()
    data_dir = downloader.download_stanford_dogs()
    print(f"Dataset downloaded to: {data_dir}")