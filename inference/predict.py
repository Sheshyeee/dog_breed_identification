import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
import cv2
from PIL import Image
import os
import json
from typing import List, Dict, Tuple, Optional, Union
import albumentations as A
from albumentations.pytorch import ToTensorV2
from training.model_architecture import DogBreedClassifier, create_model

class DogBreedPredictor:
    """Predict dog breeds from images"""
    
    def __init__(
        self,
        model_path: str,
        config_path: str = 'configs/training_config.yaml',
        device: str = 'cuda',
        top_k: int = 5
    ):
        self.device = device
        self.top_k = top_k
        
        # Load config
        from utils.config import Config
        self.config = Config.from_yaml(config_path)
        
        # Load class names
        self.class_names = self._load_class_names()
        
        # Load model
        self.model = self._load_model(model_path)
        
        # Setup transforms
        self.transform = self._create_transform()
        
        # Test Time Augmentation
        self.use_tta = True
        self.tta_transforms = self._create_tta_transforms() if self.use_tta else None
    
    def _load_class_names(self) -> List[str]:
        """Load class names from data directory"""
        try:
            # Try to get from training data directory
            train_dir = self.config.paths.train_dir
            if os.path.exists(train_dir):
                breeds = sorted([
                    d for d in os.listdir(train_dir)
                    if os.path.isdir(os.path.join(train_dir, d))
                ])
                return breeds
        except:
            pass
        
        # Fallback: create generic names
        return [f"breed_{i}" for i in range(self.config.model.num_classes)]
    
    def _load_model(self, model_path: str) -> nn.Module:
        """Load trained model"""
        # Create model architecture
        model = create_model(self.config)
        model = model.to(self.device)
        
        # Load weights
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            elif 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            print(f"Model loaded from {model_path}")
            
            # If EMA weights available, use them
            if 'ema_model_state_dict' in checkpoint:
                print("Using EMA weights for inference")
                model.load_state_dict(checkpoint['ema_model_state_dict'])
        else:
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model.eval()
        return model
    
    def _create_transform(self) -> A.Compose:
        """Create image transformation pipeline"""
        return A.Compose([
            A.Resize(*self.config.augmentation['val'].resize),
            A.CenterCrop(*self.config.augmentation['val'].get('center_crop', 
                       self.config.augmentation['val'].resize)),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    def _create_tta_transforms(self) -> List[A.Compose]:
        """Create Test Time Augmentation transforms"""
        base_size = self.config.augmentation['val'].resize
        crop_size = self.config.augmentation['val'].get('center_crop', base_size)
        
        transforms_list = []
        
        # Original
        transforms_list.append(A.Compose([
            A.Resize(*base_size),
            A.CenterCrop(*crop_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ]))
        
        # Horizontal flip
        transforms_list.append(A.Compose([
            A.Resize(*base_size),
            A.CenterCrop(*crop_size),
            A.HorizontalFlip(p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ]))
        
        # Different crops
        transforms_list.append(A.Compose([
            A.Resize(*base_size),
            A.RandomCrop(*crop_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ]))
        
        # Slightly different brightness/contrast
        transforms_list.append(A.Compose([
            A.Resize(*base_size),
            A.CenterCrop(*crop_size),
            A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=1.0),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ]))
        
        return transforms_list
    
    def preprocess_image(self, image: Union[str, np.ndarray, Image.Image]) -> torch.Tensor:
        """Preprocess image for model input"""
        # Load image if path provided
        if isinstance(image, str):
            if not os.path.exists(image):
                raise FileNotFoundError(f"Image not found: {image}")
            image = cv2.imread(image)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif isinstance(image, Image.Image):
            image = np.array(image)
            if len(image.shape) == 2:  # Grayscale
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 4:  # RGBA
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        
        # Ensure 3 channels
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        # Apply transform
        augmented = self.transform(image=image)
        image_tensor = augmented['image']
        
        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0)
        
        return image_tensor.to(self.device)
    
    def predict(self, image: Union[str, np.ndarray, Image.Image], 
                use_tta: bool = None) -> Dict[str, List[Tuple[str, float]]]:
        """
        Predict dog breed from image
        
        Returns:
            Dictionary with 'predictions' list of (breed, probability) tuples
        """
        if use_tta is None:
            use_tta = self.use_tta
        
        # Single prediction without TTA
        if not use_tta or self.tta_transforms is None:
            image_tensor = self.preprocess_image(image)
            
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = F.softmax(outputs, dim=1)
                top_probs, top_indices = torch.topk(probabilities, self.top_k)
            
            # Convert to lists
            top_probs = top_probs.cpu().numpy()[0]
            top_indices = top_indices.cpu().numpy()[0]
            
            predictions = []
            for prob, idx in zip(top_probs, top_indices):
                breed = self.class_names[idx] if idx < len(self.class_names) else f"breed_{idx}"
                predictions.append((breed, float(prob)))
            
            return {'predictions': predictions}
        
        # Test Time Augmentation
        else:
            all_probs = []
            
            for tta_transform in self.tta_transforms:
                # Preprocess with current TTA transform
                if isinstance(image, str):
                    img = cv2.imread(image)
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                elif isinstance(image, np.ndarray):
                    img = image.copy()
                elif isinstance(image, Image.Image):
                    img = np.array(image)
                
                augmented = tta_transform(image=img)
                image_tensor = augmented['image'].unsqueeze(0).to(self.device)
                
                # Predict
                with torch.no_grad():
                    outputs = self.model(image_tensor)
                    probabilities = F.softmax(outputs, dim=1)
                    all_probs.append(probabilities.cpu().numpy())
            
            # Average probabilities
            avg_probs = np.mean(all_probs, axis=0)[0]
            
            # Get top predictions
            top_indices = np.argsort(avg_probs)[-self.top_k:][::-1]
            top_probs = avg_probs[top_indices]
            
            predictions = []
            for prob, idx in zip(top_probs, top_indices):
                breed = self.class_names[idx] if idx < len(self.class_names) else f"breed_{idx}"
                predictions.append((breed, float(prob)))
            
            return {'predictions': predictions}
    
    def predict_batch(self, image_paths: List[str], 
                      batch_size: int = 32) -> List[Dict[str, List[Tuple[str, float]]]]:
        """Predict multiple images in batches"""
        all_predictions = []
        
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i:i + batch_size]
            batch_images = []
            
            # Load and preprocess batch
            for path in batch_paths:
                image = cv2.imread(path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                augmented = self.transform(image=image)
                batch_images.append(augmented['image'])
            
            # Stack batch
            batch_tensor = torch.stack(batch_images).to(self.device)
            
            # Predict
            with torch.no_grad():
                outputs = self.model(batch_tensor)
                probabilities = F.softmax(outputs, dim=1)
                top_probs, top_indices = torch.topk(probabilities, self.top_k)
            
            # Convert to predictions
            for j in range(len(batch_paths)):
                predictions = []
                for k in range(self.top_k):
                    idx = top_indices[j][k].item()
                    prob = top_probs[j][k].item()
                    breed = self.class_names[idx] if idx < len(self.class_names) else f"breed_{idx}"
                    predictions.append((breed, prob))
                
                all_predictions.append({
                    'image_path': batch_paths[j],
                    'predictions': predictions
                })
            
            print(f"Processed {min(i + batch_size, len(image_paths))}/{len(image_paths)} images")
        
        return all_predictions
    
    def get_feature_maps(self, image: Union[str, np.ndarray]) -> np.ndarray:
        """Extract feature maps for visualization"""
        image_tensor = self.preprocess_image(image)
        
        with torch.no_grad():
            features = self.model.get_feature_maps(image_tensor)
        
        return features.cpu().numpy()
    
    def save_predictions(self, predictions: List[Dict], output_file: str):
        """Save predictions to JSON file"""
        import json
        
        with open(output_file, 'w') as f:
            json.dump(predictions, f, indent=2)
        
        print(f"Predictions saved to {output_file}")
    
    def create_confidence_report(self, predictions: List[Dict]) -> str:
        """Create a text report of predictions"""
        report = []
        
        for i, pred_dict in enumerate(predictions):
            if 'image_path' in pred_dict:
                report.append(f"Image: {os.path.basename(pred_dict['image_path'])}")
            else:
                report.append(f"Image #{i + 1}")
            
            for j, (breed, prob) in enumerate(pred_dict['predictions']):
                report.append(f"  {j + 1}. {breed}: {prob:.2%}")
            
            report.append("")  # Empty line
        
        return "\n".join(report)

class EnsemblePredictor:
    """Ensemble of multiple models for better predictions"""
    
    def __init__(self, model_paths: List[str], config_path: str = 'configs/training_config.yaml'):
        self.predictors = []
        
        for model_path in model_paths:
            predictor = DogBreedPredictor(model_path, config_path)
            self.predictors.append(predictor)
        
        print(f"Loaded {len(self.predictors)} models for ensemble")
    
    def predict(self, image: Union[str, np.ndarray, Image.Image]) -> Dict[str, List[Tuple[str, float]]]:
        """Predict using ensemble"""
        all_predictions = []
        
        for predictor in self.predictors:
            pred = predictor.predict(image, use_tta=False)
            all_predictions.append(pred['predictions'])
        
        # Combine predictions
        combined_probs = {}
        
        for pred_list in all_predictions:
            for breed, prob in pred_list:
                if breed in combined_probs:
                    combined_probs[breed] += prob
                else:
                    combined_probs[breed] = prob
        
        # Average probabilities
        for breed in combined_probs:
            combined_probs[breed] /= len(self.predictors)
        
        # Sort by probability
        sorted_predictions = sorted(combined_probs.items(), key=lambda x: x[1], reverse=True)
        
        return {'predictions': sorted_predictions[:5]}

def load_predictor(model_checkpoint: str = None):
    """Convenience function to load predictor"""
    if model_checkpoint is None:
        # Find latest checkpoint
        import glob
        checkpoints = glob.glob('./checkpoints/*.pth')
        if checkpoints:
            checkpoints.sort(key=os.path.getmtime, reverse=True)
            model_checkpoint = checkpoints[0]
            print(f"Using latest checkpoint: {model_checkpoint}")
        else:
            raise FileNotFoundError("No checkpoints found")
    
    return DogBreedPredictor(model_checkpoint)

if __name__ == "__main__":
    # Example usage
    predictor = load_predictor()
    
    # Predict single image
    result = predictor.predict("test_dog.jpg")
    
    print("Predictions:")
    for breed, prob in result['predictions']:
        print(f"  {breed}: {prob:.2%}")