import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
import timm
from typing import Optional, List
import math

class AdaptiveConcatPool2d(nn.Module):
    """Adaptive concatenation pooling"""
    def __init__(self, size=1):
        super().__init__()
        self.ap = nn.AdaptiveAvgPool2d(size)
        self.mp = nn.AdaptiveMaxPool2d(size)
        
    def forward(self, x):
        return torch.cat([self.mp(x), self.ap(x)], 1)

class GeM(nn.Module):
    """Generalized Mean Pooling"""
    def __init__(self, p=3, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps
        
    def forward(self, x):
        return F.adaptive_avg_pool2d(x.clamp(min=self.eps).pow(self.p), (1, 1)).pow(1./self.p)
    
    def __repr__(self):
        return self.__class__.__name__ + f"(p={self.p.data.tolist()[0]:.4f}, eps={self.eps})"

class DogBreedClassifier(nn.Module):
    """Advanced dog breed classifier with multiple pooling strategies"""
    
    def __init__(
        self,
        model_name: str = "efficientnet_v2_l",
        num_classes: int = 120,
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        fc_hidden_size: int = 1024,
        use_gem: bool = True,
        use_attention: bool = True,
        stochastic_depth: float = 0.2
    ):
        super().__init__()
        
        # Load pretrained backbone
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove classifier
            drop_rate=dropout_rate,
            drop_path_rate=stochastic_depth
        )
        
        # Get feature dimensions
        if "efficientnet" in model_name:
            num_features = self.backbone.num_features
        else:
            num_features = self.backbone.classifier.in_features
        
        # Attention module
        self.use_attention = use_attention
        if use_attention:
            self.channel_attention = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(num_features, num_features // 16, 1),
                nn.ReLU(),
                nn.Conv2d(num_features // 16, num_features, 1),
                nn.Sigmoid()
            )
            
            self.spatial_attention = nn.Sequential(
                nn.Conv2d(num_features, 1, 1),
                nn.Sigmoid()
            )
        
        # Pooling strategies
        self.use_gem = use_gem
        if use_gem:
            self.pool = GeM(p=3)
            pool_features = num_features
        else:
            self.pool = AdaptiveConcatPool2d(1)
            pool_features = num_features * 2
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(pool_features),
            nn.Dropout(dropout_rate),
            nn.Linear(pool_features, fc_hidden_size),
            nn.ReLU(),
            nn.BatchNorm1d(fc_hidden_size),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(fc_hidden_size, num_classes)
        )
        
        # Label smoothing
        self.label_smoothing = 0.1
        
        # Initialize weights
        self._initialize_weights()
        
    def _initialize_weights(self):
        """Initialize classifier weights"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
                
    def forward(self, x, targets=None):
        # Extract features
        features = self.backbone(x)
        
        # Apply attention if enabled
        if self.use_attention:
            channel_weights = self.channel_attention(features)
            spatial_weights = self.spatial_attention(features)
            features = features * channel_weights * spatial_weights
        
        # Apply pooling
        pooled = self.pool(features)
        pooled = pooled.flatten(1)
        
        # Classifier
        logits = self.classifier(pooled)
        
        # Calculate loss if targets provided
        if targets is not None:
            loss = self.calculate_loss(logits, targets)
            return logits, loss
            
        return logits
    
    def calculate_loss(self, logits, targets):
        """Calculate loss with label smoothing"""
        if self.label_smoothing > 0:
            log_probs = F.log_softmax(logits, dim=-1)
            with torch.no_grad():
                # Create smoothed targets
                n_classes = logits.size(-1)
                targets = targets * (1 - self.label_smoothing) + self.label_smoothing / n_classes
            loss = -(targets * log_probs).sum(dim=-1).mean()
        else:
            loss = F.cross_entropy(logits, targets)
        return loss
    
    def get_feature_maps(self, x):
        """Extract feature maps for visualization"""
        return self.backbone(x)

class EnsembleModel(nn.Module):
    """Ensemble of models for better accuracy"""
    
    def __init__(self, model_configs: List[dict]):
        super().__init__()
        self.models = nn.ModuleList([
            DogBreedClassifier(**config) for config in model_configs
        ])
        
    def forward(self, x, targets=None):
        all_logits = []
        all_losses = []
        
        for model in self.models:
            if targets is not None:
                logits, loss = model(x, targets)
                all_losses.append(loss)
            else:
                logits = model(x)
            all_logits.append(logits)
        
        # Average predictions
        avg_logits = torch.stack(all_logits).mean(0)
        
        if targets is not None:
            avg_loss = torch.stack(all_losses).mean()
            return avg_logits, avg_loss
            
        return avg_logits

def create_model(config):
    """Factory function to create model"""
    return DogBreedClassifier(
        model_name=config.model.architecture,
        num_classes=config.model.num_classes,
        pretrained=config.model.pretrained,
        dropout_rate=config.model.dropout_rate,
        fc_hidden_size=config.model.fc_hidden_size,
        stochastic_depth=config.advanced.get('stochastic_depth', 0.0)
    )