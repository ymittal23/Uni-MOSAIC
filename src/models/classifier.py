"""
Classification head for downstream evaluation.
"""

import torch
import torch.nn as nn
from typing import Optional, Tuple


class LinearClassifier(nn.Module):
    """
    Linear classifier for evaluation.
    Used for linear probing (frozen encoder).
    """
    
    def __init__(
        self,
        embed_dim: int = 768,
        num_classes: int = 10,
        dropout: float = 0.0
    ):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


class MLPClassifier(nn.Module):
    """
    MLP classifier for fine-tuning evaluation.
    """
    
    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 512,
        num_classes: int = 10,
        dropout: float = 0.1
    ):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


class MOSAICClassifier(nn.Module):
    """
    Full MOSAIC model with classification head for downstream tasks.
    Supports both optical-only and SAR-only inference.
    """
    
    def __init__(
        self,
        encoder: nn.Module,
        num_classes: int = 10,
        embed_dim: int = 768,
        classifier_type: str = 'linear',
        hidden_dim: int = 512,
        dropout: float = 0.1,
        freeze_encoder: bool = True,
        modality: str = 'optical'  # 'optical', 'sar', or 'both'
    ):
        """
        Args:
            encoder: Pretrained MOSAIC encoder
            num_classes: Number of output classes
            embed_dim: Encoder embedding dimension
            classifier_type: 'linear' or 'mlp'
            hidden_dim: Hidden dimension for MLP classifier
            dropout: Dropout rate
            freeze_encoder: Whether to freeze encoder weights
            modality: Which modality to use for classification
        """
        super().__init__()
        
        self.encoder = encoder
        self.modality = modality
        self.freeze_encoder = freeze_encoder
        
        # Freeze encoder if specified
        if freeze_encoder:
            for param in self.encoder.parameters():
                param.requires_grad = False
        
        # Classification head
        if classifier_type == 'linear':
            self.classifier = LinearClassifier(embed_dim, num_classes, dropout)
        else:
            self.classifier = MLPClassifier(embed_dim, hidden_dim, num_classes, dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        modality: Optional[str] = None
    ) -> torch.Tensor:
        """
        Forward pass for classification.
        
        Args:
            x: Input image (B, C, H, W)
            modality: Override default modality ('optical' or 'sar')
            
        Returns:
            Logits (B, num_classes)
        """
        mod = modality or self.modality
        
        # Get features from encoder
        if self.freeze_encoder:
            with torch.no_grad():
                if mod == 'optical':
                    features = self.encoder.encode_optical(x)
                elif mod == 'sar':
                    features = self.encoder.encode_sar(x)
                else:
                    raise ValueError(f"Unknown modality: {mod}")
        else:
            if mod == 'optical':
                features = self.encoder.encode_optical(x)
            elif mod == 'sar':
                features = self.encoder.encode_sar(x)
            else:
                raise ValueError(f"Unknown modality: {mod}")
        
        # Classify
        logits = self.classifier(features)
        return logits
    
    def get_features(self, x: torch.Tensor, modality: Optional[str] = None) -> torch.Tensor:
        """Get features without classification."""
        mod = modality or self.modality
        
        with torch.no_grad():
            if mod == 'optical':
                features = self.encoder.encode_optical(x)
            elif mod == 'sar':
                features = self.encoder.encode_sar(x)
            else:
                raise ValueError(f"Unknown modality: {mod}")
        
        return features


def load_mosaic_classifier(
    checkpoint_path: str,
    num_classes: int = 10,
    classifier_type: str = 'linear',
    freeze_encoder: bool = True,
    modality: str = 'optical',
    device: str = 'cuda'
) -> Tuple[MOSAICClassifier, dict]:
    """
    Load pretrained MOSAIC model and add classification head.
    
    Args:
        checkpoint_path: Path to pretrained checkpoint
        num_classes: Number of output classes
        classifier_type: 'linear' or 'mlp'
        freeze_encoder: Whether to freeze encoder
        modality: Modality to use for classification
        device: Device to load model on
        
    Returns:
        MOSAICClassifier model and checkpoint dict
    """
    import sys
    sys.path.append('.')
    from src.models.mosaic import create_mosaic
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Get model config from checkpoint
    config = checkpoint.get('config', {})
    model_config = config.get('model', {})
    
    # Determine model size and embed_dim
    model_size = model_config.get('size', 'base')
    embed_dim = 768 if model_size == 'base' else (1024 if model_size == 'large' else 384)
    
    # Get optical channels from config (default 12 for MS-12)
    data_config = config.get('data', {})
    optical_channels = data_config.get('optical_channels', 12)
    
    # Create base model using factory function
    base_model = create_mosaic(
        model_size=model_size,
        img_size=model_config.get('img_size', 224),
        proj_dim=model_config.get('proj_dim', 512),
        use_checkpoint=False,  # Disable for inference
        pretrained_optical=False,  # We're loading from checkpoint
        with_miacl=False,  # Not needed for classification
        optical_channels=optical_channels
    )
    
    # Load weights (allow missing keys since we don't have MIACL)
    base_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    
    # Create a simple wrapper that exposes encode_sar and encode_optical
    class EncoderWrapper(nn.Module):
        def __init__(self, mosaic_model):
            super().__init__()
            self.sar_encoder = mosaic_model.sar_encoder
            self.optical_encoder = mosaic_model.optical_encoder
            self.embed_dim = mosaic_model.optical_embed_dim
            
        def encode_sar(self, x):
            features = self.sar_encoder(x)
            return features[:, 0]  # CLS token
            
        def encode_optical(self, x):
            features = self.optical_encoder(x)
            return features[:, 0]  # CLS token
    
    encoder = EncoderWrapper(base_model)
    
    # Create classifier
    classifier = MOSAICClassifier(
        encoder=encoder,
        num_classes=num_classes,
        embed_dim=embed_dim,
        classifier_type=classifier_type,
        freeze_encoder=freeze_encoder,
        modality=modality
    )
    
    return classifier.to(device), checkpoint


if __name__ == '__main__':
    # Test classifier
    from src.models.encoder import SAR2OptEncoder
    
    encoder = SAR2OptEncoder()
    classifier = MOSAICClassifier(
        encoder=encoder,
        num_classes=10,
        freeze_encoder=True,
        modality='optical'
    )
    
    # Test forward
    x = torch.randn(2, 3, 224, 224)  # Optical input (RGB)
    logits = classifier(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {logits.shape}")

