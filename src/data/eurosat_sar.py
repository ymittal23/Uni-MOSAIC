"""
EuroSAT-SAR Dataset for SAR downstream evaluation.
Same 10 classes as EuroSAT but using Sentinel-1 SAR (VV+VH) instead of optical.
"""

import os
from typing import Optional, Tuple, List, Dict
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as T
from PIL import Image
import numpy as np
from collections import defaultdict


class EuroSATSARDataset(Dataset):
    """
    EuroSAT-SAR dataset wrapper for MOSAIC SAR evaluation.
    
    Classes (same as EuroSAT optical):
        0: AnnualCrop
        1: Forest
        2: HerbaceousVegetation
        3: Highway
        4: Industrial
        5: Pasture
        6: PermanentCrop
        7: Residential
        8: River
        9: SeaLake
    """
    
    CLASSES = [
        'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway',
        'Industrial', 'Pasture', 'PermanentCrop', 'Residential',
        'River', 'SeaLake'
    ]
    
    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        image_size: int = 224,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        use_augmentation: bool = True,
        seed: int = 42
    ):
        """
        Args:
            root_dir: Path to EuroSAT-SAR data directory (containing class folders)
            split: 'train', 'val', or 'test'
            image_size: Output image size
            train_ratio: Fraction of data for training
            val_ratio: Fraction of data for validation
            use_augmentation: Whether to apply data augmentation (train only)
            seed: Random seed for reproducible splits
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.image_size = image_size
        self.use_augmentation = use_augmentation and split == 'train'
        
        # Build sample list
        self.samples = []
        for class_idx, class_name in enumerate(self.CLASSES):
            class_dir = self.root_dir / class_name
            if class_dir.exists():
                for img_file in sorted(class_dir.glob('*.tif')):
                    self.samples.append((str(img_file), class_idx))
        
        if len(self.samples) == 0:
            raise ValueError(f"No samples found in {root_dir}. Expected folders: {self.CLASSES}")
        
        # Create reproducible train/val/test splits
        np.random.seed(seed)
        indices = np.random.permutation(len(self.samples))
        
        n_train = int(len(self.samples) * train_ratio)
        n_val = int(len(self.samples) * val_ratio)
        
        if split == 'train':
            self.indices = indices[:n_train]
        elif split == 'val':
            self.indices = indices[n_train:n_train + n_val]
        else:  # test
            self.indices = indices[n_train + n_val:]
        
        # Transforms for SAR data
        # SAR images are 2-channel (VV, VH) - we need to handle this properly
        self.resize = T.Resize((image_size, image_size))
        
    def _load_sar_image(self, path: str) -> torch.Tensor:
        """Load SAR image (2 channels: VV, VH).
        
        Preprocessing matches pretraining (Sen12MS-CR):
        SAR values are in dB, clipped to [-25, 0] and linearly rescaled to [0, 1].
        """
        try:
            import tifffile
            img = tifffile.imread(path)
        except ImportError:
            # Fallback to PIL if tifffile not available
            img = np.array(Image.open(path))
        
        # Handle different shapes
        if img.ndim == 2:
            # Single channel, duplicate
            img = np.stack([img, img], axis=0)
        elif img.ndim == 3:
            if img.shape[0] == 2:
                # Already (C, H, W)
                pass
            elif img.shape[2] == 2:
                # (H, W, C) -> (C, H, W)
                img = np.transpose(img, (2, 0, 1))
            else:
                # Take first 2 channels
                img = img[:2] if img.shape[0] >= 2 else np.transpose(img, (2, 0, 1))[:2]
        
        # Convert to float
        img = img.astype(np.float32)
        
        # Normalize SAR: clip to [-25, 0] dB, rescale to [0, 1]
        # Same as pretraining (Sen12MS-CR)
        img = np.clip((img + 25) / 25, 0, 1)
        
        img = torch.from_numpy(img)
        
        return img
    
    def _augment(self, img: torch.Tensor) -> torch.Tensor:
        """Apply augmentation to SAR image."""
        # Random horizontal flip
        if torch.rand(1) > 0.5:
            img = torch.flip(img, dims=[2])
        
        # Random vertical flip
        if torch.rand(1) > 0.5:
            img = torch.flip(img, dims=[1])
        
        # Random 90 degree rotation
        k = torch.randint(0, 4, (1,)).item()
        if k > 0:
            img = torch.rot90(img, k, dims=[1, 2])
        
        return img
    
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        real_idx = self.indices[idx]
        path, label = self.samples[real_idx]
        
        # Load and preprocess
        img = self._load_sar_image(path)
        
        # Resize
        img = self.resize(img.unsqueeze(0)).squeeze(0)
        
        # Augment
        if self.use_augmentation:
            img = self._augment(img)
        
        return img, label
    
    @property
    def num_classes(self) -> int:
        return len(self.CLASSES)
    
    @property
    def class_names(self) -> List[str]:
        return self.CLASSES


def create_few_shot_sar_dataset(
    dataset: EuroSATSARDataset,
    n_shots: int,
    seed: int = 42
) -> Subset:
    """
    Create a few-shot subset of the SAR dataset.
    """
    np.random.seed(seed)
    
    # Group indices by class
    class_indices = defaultdict(list)
    for i in range(len(dataset)):
        _, label = dataset[i]
        class_indices[label].append(i)
    
    # Sample n_shots from each class
    selected_indices = []
    for label in range(dataset.num_classes):
        indices = class_indices[label]
        if len(indices) < n_shots:
            selected = indices
        else:
            selected = np.random.choice(indices, n_shots, replace=False).tolist()
        selected_indices.extend(selected)
    
    return Subset(dataset, selected_indices)


def get_eurosat_sar_dataloaders(
    root_dir: str,
    batch_size: int = 32,
    image_size: int = 224,
    num_workers: int = 4,
    few_shot: Optional[int] = None,
    seed: int = 42
) -> Dict[str, DataLoader]:
    """
    Get EuroSAT-SAR dataloaders for train/val/test.
    """
    train_dataset = EuroSATSARDataset(
        root_dir=root_dir,
        split='train',
        image_size=image_size,
        use_augmentation=True,
        seed=seed
    )
    
    val_dataset = EuroSATSARDataset(
        root_dir=root_dir,
        split='val',
        image_size=image_size,
        use_augmentation=False,
        seed=seed
    )
    
    test_dataset = EuroSATSARDataset(
        root_dir=root_dir,
        split='test',
        image_size=image_size,
        use_augmentation=False,
        seed=seed
    )
    
    # Apply few-shot if specified
    if few_shot is not None:
        train_dataset = create_few_shot_sar_dataset(train_dataset, few_shot, seed)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }


if __name__ == '__main__':
    # Test the dataset
    root_dir = 'data/eurosat_sar/EuroSAT-SAR'
    
    loaders = get_eurosat_sar_dataloaders(
        root_dir=root_dir,
        batch_size=32,
        few_shot=None
    )
    
    print(f"Train samples: {len(loaders['train'].dataset)}")
    print(f"Val samples: {len(loaders['val'].dataset)}")
    print(f"Test samples: {len(loaders['test'].dataset)}")
    
    # Check a batch
    images, labels = next(iter(loaders['train']))
    print(f"\nBatch shape: {images.shape}")  # Should be (32, 2, 224, 224)
    print(f"Labels: {labels[:5]}")
    print(f"Image stats - min: {images.min():.3f}, max: {images.max():.3f}, mean: {images.mean():.3f}")






