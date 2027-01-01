"""
EuroSAT Dataset for downstream evaluation.
10-class land cover classification from Sentinel-2 imagery.

Supports:
  - RGB (3-band) from torchvision.datasets.EuroSAT  (JPEGs)
  - MS-13 / MS-12 (multispectral) from EuroSAT GeoTIFF files

When optical_channels=12, loads the 13-band GeoTIFF and drops B10 cirrus
(index 10) to produce a 12-band tensor, consistent with pretraining.
"""

import os
import glob
from typing import Optional, Tuple, List, Dict
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms as T
import numpy as np
from collections import defaultdict

try:
    import tifffile
    TIFFFILE_AVAILABLE = True
except ImportError:
    TIFFFILE_AVAILABLE = False

try:
    from torchvision.datasets import EuroSAT
    EUROSAT_RGB_AVAILABLE = True
except ImportError:
    EUROSAT_RGB_AVAILABLE = False

# Same band indices as in sen12ms.py (12 bands, B10 excluded)
S2_BANDS_12 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]


class EuroSATDataset(Dataset):
    """
    EuroSAT dataset wrapper for MOSAIC evaluation.
    
    Supports both RGB (3-channel JPEG via torchvision) and multispectral
    (12-band GeoTIFF) modes.
    
    Classes:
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
        optical_channels: int = 12,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        use_augmentation: bool = True,
        seed: int = 42
    ):
        """
        Args:
            root_dir: Path to EuroSAT data directory
            split: 'train', 'val', or 'test'
            image_size: Output image size
            optical_channels: 3 for RGB, 12 for MS-12
            train_ratio: Fraction of data for training
            val_ratio: Fraction of data for validation
            use_augmentation: Whether to apply data augmentation (train only)
            seed: Random seed for reproducible splits
        """
        self.root_dir = root_dir
        self.split = split
        self.image_size = image_size
        self.optical_channels = optical_channels
        self.use_augmentation = use_augmentation and split == 'train'
        
        if optical_channels == 3:
            self._init_rgb(root_dir, split, train_ratio, val_ratio, seed)
        else:
            self._init_ms(root_dir, split, train_ratio, val_ratio, seed)
    
    def _init_rgb(self, root_dir, split, train_ratio, val_ratio, seed):
        """Initialize using RGB JPEG data via torchvision."""
        self.mode = 'rgb'
        self.dataset = EuroSAT(root=root_dir, download=False)
        
        np.random.seed(seed)
        indices = np.random.permutation(len(self.dataset))
        
        n_train = int(len(self.dataset) * train_ratio)
        n_val = int(len(self.dataset) * val_ratio)
        
        if split == 'train':
            self.indices = indices[:n_train]
        elif split == 'val':
            self.indices = indices[n_train:n_train + n_val]
        else:
            self.indices = indices[n_train + n_val:]
        
        # Transforms for RGB
        # No ImageNet normalization: pretraining uses /10000 scaling to [0, 1]
        # ToTensor() already converts PIL [0, 255] -> [0, 1]
        if self.use_augmentation:
            self.transform = T.Compose([
                T.Resize((self.image_size, self.image_size)),
                T.RandomHorizontalFlip(),
                T.RandomVerticalFlip(),
                T.RandomRotation(15),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                T.ToTensor(),
            ])
        else:
            self.transform = T.Compose([
                T.Resize((self.image_size, self.image_size)),
                T.ToTensor(),
            ])
    
    def _init_ms(self, root_dir, split, train_ratio, val_ratio, seed):
        """Initialize using multispectral GeoTIFF data."""
        self.mode = 'ms'
        assert TIFFFILE_AVAILABLE, "tifffile required for multispectral EuroSAT"
        
        # Find the multispectral data directory
        # EuroSAT-MS is organized as: root/EuroSATallBands/<ClassName>/<file>.tif
        # or root/ds/images/remote_sensing/otherDatasets/sentinel_2/tif/<ClassName>/<file>.tif
        ms_dir = None
        candidates = [
            os.path.join(root_dir, 'EuroSATallBands'),
            os.path.join(root_dir, 'EuroSAT_MS'),
            os.path.join(root_dir, 'eurosat_ms'),
            os.path.join(root_dir, 'ds', 'images', 'remote_sensing', 'otherDatasets', 'sentinel_2', 'tif'),
        ]
        for cand in candidates:
            if os.path.isdir(cand):
                # Check if it has class subfolders
                if any(os.path.isdir(os.path.join(cand, c)) for c in self.CLASSES):
                    ms_dir = cand
                    break
        
        if ms_dir is None:
            raise FileNotFoundError(
                f"Could not find multispectral EuroSAT data in {root_dir}. "
                f"Looked in: {candidates}. "
                f"Please download EuroSAT-MS and place it in one of those locations."
            )
        
        self.ms_dir = ms_dir
        
        # Build sample list: (path, label)
        self.samples = []
        for label_idx, class_name in enumerate(self.CLASSES):
            class_dir = os.path.join(ms_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            tif_files = sorted(glob.glob(os.path.join(class_dir, '*.tif')))
            for f in tif_files:
                self.samples.append((f, label_idx))
        
        # Create reproducible splits
        np.random.seed(seed)
        indices = np.random.permutation(len(self.samples))
        
        n_train = int(len(self.samples) * train_ratio)
        n_val = int(len(self.samples) * val_ratio)
        
        if split == 'train':
            self.indices = indices[:n_train]
        elif split == 'val':
            self.indices = indices[n_train:n_train + n_val]
        else:
            self.indices = indices[n_train + n_val:]
    
    def __len__(self) -> int:
        return len(self.indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        real_idx = self.indices[idx]
        
        if self.mode == 'rgb':
            image, label = self.dataset[real_idx]
            image = self.transform(image)
            return image, label
        else:
            path, label = self.samples[real_idx]
            img = tifffile.imread(path).astype(np.float32)  # (H, W, 13)
            
            # Transpose to (C, H, W) if needed
            if len(img.shape) == 3 and img.shape[2] < img.shape[0]:
                img = np.transpose(img, (2, 0, 1))  # (13, H, W)
            
            # Select 12 bands (drop B10 cirrus at index 10)
            if img.shape[0] >= 13:
                img = img[S2_BANDS_12]  # (12, H, W)
            
            # Normalize: Sentinel-2 reflectance typically in [0, 10000]
            img = np.clip(img / 10000.0, 0, 1)
            
            # Resize to target size
            if img.shape[1] != self.image_size or img.shape[2] != self.image_size:
                import cv2
                # Resize each channel
                resized = np.zeros((img.shape[0], self.image_size, self.image_size), dtype=np.float32)
                for c in range(img.shape[0]):
                    resized[c] = cv2.resize(img[c], (self.image_size, self.image_size),
                                            interpolation=cv2.INTER_LINEAR)
                img = resized
            
            img_tensor = torch.from_numpy(img)
            
            # Augmentation (spatial only, no color jitter for MS)
            if self.use_augmentation:
                if torch.rand(1).item() > 0.5:
                    img_tensor = torch.flip(img_tensor, [2])  # hflip
                if torch.rand(1).item() > 0.5:
                    img_tensor = torch.flip(img_tensor, [1])  # vflip
            
            return img_tensor, label
    
    @property
    def num_classes(self) -> int:
        return len(self.CLASSES)
    
    @property
    def class_names(self) -> List[str]:
        return self.CLASSES


def create_few_shot_dataset(
    dataset: EuroSATDataset,
    n_shots: int,
    seed: int = 42
) -> Subset:
    """
    Create a few-shot subset of the dataset.
    
    Args:
        dataset: Full EuroSAT dataset
        n_shots: Number of samples per class
        seed: Random seed for reproducibility
        
    Returns:
        Subset with n_shots samples per class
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
            selected = indices  # Use all available if less than n_shots
        else:
            selected = np.random.choice(indices, n_shots, replace=False).tolist()
        selected_indices.extend(selected)
    
    return Subset(dataset, selected_indices)


def get_eurosat_dataloaders(
    root_dir: str,
    batch_size: int = 32,
    image_size: int = 224,
    num_workers: int = 4,
    optical_channels: int = 12,
    few_shot: Optional[int] = None,
    seed: int = 42
) -> Dict[str, DataLoader]:
    """
    Get EuroSAT dataloaders for train/val/test.
    
    Args:
        root_dir: Path to EuroSAT data
        batch_size: Batch size
        image_size: Image size
        num_workers: DataLoader workers
        optical_channels: 3 for RGB, 12 for MS-12
        few_shot: If set, use few-shot training with N samples per class
        seed: Random seed
        
    Returns:
        Dictionary with 'train', 'val', 'test' dataloaders
    """
    train_dataset = EuroSATDataset(
        root_dir=root_dir,
        split='train',
        image_size=image_size,
        optical_channels=optical_channels,
        use_augmentation=True,
        seed=seed
    )
    
    val_dataset = EuroSATDataset(
        root_dir=root_dir,
        split='val',
        image_size=image_size,
        optical_channels=optical_channels,
        use_augmentation=False,
        seed=seed
    )
    
    test_dataset = EuroSATDataset(
        root_dir=root_dir,
        split='test',
        image_size=image_size,
        optical_channels=optical_channels,
        use_augmentation=False,
        seed=seed
    )
    
    # Apply few-shot if specified
    if few_shot is not None:
        train_dataset = create_few_shot_dataset(train_dataset, few_shot, seed)
    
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
    loaders = get_eurosat_dataloaders(
        root_dir='data/eurosat',
        batch_size=32,
        few_shot=None
    )
    
    print(f"Train samples: {len(loaders['train'].dataset)}")
    print(f"Val samples: {len(loaders['val'].dataset)}")
    print(f"Test samples: {len(loaders['test'].dataset)}")
    
    # Test few-shot
    loaders_5shot = get_eurosat_dataloaders(
        root_dir='data/eurosat',
        batch_size=32,
        few_shot=5
    )
    print(f"\n5-shot train samples: {len(loaders_5shot['train'].dataset)}")
    
    # Check a batch
    images, labels = next(iter(loaders['train']))
    print(f"\nBatch shape: {images.shape}")
    print(f"Labels: {labels[:10]}")






