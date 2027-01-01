"""
MOSAIC - Sen12MS-CR Dataset Loader for Contrastive Pretraining

Loads SAR-Optical pairs from Sen12MS-CR dataset for cross-modal contrastive learning.

Sentinel-2 band ordering in Sen12MS-CR GeoTIFFs (13 bands):
  0: B1  (Coastal aerosol, 60m)
  1: B2  (Blue, 10m)
  2: B3  (Green, 10m)
  3: B4  (Red, 10m)
  4: B5  (Red Edge 1, 20m)
  5: B6  (Red Edge 2, 20m)
  6: B7  (Red Edge 3, 20m)
  7: B8  (NIR, 10m)
  8: B8A (NIR narrow, 20m)
  9: B9  (Water vapour, 60m)
 10: B10 (Cirrus, 60m)         <-- EXCLUDED
 11: B11 (SWIR 1, 20m)
 12: B12 (SWIR 2, 20m)

We use 12 bands (all except B10 cirrus), following CROMA.
All bands are already co-registered to the same pixel grid (256x256) in Sen12MS-CR.
"""

import os
import glob
import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, Dict, List
import cv2

try:
    import tifffile
    TIFFFILE_AVAILABLE = True
except ImportError:
    TIFFFILE_AVAILABLE = False
    print("Warning: tifffile not available")

# Indices of the 12 Sentinel-2 bands to keep (excluding B10 cirrus at index 10)
S2_BANDS_12 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]

# After selection, the 12-band index mapping is:
#  0: B1,  1: B2(Blue),  2: B3(Green),  3: B4(Red),
#  4: B5,  5: B6,  6: B7,  7: B8(NIR),
#  8: B8A, 9: B9, 10: B11(SWIR1), 11: B12(SWIR2)
S2_BLUE_IDX = 1
S2_GREEN_IDX = 2
S2_RED_IDX = 3
S2_NIR_IDX = 7


SEASON_ROI_MAP = {
    'spring': 'ROIs1158',
    'summer': 'ROIs1868',
    'fall':   'ROIs1970',
    'winter': 'ROIs2017',
}

ALL_SEASONS = list(SEASON_ROI_MAP.keys())


class Sen12MSCRDataset(Dataset):
    """
    Sen12MS-CR Dataset for Contrastive Pretraining.
    
    Each sample contains paired:
    - SAR image (Sentinel-1 VV + VH, 2 channels)
    - Optical image (Sentinel-2, 12 multispectral bands excluding B10 cirrus)
    
    For contrastive learning, we treat same-location SAR-Optical as positive pairs.
    Supports season='all' to concatenate data from all 4 seasons.
    """
    
    def __init__(
        self,
        root_dir: str,
        split: str = 'train',
        image_size: int = 224,
        optical_channels: int = 12,
        train_ratio: float = 0.8,
        val_ratio: float = 0.1,
        season: str = 'spring',
        use_augmentation: bool = True,
        use_clean_optical: bool = True,
        seed: int = 42
    ):
        """
        Args:
            root_dir: Path to Sen12MS-CR data directory
            split: 'train', 'val', or 'test'
            image_size: Target image size (will resize)
            optical_channels: Number of optical channels (12 for full MS, 3 for RGB)
            train_ratio: Fraction for training
            val_ratio: Fraction for validation
            season: 'spring', 'summer', 'fall', 'winter', or 'all' (concatenate all)
            use_augmentation: Whether to apply augmentation
            use_clean_optical: Use clean optical (True) or cloudy (False)
            seed: Random seed for reproducibility
        """
        self.root_dir = root_dir
        self.split = split
        self.image_size = image_size
        self.optical_channels = optical_channels
        self.use_augmentation = use_augmentation and (split == 'train')
        self.season = season
        self.use_clean_optical = use_clean_optical
        
        # Build file lists
        self.samples = self._build_sample_list()
        
        # Split data
        n_samples = len(self.samples)
        n_train = int(n_samples * train_ratio)
        n_val = int(n_samples * val_ratio)
        
        # Shuffle with fixed seed
        random.seed(seed)
        random.shuffle(self.samples)
        
        if split == 'train':
            self.samples = self.samples[:n_train]
        elif split == 'val':
            self.samples = self.samples[n_train:n_train + n_val]
        else:  # test
            self.samples = self.samples[n_train + n_val:]
        
        print(f"Sen12MS-CR {split}: {len(self.samples)} samples (season={season})")
    
    def _build_sample_list_for_season(self, season: str) -> List[Dict]:
        """Build list of SAR-Optical sample pairs for a single season."""
        samples = []
        roi_prefix = SEASON_ROI_MAP[season]
        
        sar_pattern = os.path.join(
            self.root_dir,
            f'{roi_prefix}_{season}_s1',
            's1_*',
            f'{roi_prefix}_{season}_s1_*_p*.tif'
        )
        sar_files = glob.glob(sar_pattern)
        
        if len(sar_files) == 0:
            print(f"Warning: No SAR files found for {season} at {sar_pattern}")
            return samples
        
        for sar_path in sar_files:
            basename = os.path.basename(sar_path)
            parts = basename.replace('.tif', '').split('_')
            
            if len(parts) >= 5:
                roi_id = parts[3]
                patch_id = parts[4]
                
                if self.use_clean_optical:
                    optical_dir = f'{roi_prefix}_{season}_s2'
                    optical_subdir = f's2_{roi_id}'
                    optical_fname = f'{roi_prefix}_{season}_s2_{roi_id}_{patch_id}.tif'
                else:
                    optical_dir = f'{roi_prefix}_{season}_s2_cloudy'
                    optical_subdir = f's2_cloudy_{roi_id}'
                    optical_fname = f'{roi_prefix}_{season}_s2_cloudy_{roi_id}_{patch_id}.tif'
                
                optical_path = os.path.join(
                    self.root_dir, optical_dir, optical_subdir, optical_fname
                )
                
                if os.path.exists(optical_path):
                    samples.append({
                        'sar': sar_path,
                        'optical': optical_path,
                        'roi_id': roi_id,
                        'patch_id': patch_id,
                        'season': season
                    })
        
        print(f"  {season}: {len(samples)} pairs found")
        return samples
    
    def _build_sample_list(self) -> List[Dict]:
        """Build list of SAR-Optical sample pairs (supports 'all' seasons)."""
        seasons = ALL_SEASONS if self.season == 'all' else [self.season]
        samples = []
        for s in seasons:
            samples.extend(self._build_sample_list_for_season(s))
        return samples
    
    def _load_tif(self, path: str, max_channels: Optional[int] = None) -> np.ndarray:
        """Load TIF file."""
        if TIFFFILE_AVAILABLE:
            img = tifffile.imread(path).astype(np.float32)
        else:
            raise RuntimeError("tifffile required for loading TIF files")
        
        # Handle different shapes
        if len(img.shape) == 2:
            img = img[np.newaxis, :, :]
        elif len(img.shape) == 3:
            if img.shape[2] < img.shape[0]:
                img = np.transpose(img, (2, 0, 1))
        
        if max_channels is not None and img.shape[0] > max_channels:
            img = img[:max_channels]
        
        return img
    
    def _normalize_optical(self, img: np.ndarray) -> np.ndarray:
        """Normalize optical image to [0, 1]."""
        # Sentinel-2 reflectance typically in [0, 10000]
        img = np.clip(img / 10000.0, 0, 1)
        return img
    
    def _normalize_sar(self, img: np.ndarray) -> np.ndarray:
        """Normalize SAR image to [0, 1]."""
        # SAR values typically in dB [-25, 0]
        img = np.clip((img + 25) / 25, 0, 1)
        return img
    
    def _resize(self, img: np.ndarray, size: int) -> np.ndarray:
        """Resize image to target size."""
        if img.shape[1] == size and img.shape[2] == size:
            return img
        
        # Transpose to HWC for cv2
        img_hwc = np.transpose(img, (1, 2, 0))
        img_resized = cv2.resize(img_hwc, (size, size), interpolation=cv2.INTER_LINEAR)
        
        if len(img_resized.shape) == 2:
            img_resized = img_resized[:, :, np.newaxis]
        
        return np.transpose(img_resized, (2, 0, 1))
    
    @staticmethod
    def _gaussian_blur(img: np.ndarray, sigma_range=(0.1, 2.0)) -> np.ndarray:
        """Apply Gaussian blur to a CHW numpy array."""
        sigma = random.uniform(*sigma_range)
        ksize = int(np.ceil(sigma * 3)) * 2 + 1
        for c in range(img.shape[0]):
            img[c] = cv2.GaussianBlur(img[c], (ksize, ksize), sigma)
        return img

    @staticmethod
    def _channel_jitter(img: np.ndarray, brightness=0.2, contrast=0.2) -> np.ndarray:
        """Per-channel brightness/contrast jitter for multi-band optical data."""
        for c in range(img.shape[0]):
            b = 1.0 + random.uniform(-brightness, brightness)
            ct = 1.0 + random.uniform(-contrast, contrast)
            mean = img[c].mean()
            img[c] = np.clip(ct * (img[c] - mean) + mean + (b - 1.0), 0, 1)
        return img

    @staticmethod
    def _random_erasing(img: np.ndarray, p=0.25, scale_range=(0.02, 0.15)) -> np.ndarray:
        """Randomly erase a rectangular patch (cutout)."""
        if random.random() > p:
            return img
        h, w = img.shape[1], img.shape[2]
        area = h * w
        target_area = random.uniform(*scale_range) * area
        aspect = random.uniform(0.3, 3.3)
        rh = int(round(np.sqrt(target_area * aspect)))
        rw = int(round(np.sqrt(target_area / aspect)))
        if rh < h and rw < w:
            top = random.randint(0, h - rh)
            left = random.randint(0, w - rw)
            img[:, top:top+rh, left:left+rw] = 0.0
        return img

    def _augment(self, sar: np.ndarray, optical: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply synchronized augmentation to SAR and optical.

        Geometric transforms are applied identically to both modalities.
        Appearance transforms (blur, jitter, erasing) are applied independently
        or to optical only, following SimCLR/DINO best practices.
        """
        # --- Geometric (synchronized) ---
        if random.random() > 0.5:
            sar = np.flip(sar, axis=2).copy()
            optical = np.flip(optical, axis=2).copy()

        if random.random() > 0.5:
            sar = np.flip(sar, axis=1).copy()
            optical = np.flip(optical, axis=1).copy()

        k = random.randint(0, 3)
        if k > 0:
            sar = np.rot90(sar, k, axes=(1, 2)).copy()
            optical = np.rot90(optical, k, axes=(1, 2)).copy()

        # More aggressive random crop [0.5, 1.0] instead of [0.8, 1.0]
        if random.random() > 0.3:
            scale = random.uniform(0.5, 1.0)
            h, w = sar.shape[1], sar.shape[2]
            new_h, new_w = int(h * scale), int(w * scale)

            top = random.randint(0, h - new_h)
            left = random.randint(0, w - new_w)

            sar = sar[:, top:top+new_h, left:left+new_w]
            optical = optical[:, top:top+new_h, left:left+new_w]

            sar = self._resize(sar, self.image_size)
            optical = self._resize(optical, self.image_size)

        # --- Appearance (independent / optical-only) ---
        # Gaussian blur on both modalities
        if random.random() < 0.5:
            sar = self._gaussian_blur(sar.copy())
        if random.random() < 0.5:
            optical = self._gaussian_blur(optical.copy())

        # Channel jitter -- optical only
        if random.random() < 0.4:
            optical = self._channel_jitter(optical.copy())

        # Random erasing on both
        sar = self._random_erasing(sar.copy())
        optical = self._random_erasing(optical.copy())

        return sar, optical
    
    def _extract_rgb(self, optical: np.ndarray) -> np.ndarray:
        """Extract true RGB channels (B4=Red, B3=Green, B2=Blue) from 13-band Sentinel-2.
        
        Band ordering in Sen12MS-CR GeoTIFFs:
            Index 0=B1, 1=B2(Blue), 2=B3(Green), 3=B4(Red), ...
        We select [3, 2, 1] → (Red, Green, Blue) so that channel 0=Red,
        1=Green, 2=Blue — matching standard RGB conventions and the
        VegetationIndexCalculator's 3-channel fallback assumptions.
        """
        if optical.shape[0] >= 4:
            # Select B4(Red), B3(Green), B2(Blue) → standard RGB order
            return optical[[3, 2, 1]]
        elif optical.shape[0] == 3:
            # Already 3 channels, assume RGB order
            return optical
        else:
            return np.repeat(optical, 3, axis=0)[:3]
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        try:
            # Load images
            sar = self._load_tif(sample['sar'], max_channels=2)
            optical = self._load_tif(sample['optical'])
            
            # Normalize
            sar = self._normalize_sar(sar)
            optical = self._normalize_optical(optical)
            
            # Extract channels
            if self.optical_channels == 12:
                # Use all 12 bands (drop B10 cirrus at index 10)
                if optical.shape[0] >= 13:
                    optical = optical[S2_BANDS_12]
                elif optical.shape[0] == 12:
                    pass  # Already 12 bands (B10 already removed)
                else:
                    # Fewer bands than expected; pad with zeros
                    pad = np.zeros((12 - optical.shape[0], optical.shape[1], optical.shape[2]), dtype=optical.dtype)
                    optical = np.concatenate([optical, pad], axis=0)
            elif self.optical_channels == 3:
                optical = self._extract_rgb(optical)
            else:
                optical = optical[:self.optical_channels]
            
            # Ensure 2 SAR channels
            if sar.shape[0] < 2:
                sar = np.repeat(sar, 2, axis=0)[:2]
            elif sar.shape[0] > 2:
                sar = sar[:2]
            
            # Resize
            sar = self._resize(sar, self.image_size)
            optical = self._resize(optical, self.image_size)
            
            # Augmentation
            if self.use_augmentation:
                sar, optical = self._augment(sar, optical)
            
            # To tensors
            sar_tensor = torch.from_numpy(sar.astype(np.float32))
            optical_tensor = torch.from_numpy(optical.astype(np.float32))
            
            return {
                'sar': sar_tensor,
                'optical': optical_tensor,
                'roi_id': sample['roi_id'],
                'patch_id': sample['patch_id']
            }
        
        except Exception as e:
            print(f"Error loading sample {idx}: {e}")
            return self.__getitem__((idx + 1) % len(self))


class Sen12MSCRCloudRemovalDataset(Sen12MSCRDataset):
    """
    Sen12MS-CR Dataset for Cloud Removal (finetuning).
    
    Includes cloudy optical as input and clean optical as target.
    """
    
    def __init__(self, root_dir: str, **kwargs):
        # Always use clean optical for this dataset
        kwargs['use_clean_optical'] = True
        super().__init__(root_dir, **kwargs)
        
        # Also load cloudy paths
        self._add_cloudy_paths()
    
    def _add_cloudy_paths(self):
        """Add cloudy optical paths to samples."""
        for sample in self.samples:
            roi_id = sample['roi_id']
            patch_id = sample['patch_id']
            
            cloudy_path = os.path.join(
                self.root_dir,
                f'ROIs1158_{self.season}_s2_cloudy',
                f's2_cloudy_{roi_id}',
                f'ROIs1158_{self.season}_s2_cloudy_{roi_id}_{patch_id}.tif'
            )
            sample['cloudy'] = cloudy_path
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        try:
            # Load all three modalities
            sar = self._load_tif(sample['sar'], max_channels=2)
            cloudy = self._load_tif(sample['cloudy'])
            clean = self._load_tif(sample['optical'])
            
            # Normalize
            sar = self._normalize_sar(sar)
            cloudy = self._normalize_optical(cloudy)
            clean = self._normalize_optical(clean)
            
            # Extract RGB
            cloudy = self._extract_rgb(cloudy)
            clean = self._extract_rgb(clean)
            
            # Ensure 2 SAR channels
            if sar.shape[0] < 2:
                sar = np.repeat(sar, 2, axis=0)[:2]
            elif sar.shape[0] > 2:
                sar = sar[:2]
            
            # Resize
            sar = self._resize(sar, self.image_size)
            cloudy = self._resize(cloudy, self.image_size)
            clean = self._resize(clean, self.image_size)
            
            # Augmentation (synchronized)
            if self.use_augmentation:
                # Apply same transforms to all
                if random.random() > 0.5:
                    sar = np.flip(sar, axis=2).copy()
                    cloudy = np.flip(cloudy, axis=2).copy()
                    clean = np.flip(clean, axis=2).copy()
                
                if random.random() > 0.5:
                    sar = np.flip(sar, axis=1).copy()
                    cloudy = np.flip(cloudy, axis=1).copy()
                    clean = np.flip(clean, axis=1).copy()
                
                k = random.randint(0, 3)
                if k > 0:
                    sar = np.rot90(sar, k, axes=(1, 2)).copy()
                    cloudy = np.rot90(cloudy, k, axes=(1, 2)).copy()
                    clean = np.rot90(clean, k, axes=(1, 2)).copy()
            
            # To tensors
            return {
                'sar': torch.from_numpy(sar.astype(np.float32)),
                'cloudy': torch.from_numpy(cloudy.astype(np.float32)),
                'clean': torch.from_numpy(clean.astype(np.float32)),
                'roi_id': sample['roi_id'],
                'patch_id': sample['patch_id']
            }
        
        except Exception as e:
            print(f"Error loading sample {idx}: {e}")
            return self.__getitem__((idx + 1) % len(self))


def create_dataloaders(
    root_dir: str,
    batch_size: int = 64,
    image_size: int = 224,
    num_workers: int = 4,
    task: str = 'pretrain',
    optical_channels: int = 12,
    season: str = 'spring'
) -> Dict[str, DataLoader]:
    """
    Create train/val/test dataloaders.
    
    Args:
        root_dir: Path to Sen12MS-CR data
        batch_size: Batch size
        image_size: Image size
        num_workers: Number of workers
        task: 'pretrain' or 'cloud_removal'
        optical_channels: Number of optical channels (12 for MS, 3 for RGB)
        season: 'spring', 'summer', 'fall', 'winter', or 'all'
    """
    DatasetClass = Sen12MSCRDataset if task == 'pretrain' else Sen12MSCRCloudRemovalDataset
    
    datasets = {
        split: DatasetClass(
            root_dir=root_dir,
            split=split,
            image_size=image_size,
            optical_channels=optical_channels,
            use_augmentation=(split == 'train'),
            season=season
        )
        for split in ['train', 'val', 'test']
    }
    
    dataloaders = {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == 'train'),
            num_workers=num_workers,
            pin_memory=True,
            drop_last=(split == 'train')
        )
        for split, dataset in datasets.items()
    }
    
    return dataloaders


if __name__ == '__main__':
    # Test dataloader
    print("Testing Sen12MS-CR dataloader...")
    
    root_dir = 'data/sen12ms_cr'
    
    if os.path.exists(root_dir):
        dataset = Sen12MSCRDataset(
            root_dir=root_dir,
            split='train',
            image_size=224,
            use_augmentation=True
        )
        
        if len(dataset) > 0:
            sample = dataset[0]
            print(f"\nSample shapes:")
            print(f"  SAR: {sample['sar'].shape}")
            print(f"  Optical: {sample['optical'].shape}")
            print(f"  ROI: {sample['roi_id']}, Patch: {sample['patch_id']}")
            
            # Test dataloader
            loader = DataLoader(dataset, batch_size=4, num_workers=0)
            batch = next(iter(loader))
            print(f"\nBatch shapes:")
            print(f"  SAR: {batch['sar'].shape}")
            print(f"  Optical: {batch['optical'].shape}")
        else:
            print("No samples found!")
    else:
        print(f"Data directory not found: {root_dir}")
    
    print("\nDataloader test complete!")









