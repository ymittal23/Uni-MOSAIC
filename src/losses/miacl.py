"""
MOSAIC - Cross-Modal Multi-Index Agricultural Consistency Loss (MIACL)
Adapted from IGARSS 2026 work for cross-modal contrastive pretraining

Original MIACL: Ensures reconstructed images preserve vegetation indices
Cross-Modal MIACL: Encourages embeddings that preserve VI relationships across modalities

Band index convention (12-band Sentinel-2, B10 cirrus excluded):
  0: B1,  1: B2(Blue),  2: B3(Green),  3: B4(Red),
  4: B5,  5: B6,  6: B7,  7: B8(NIR),
  8: B8A, 9: B9, 10: B11(SWIR1), 11: B12(SWIR2)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# Default 12-band indices (after B10 removal)
MS12_BLUE_IDX = 1
MS12_GREEN_IDX = 2
MS12_RED_IDX = 3
MS12_NIR_IDX = 7
MS12_SWIR1_IDX = 10   # B11
MS12_SWIR2_IDX = 11   # B12

# Indices computable from RGB/NIR alone (available for both RGB and MS-12 inputs)
BASE_INDICES = ('ndvi', 'ndwi', 'evi')

# Indices that additionally require the SWIR bands (MS-12 only).
# MNDWI is deliberately excluded: (Green-SWIR1)/(Green+SWIR1) is the exact same
# expression as NDSI, so including both would add a perfectly correlated target.
# NDMI is likewise excluded because it is the exact negation of NDBI.
SWIR_INDICES = ('ndbi', 'ndsi', 'nbr')

# Full generalized set used by CM-GIAL
GIAL_INDICES = BASE_INDICES + SWIR_INDICES


class VegetationIndexCalculator(nn.Module):
    """
    Calculate spectral indices from multispectral optical imagery.
    
    Base indices (RGB fallback available):
    - NDVI: Normalized Difference Vegetation Index  (NIR - Red) / (NIR + Red)
    - NDWI: Normalized Difference Water Index        (Green - NIR) / (Green + NIR)
    - EVI:  Enhanced Vegetation Index                 G*(NIR-Red)/(NIR+C1*Red-C2*Blue+L)
    
    Generalized indices (require SWIR, i.e. >=12 channels):
    - NDBI: Built-up / impervious surfaces  (SWIR1 - NIR)  / (SWIR1 + NIR)
    - NDSI: Snow / cryosphere               (Green - SWIR1)/ (Green + SWIR1)
    - NBR:  Burn scars                      (NIR - SWIR2)  / (NIR + SWIR2)
    
    By default uses 12-band Sentinel-2 indices. Falls back to RGB proxies if
    input has only 3 channels (for backward compatibility).
    """
    
    def __init__(
        self,
        eps: float = 1e-6,
        red_idx: int = MS12_RED_IDX,
        green_idx: int = MS12_GREEN_IDX,
        blue_idx: int = MS12_BLUE_IDX,
        nir_idx: int = MS12_NIR_IDX,
        swir1_idx: int = MS12_SWIR1_IDX,
        swir2_idx: int = MS12_SWIR2_IDX,
    ):
        super().__init__()
        self.eps = eps
        self.red_idx = red_idx
        self.green_idx = green_idx
        self.blue_idx = blue_idx
        self.nir_idx = nir_idx
        self.swir1_idx = swir1_idx
        self.swir2_idx = swir2_idx
    
    @staticmethod
    def has_swir(img: torch.Tensor) -> bool:
        """SWIR bands (B11/B12) only exist in the 12-band MS stack."""
        return img.shape[1] >= 12
    
    def _get_swir(self, img: torch.Tensor):
        """Extract SWIR1 and SWIR2. Raises if the input has no SWIR bands."""
        if not self.has_swir(img):
            raise ValueError(
                f"SWIR-based indices require >=12 channels, got {img.shape[1]}. "
                "Use BASE_INDICES for RGB inputs."
            )
        swir1 = img[:, self.swir1_idx:self.swir1_idx + 1]
        swir2 = img[:, self.swir2_idx:self.swir2_idx + 1]
        return swir1, swir2
    
    def _get_bands(self, img: torch.Tensor):
        """Extract Red, Green, Blue, NIR bands from image tensor.
        
        For 12-band MS: uses true spectral indices.
        For 3-band RGB: falls back to Green as NIR proxy.
        """
        C = img.shape[1]
        if C > 3:
            red = img[:, self.red_idx:self.red_idx+1]
            green = img[:, self.green_idx:self.green_idx+1]
            blue = img[:, self.blue_idx:self.blue_idx+1]
            nir = img[:, self.nir_idx:self.nir_idx+1]
        else:
            # RGB fallback (legacy / backward compatibility)
            red = img[:, 0:1]
            green = img[:, 1:2]
            blue = img[:, 2:3]
            nir = green  # Green as NIR proxy
        return red, green, blue, nir
    
    def compute_ndvi(self, img: torch.Tensor, **kwargs) -> torch.Tensor:
        """Compute NDVI = (NIR - Red) / (NIR + Red)"""
        red, _, _, nir = self._get_bands(img)
        ndvi = (nir - red) / (nir + red + self.eps)
        return ndvi
    
    def compute_ndwi(self, img: torch.Tensor) -> torch.Tensor:
        """Compute NDWI = (Green - NIR) / (Green + NIR)"""
        _, green, _, nir = self._get_bands(img)
        ndwi = (green - nir) / (green + nir + self.eps)
        return ndwi
    
    def compute_evi(self, img: torch.Tensor, G: float = 2.5, C1: float = 6.0, 
                    C2: float = 7.5, L: float = 1.0) -> torch.Tensor:
        """Compute EVI = G * (NIR - Red) / (NIR + C1*Red - C2*Blue + L)"""
        red, _, blue, nir = self._get_bands(img)
        
        numerator = G * (nir - red)
        denominator = nir + C1 * red - C2 * blue + L + self.eps
        
        evi = numerator / denominator
        evi = torch.clamp(evi, -1, 1)
        return evi
    
    def compute_ndbi(self, img: torch.Tensor) -> torch.Tensor:
        """Compute NDBI = (SWIR1 - NIR) / (SWIR1 + NIR). Built-up / impervious."""
        _, _, _, nir = self._get_bands(img)
        swir1, _ = self._get_swir(img)
        return (swir1 - nir) / (swir1 + nir + self.eps)
    
    def compute_ndsi(self, img: torch.Tensor) -> torch.Tensor:
        """Compute NDSI = (Green - SWIR1) / (Green + SWIR1). Snow / cryosphere."""
        _, green, _, _ = self._get_bands(img)
        swir1, _ = self._get_swir(img)
        return (green - swir1) / (green + swir1 + self.eps)
    
    def compute_nbr(self, img: torch.Tensor) -> torch.Tensor:
        """Compute NBR = (NIR - SWIR2) / (NIR + SWIR2). Burn scars."""
        _, _, _, nir = self._get_bands(img)
        _, swir2 = self._get_swir(img)
        return (nir - swir2) / (nir + swir2 + self.eps)
    
    def compute_index(self, img: torch.Tensor, name: str) -> torch.Tensor:
        """Compute a single index by name."""
        fns = {
            'ndvi': self.compute_ndvi,
            'ndwi': self.compute_ndwi,
            'evi': self.compute_evi,
            'ndbi': self.compute_ndbi,
            'ndsi': self.compute_ndsi,
            'nbr': self.compute_nbr,
        }
        if name not in fns:
            raise ValueError(f"Unknown index '{name}'. Available: {sorted(fns)}")
        return fns[name](img)
    
    def available_indices(self, img: torch.Tensor) -> tuple:
        """Indices computable for this input's channel count."""
        return GIAL_INDICES if self.has_swir(img) else BASE_INDICES
    
    def compute_all(self, img: torch.Tensor) -> dict:
        """Compute the three base indices (backward-compatible with CM-MIACL)."""
        return {
            'ndvi': self.compute_ndvi(img),
            'ndwi': self.compute_ndwi(img),
            'evi': self.compute_evi(img)
        }
    
    def compute_generalized(self, img: torch.Tensor, indices=None) -> dict:
        """
        Compute the generalized index set used by CM-GIAL.
        
        Args:
            img: (B, C, H, W) optical imagery
            indices: iterable of index names; defaults to every index the
                input's channel count supports.
        """
        if indices is None:
            indices = self.available_indices(img)
        return {name: self.compute_index(img, name) for name in indices}


class CrossModalMIACL(nn.Module):
    """
    Cross-Modal Multi-Index Agricultural Consistency Loss.
    
    For pretraining, this loss encourages the model to learn representations
    that preserve vegetation index information across modalities.
    
    Approach:
    1. Project optical embeddings to predict VI statistics
    2. Use these predictions as additional supervision signal
    3. Encourages SAR embeddings (via alignment) to capture VI-relevant info
    """
    
    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 256,
        ndvi_weight: float = 1.0,
        ndwi_weight: float = 0.5,
        evi_weight: float = 0.5
    ):
        super().__init__()
        
        self.vi_calculator = VegetationIndexCalculator()
        
        # Weights for each index
        self.ndvi_weight = ndvi_weight
        self.ndwi_weight = ndwi_weight
        self.evi_weight = evi_weight
        
        # Predictor heads: embedding -> VI statistics
        # Predicts mean and std of each VI for an image
        self.ndvi_predictor = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)  # mean, std
        )
        
        self.ndwi_predictor = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)
        )
        
        self.evi_predictor = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)
        )
    
    def compute_vi_stats(self, optical_img: torch.Tensor) -> dict:
        """
        Compute VI statistics (mean, std) from optical image.
        
        Args:
            optical_img: (B, C, H, W) optical imagery
            
        Returns:
            dict with 'ndvi', 'ndwi', 'evi' each containing (mean, std)
        """
        vis = self.vi_calculator.compute_all(optical_img)
        
        stats = {}
        for name, vi_map in vis.items():
            # Compute spatial mean and std
            mean = vi_map.mean(dim=(2, 3))  # (B, 1)
            std = vi_map.std(dim=(2, 3))    # (B, 1)
            stats[name] = torch.cat([mean, std], dim=1)  # (B, 2)
        
        return stats
    
    def forward(
        self,
        optical_embeddings: torch.Tensor,
        optical_images: torch.Tensor,
        sar_embeddings: torch.Tensor = None
    ) -> tuple:
        """
        Compute Cross-Modal MIACL loss.
        
        Args:
            optical_embeddings: (B, D) optical feature embeddings
            optical_images: (B, C, H, W) original optical images
            sar_embeddings: (B, D) SAR embeddings (optional, for cross-modal consistency)
            
        Returns:
            loss: Scalar loss value
            metrics: Dict with per-index losses
        """
        batch_size = optical_embeddings.shape[0]
        
        # Compute ground truth VI statistics
        with torch.no_grad():
            vi_stats = self.compute_vi_stats(optical_images)
        
        # Predict VI statistics from optical embeddings
        ndvi_pred = self.ndvi_predictor(optical_embeddings)
        ndwi_pred = self.ndwi_predictor(optical_embeddings)
        evi_pred = self.evi_predictor(optical_embeddings)
        
        # MSE loss for each VI
        ndvi_loss = F.mse_loss(ndvi_pred, vi_stats['ndvi'])
        ndwi_loss = F.mse_loss(ndwi_pred, vi_stats['ndwi'])
        evi_loss = F.mse_loss(evi_pred, vi_stats['evi'])
        
        # Total optical loss
        loss_optical = (
            self.ndvi_weight * ndvi_loss +
            self.ndwi_weight * ndwi_loss +
            self.evi_weight * evi_loss
        )
        
        # If SAR embeddings provided, encourage cross-modal VI consistency
        loss_cross = torch.tensor(0.0, device=optical_embeddings.device)
        if sar_embeddings is not None:
            # SAR should predict similar VI stats as optical (via aligned embeddings)
            ndvi_pred_sar = self.ndvi_predictor(sar_embeddings)
            ndwi_pred_sar = self.ndwi_predictor(sar_embeddings)
            evi_pred_sar = self.evi_predictor(sar_embeddings)
            
            # Cross-modal consistency: SAR predictions should match optical predictions
            loss_cross = (
                self.ndvi_weight * F.mse_loss(ndvi_pred_sar, ndvi_pred.detach()) +
                self.ndwi_weight * F.mse_loss(ndwi_pred_sar, ndwi_pred.detach()) +
                self.evi_weight * F.mse_loss(evi_pred_sar, evi_pred.detach())
            )
        
        total_loss = loss_optical + 0.5 * loss_cross
        
        metrics = {
            'miacl_total': total_loss.item(),
            'miacl_optical': loss_optical.item(),
            'miacl_cross': loss_cross.item(),
            'ndvi_loss': ndvi_loss.item(),
            'ndwi_loss': ndwi_loss.item(),
            'evi_loss': evi_loss.item()
        }
        
        return total_loss, metrics


class CrossModalGIAL(nn.Module):
    """
    Cross-Modal Generalized Index Alignment Loss (CM-GIAL).
    
    Generalizes CrossModalMIACL beyond the agriculture-only index set by adding
    built-up (NDBI), snow (NDSI) and burn-scar (NBR) targets, so the shared
    embedding space is regularized over urban, cryospheric and disturbed
    surfaces rather than vegetation alone.
    
    A separate MLP head per index regresses the spatial mean and std of that
    index from an embedding. Optical heads are supervised against the values
    computed directly from the imagery; SAR heads are pulled toward the
    (detached) optical predictions, which is what transfers the physical
    signal across modalities.
    
    SWIR-based indices are dropped automatically for RGB inputs.
    """
    
    DEFAULT_WEIGHTS = {
        'ndvi': 1.0,
        'ndwi': 0.5,
        'evi': 0.5,
        'ndbi': 0.5,
        'ndsi': 0.5,
        'nbr': 0.5,
    }
    
    def __init__(
        self,
        embed_dim: int = 768,
        hidden_dim: int = 256,
        indices=GIAL_INDICES,
        weights: dict = None,
        cross_modal_weight: float = 0.5,
    ):
        super().__init__()
        
        self.vi_calculator = VegetationIndexCalculator()
        self.indices = tuple(indices)
        self.cross_modal_weight = cross_modal_weight
        
        merged = dict(self.DEFAULT_WEIGHTS)
        if weights:
            merged.update(weights)
        unknown = set(self.indices) - set(merged)
        if unknown:
            raise ValueError(f"No weight configured for indices: {sorted(unknown)}")
        self.weights = {name: merged[name] for name in self.indices}
        
        # One mean/std regression head per index
        self.predictors = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(embed_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, 2)  # mean, std
            )
            for name in self.indices
        })
    
    def active_indices(self, optical_img: torch.Tensor) -> tuple:
        """Configured indices that this input's channel count can actually support."""
        supported = set(self.vi_calculator.available_indices(optical_img))
        return tuple(name for name in self.indices if name in supported)
    
    def compute_index_stats(self, optical_img: torch.Tensor, indices=None) -> dict:
        """
        Spatial mean/std of each index.
        
        Returns:
            dict mapping index name -> (B, 2) tensor of [mean, std]
        """
        if indices is None:
            indices = self.active_indices(optical_img)
        maps = self.vi_calculator.compute_generalized(optical_img, indices)
        
        stats = {}
        for name, index_map in maps.items():
            mean = index_map.mean(dim=(2, 3))
            std = index_map.std(dim=(2, 3))
            stats[name] = torch.cat([mean, std], dim=1)
        return stats
    
    def forward(
        self,
        optical_embeddings: torch.Tensor,
        optical_images: torch.Tensor,
        sar_embeddings: torch.Tensor = None
    ) -> tuple:
        """
        Args:
            optical_embeddings: (B, D) optical features
            optical_images: (B, C, H, W) source imagery for the index targets
            sar_embeddings: (B, D) SAR features, for the cross-modal term
        
        Returns:
            (loss, metrics)
        """
        active = self.active_indices(optical_images)
        
        with torch.no_grad():
            targets = self.compute_index_stats(optical_images, active)
        
        metrics = {}
        loss_optical = optical_embeddings.new_zeros(())
        optical_preds = {}
        
        for name in active:
            pred = self.predictors[name](optical_embeddings)
            optical_preds[name] = pred
            index_loss = F.mse_loss(pred, targets[name])
            loss_optical = loss_optical + self.weights[name] * index_loss
            metrics[f'{name}_loss'] = index_loss.item()
        
        loss_cross = optical_embeddings.new_zeros(())
        if sar_embeddings is not None:
            for name in active:
                sar_pred = self.predictors[name](sar_embeddings)
                loss_cross = loss_cross + self.weights[name] * F.mse_loss(
                    sar_pred, optical_preds[name].detach()
                )
        
        total_loss = loss_optical + self.cross_modal_weight * loss_cross
        
        metrics.update({
            'gial_total': total_loss.item(),
            'gial_optical': loss_optical.item(),
            'gial_cross': loss_cross.item(),
            'gial_n_indices': len(active),
        })
        
        return total_loss, metrics
    
    @torch.no_grad()
    def load_miacl_heads(self, state_dict: dict, prefix: str = 'miacl.') -> list:
        """
        Warm-start the ndvi/ndwi/evi heads from a CrossModalMIACL checkpoint.
        
        The legacy module stores heads as `<prefix>ndvi_predictor.*`; this maps
        them onto `predictors.ndvi.*`. Heads with no counterpart (NDBI, NDSI,
        NBR) keep their random init.
        
        Returns:
            list of index names that were successfully warm-started.
        """
        loaded = []
        for name in self.indices:
            src = f'{prefix}{name}_predictor.'
            mapped = {
                k[len(src):]: v for k, v in state_dict.items() if k.startswith(src)
            }
            if mapped:
                self.predictors[name].load_state_dict(mapped)
                loaded.append(name)
        return loaded


class PASALoss(nn.Module):
    """
    Physiography-Aware Soft contrastive Alignment (PASA).
    
    Standard InfoNCE uses a Kronecker-delta target, so two co-located pairs
    covering near-identical land surfaces are still forced apart. PASA relaxes
    the target into a distribution that keeps most mass on the true pair but
    redistributes a fraction over physically similar scenes:
    
        Y = (1 - gamma) * onehot + gamma * softmax(sim_phys / tau_y)
    
    where sim_phys is the cosine similarity between the scenes' standardized
    spectral-index profiles. The softmax is what makes each row a valid
    probability distribution, which the KL objective requires - a raw cosine
    matrix is neither non-negative nor normalized.
    
    Optimized with KL divergence in both directions (SAR->optical and
    optical->SAR) to match the symmetric InfoNCE it replaces.
    """
    
    def __init__(
        self,
        temperature: float = 0.07,
        gamma: float = 0.1,
        target_temperature: float = 0.1,
        indices=GIAL_INDICES,
        eps: float = 1e-6,
    ):
        """
        Args:
            temperature: temperature on the model's logits (matches InfoNCE)
            gamma: fraction of target mass given to the physical prior
            target_temperature: tau_y, sharpness of the soft target
            indices: spectral indices forming the physiographic profile
            eps: numerical floor
        """
        super().__init__()
        self.temperature = temperature
        self.gamma = gamma
        self.target_temperature = target_temperature
        self.indices = tuple(indices)
        self.eps = eps
        self.vi_calculator = VegetationIndexCalculator()
    
    @torch.no_grad()
    def compute_physical_profile(self, optical_images: torch.Tensor) -> torch.Tensor:
        """
        Build a per-scene physiographic descriptor: the spatial mean and std of
        every available index, standardized across the batch so no single index
        dominates the cosine similarity through scale alone.
        
        Returns:
            (B, 2 * n_indices) descriptor
        """
        supported = set(self.vi_calculator.available_indices(optical_images))
        active = [name for name in self.indices if name in supported]
        maps = self.vi_calculator.compute_generalized(optical_images, active)
        
        feats = []
        for name in active:
            index_map = maps[name]
            feats.append(index_map.mean(dim=(2, 3)))
            feats.append(index_map.std(dim=(2, 3)))
        profile = torch.cat(feats, dim=1)
        
        profile = torch.nan_to_num(profile, nan=0.0, posinf=0.0, neginf=0.0)
        
        # Standardize per-dimension across the batch
        mean = profile.mean(dim=0, keepdim=True)
        std = profile.std(dim=0, keepdim=True)
        profile = (profile - mean) / (std + self.eps)
        
        return profile
    
    @torch.no_grad()
    def compute_soft_targets(self, optical_images: torch.Tensor) -> torch.Tensor:
        """
        Build the row-normalized soft target matrix Y.
        
        Returns:
            (B, B) matrix whose rows are valid probability distributions
        """
        profile = self.compute_physical_profile(optical_images)
        batch_size = profile.shape[0]
        device = profile.device
        
        profile = F.normalize(profile, p=2, dim=-1, eps=self.eps)
        sim_phys = profile @ profile.T
        
        # Exclude self-similarity so the prior only redistributes over *other*
        # scenes; the diagonal is owned by the one-hot component.
        eye = torch.eye(batch_size, device=device, dtype=torch.bool)
        sim_phys = sim_phys.masked_fill(eye, float('-inf'))
        
        # Row-wise softmax -> each row is non-negative and sums to 1
        prior = F.softmax(sim_phys / self.target_temperature, dim=1)
        prior = torch.nan_to_num(prior, nan=0.0, posinf=0.0, neginf=0.0)
        
        onehot = torch.eye(batch_size, device=device, dtype=prior.dtype)
        targets = (1.0 - self.gamma) * onehot + self.gamma * prior
        
        # Guard against any residual drift from the masked softmax
        targets = targets.clamp_min(0.0)
        targets = targets / targets.sum(dim=1, keepdim=True).clamp_min(self.eps)
        
        return targets
    
    def forward(
        self,
        sar_embeddings: torch.Tensor,
        optical_embeddings: torch.Tensor,
        optical_images: torch.Tensor
    ) -> tuple:
        """
        Args:
            sar_embeddings: (B, D) L2-normalized SAR embeddings
            optical_embeddings: (B, D) L2-normalized optical embeddings
            optical_images: (B, C, H, W) imagery used to derive the soft targets
        
        Returns:
            (loss, metrics)
        """
        sar_embeddings = F.normalize(sar_embeddings, p=2, dim=-1)
        optical_embeddings = F.normalize(optical_embeddings, p=2, dim=-1)
        
        batch_size = sar_embeddings.shape[0]
        device = sar_embeddings.device
        
        logits = (sar_embeddings @ optical_embeddings.T) / self.temperature
        targets = self.compute_soft_targets(optical_images).to(logits.dtype)
        
        # The underlying physiographic similarity is symmetric, but the
        # row-wise softmax that turns it into a distribution is not: columns of
        # `targets` do not sum to one. Transposing alone would therefore hand
        # KL an unnormalized target and silently reweight each query. Renormalize
        # so both directions are genuine KL divergences.
        targets_o2s = targets.T
        targets_o2s = targets_o2s / targets_o2s.sum(dim=1, keepdim=True).clamp_min(self.eps)
        
        loss_s2o = F.kl_div(F.log_softmax(logits, dim=1), targets, reduction='batchmean')
        loss_o2s = F.kl_div(F.log_softmax(logits.T, dim=1), targets_o2s, reduction='batchmean')
        loss = 0.5 * (loss_s2o + loss_o2s)
        
        if not torch.isfinite(loss):
            loss = logits.new_zeros(())
        
        with torch.no_grad():
            hard = torch.arange(batch_size, device=device)
            acc_s2o = (logits.argmax(dim=1) == hard).float().mean()
            acc_o2s = (logits.T.argmax(dim=1) == hard).float().mean()
            off_diag_mass = (targets.sum() - targets.diagonal().sum()) / batch_size
            metrics = {
                'pasa_loss': loss.item(),
                'pasa_s2o': loss_s2o.item(),
                'pasa_o2s': loss_o2s.item(),
                'pasa_acc_s2o': acc_s2o.item(),
                'pasa_acc_o2s': acc_o2s.item(),
                'pasa_off_diag_mass': off_diag_mass.item(),
            }
        
        return loss, metrics


class VIContrastiveLoss(nn.Module):
    """
    Vegetation Index-aware Contrastive Loss.
    
    Modifies the contrastive objective to give more weight to pairs
    with similar vegetation characteristics.
    """
    
    def __init__(self, temperature: float = 0.07, vi_weight: float = 0.1):
        super().__init__()
        self.temperature = temperature
        self.vi_weight = vi_weight
        self.vi_calculator = VegetationIndexCalculator()
    
    def compute_vi_similarity(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        """
        Compute vegetation index similarity between image pairs.
        
        Returns similarity score in [0, 1].
        """
        # Compute NDVI for both images
        ndvi1 = self.vi_calculator.compute_ndvi(img1).mean(dim=(1, 2, 3))
        ndvi2 = self.vi_calculator.compute_ndvi(img2).mean(dim=(1, 2, 3))
        
        # Similarity based on NDVI difference
        diff = torch.abs(ndvi1.unsqueeze(1) - ndvi2.unsqueeze(0))  # (B, B)
        similarity = torch.exp(-diff / 0.2)  # Higher similarity for similar NDVI
        
        return similarity
    
    def forward(
        self,
        sar_embeddings: torch.Tensor,
        optical_embeddings: torch.Tensor,
        optical_images: torch.Tensor
    ) -> tuple:
        """
        VI-weighted contrastive loss.
        """
        sar_embeddings = F.normalize(sar_embeddings, p=2, dim=-1)
        optical_embeddings = F.normalize(optical_embeddings, p=2, dim=-1)
        
        batch_size = sar_embeddings.shape[0]
        device = sar_embeddings.device
        
        # Standard contrastive logits
        logits = torch.matmul(sar_embeddings, optical_embeddings.T) / self.temperature
        
        # VI-based soft labels
        with torch.no_grad():
            vi_sim = self.compute_vi_similarity(optical_images, optical_images)
            # Soft labels: mostly hard but with some VI-based softening
            labels_soft = torch.eye(batch_size, device=device)
            labels_soft = labels_soft + self.vi_weight * vi_sim * (1 - torch.eye(batch_size, device=device))
            labels_soft = labels_soft / labels_soft.sum(dim=1, keepdim=True)
        
        # KL divergence loss with soft labels
        log_probs = F.log_softmax(logits, dim=1)
        loss = F.kl_div(log_probs, labels_soft, reduction='batchmean')
        
        with torch.no_grad():
            labels_hard = torch.arange(batch_size, device=device)
            acc = (logits.argmax(dim=1) == labels_hard).float().mean()
            metrics = {
                'loss': loss.item(),
                'accuracy': acc.item()
            }
        
        return loss, metrics


class MIACLoss(nn.Module):
    """
    Original MIACL from IGARSS for image reconstruction tasks.
    
    Computes L1 loss between vegetation indices of predicted and target images.
    Used during finetuning for cloud removal task.
    """
    
    def __init__(
        self,
        ndvi_weight: float = 1.0,
        ndwi_weight: float = 0.5,
        evi_weight: float = 0.5,
        learnable: bool = False
    ):
        super().__init__()
        
        self.vi_calculator = VegetationIndexCalculator()
        
        if learnable:
            self.ndvi_weight = nn.Parameter(torch.tensor(ndvi_weight))
            self.ndwi_weight = nn.Parameter(torch.tensor(ndwi_weight))
            self.evi_weight = nn.Parameter(torch.tensor(evi_weight))
        else:
            self.register_buffer('ndvi_weight', torch.tensor(ndvi_weight))
            self.register_buffer('ndwi_weight', torch.tensor(ndwi_weight))
            self.register_buffer('evi_weight', torch.tensor(evi_weight))
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> tuple:
        """
        Compute MIACL between predicted and target images.
        
        Args:
            pred: (B, C, H, W) predicted image
            target: (B, C, H, W) ground truth image
        """
        pred_vis = self.vi_calculator.compute_all(pred)
        target_vis = self.vi_calculator.compute_all(target)
        
        ndvi_loss = F.l1_loss(pred_vis['ndvi'], target_vis['ndvi'])
        ndwi_loss = F.l1_loss(pred_vis['ndwi'], target_vis['ndwi'])
        evi_loss = F.l1_loss(pred_vis['evi'], target_vis['evi'])
        
        # Ensure weights are positive
        w_ndvi = F.softplus(self.ndvi_weight)
        w_ndwi = F.softplus(self.ndwi_weight)
        w_evi = F.softplus(self.evi_weight)
        
        total = w_ndvi * ndvi_loss + w_ndwi * ndwi_loss + w_evi * evi_loss
        
        metrics = {
            'miacl_total': total.item(),
            'ndvi': ndvi_loss.item(),
            'ndwi': ndwi_loss.item(),
            'evi': evi_loss.item()
        }
        
        return total, metrics


if __name__ == '__main__':
    # Test MIACL losses
    print("Testing MIACL losses...")
    
    batch_size = 4
    embed_dim = 768
    
    # Random data -- 12-band MS input
    optical_img = torch.rand(batch_size, 12, 224, 224)
    optical_emb = torch.randn(batch_size, embed_dim)
    sar_emb = torch.randn(batch_size, embed_dim)
    
    # Test Cross-Modal MIACL
    cm_miacl = CrossModalMIACL(embed_dim=embed_dim)
    loss, metrics = cm_miacl(optical_emb, optical_img, sar_emb)
    print(f"Cross-Modal MIACL Loss: {loss.item():.4f}")
    print(f"Metrics: {metrics}")
    
    # Test Cross-Modal GIAL on MS-12
    cm_gial = CrossModalGIAL(embed_dim=embed_dim)
    loss, metrics = cm_gial(optical_emb, optical_img, sar_emb)
    print(f"\nCM-GIAL Loss (MS-12): {loss.item():.4f}")
    print(f"Metrics: {metrics}")
    assert metrics['gial_n_indices'] == 6, "MS-12 should support all 6 indices"
    
    # CM-GIAL must degrade gracefully to the base indices on RGB
    rgb_img = torch.rand(batch_size, 3, 224, 224)
    loss_rgb, metrics_rgb = cm_gial(optical_emb, rgb_img, sar_emb)
    print(f"\nCM-GIAL Loss (RGB): {loss_rgb.item():.4f}  "
          f"n_indices={metrics_rgb['gial_n_indices']}")
    assert metrics_rgb['gial_n_indices'] == 3, "RGB should drop the SWIR indices"
    
    # Warm-start check: GIAL should absorb the legacy MIACL heads
    absorbed = cm_gial.load_miacl_heads(
        {f'miacl.{k}': v for k, v in cm_miacl.state_dict().items()}
    )
    print(f"Warm-started GIAL heads from CM-MIACL: {absorbed}")
    assert set(absorbed) == {'ndvi', 'ndwi', 'evi'}
    
    # Test PASA
    pasa = PASALoss(gamma=0.1)
    targets = pasa.compute_soft_targets(optical_img)
    row_sums = targets.sum(dim=1)
    print(f"\nPASA target row sums: {row_sums.tolist()}")
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5), \
        "PASA rows must be valid probability distributions"
    assert (targets >= 0).all(), "PASA targets must be non-negative"
    loss, metrics = pasa(sar_emb, optical_emb, optical_img)
    print(f"PASA Loss: {loss.item():.4f}")
    print(f"Metrics: {metrics}")
    
    # gamma=0 must reduce exactly to hard InfoNCE targets
    pasa0 = PASALoss(gamma=0.0)
    t0 = pasa0.compute_soft_targets(optical_img)
    assert torch.allclose(t0, torch.eye(batch_size), atol=1e-6), \
        "gamma=0 must recover the Kronecker-delta target"
    print("gamma=0 correctly reduces to one-hot targets")
    
    # Test VI Contrastive Loss
    vi_contrast = VIContrastiveLoss()
    loss, metrics = vi_contrast(sar_emb, optical_emb, optical_img)
    print(f"\nVI Contrastive Loss: {loss.item():.4f}")
    print(f"Metrics: {metrics}")
    
    # Test Original MIACL
    miacl = MIACLoss()
    pred_img = torch.rand(batch_size, 12, 224, 224)
    loss, metrics = miacl(pred_img, optical_img)
    print(f"\nOriginal MIACL Loss: {loss.item():.4f}")
    print(f"Metrics: {metrics}")
    
    print("\nAll tests passed!")









