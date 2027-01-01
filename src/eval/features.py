"""
Checkpoint loading and feature extraction for Uni-MOSAIC evaluation.

Everything downstream evaluates the *same* scenes across modalities. The paired
EuroSAT dataset is therefore used even for single-modality settings, so
optical-only, SAR-only and joint numbers differ only in what the model was
allowed to see - not in which images were scored.
"""

import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from ..models.mosaic import UniMOSAIC, create_mosaic, create_uni_mosaic


def _is_uni_checkpoint(state: Dict[str, torch.Tensor]) -> bool:
    """UniMOSAIC checkpoints carry the fusion block; MOSAIC ones do not."""
    return any(k.startswith('fusion.') for k in state)


def _infer_optical_channels(state: Dict[str, torch.Tensor]) -> int:
    for key in ('optical_encoder.vit.patch_embed.proj.weight',
                'optical_encoder.patch_embed.proj.weight'):
        if key in state:
            return int(state[key].shape[1])
    return 12


class ModelWrapper(torch.nn.Module):
    """
    Uniform feature interface over MOSAIC and UniMOSAIC.

    `forward` returns the representation used for probing, given whichever
    modalities the caller supplies.
    """

    def __init__(self, model: torch.nn.Module, is_uni: bool):
        super().__init__()
        self.model = model
        self.is_uni = is_uni

    def __init__(self, model: torch.nn.Module, is_uni: bool, pooling: str = 'cls_patchmean'):
        super().__init__()
        self.model = model
        self.is_uni = is_uni
        self.pooling = pooling

    def _pool(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Pool encoder tokens.

        'cls_patchmean' reproduces the protocol behind the published MOSAIC
        numbers (CLS concatenated with the mean patch token); 'cls' is the
        narrower 768-d variant, kept for like-for-like ablation.
        """
        if self.pooling == 'cls':
            return tokens[:, 0]
        if self.pooling == 'cls_patchmean':
            return torch.cat([tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=-1)
        raise ValueError(f"Unknown pooling: {self.pooling}")

    @torch.no_grad()
    def features(
        self,
        sar: Optional[torch.Tensor],
        optical: Optional[torch.Tensor],
        modality: str = 'optical',
        representation: str = 'auto',
    ) -> torch.Tensor:
        """
        Args:
            sar / optical: input tensors, either may be None
            modality: 'optical', 'sar' or 'both'
            representation: 'auto', 'unimodal' or 'fused'.
                'auto' uses the fused representation for UniMOSAIC and the
                pooled encoder tokens for plain MOSAIC.

        Returns:
            (B, D) float32 features on CPU
        """
        if self.is_uni and representation in ('auto', 'fused'):
            out = self.model.encode(sar=sar, optical=optical, modality=modality)
            # The fusion head already emits [CLS || patch-mean]
            return out['fused_features'].float().cpu()

        # Pooled encoder tokens (works for both model types)
        if modality == 'optical':
            return self._pool(self.model.optical_encoder(optical)).float().cpu()
        if modality == 'sar':
            return self._pool(self.model.sar_encoder(sar)).float().cpu()
        if modality == 'both':
            # Plain MOSAIC has no fusion block, so 'both' is late concatenation
            o = self._pool(self.model.optical_encoder(optical)).float().cpu()
            s = self._pool(self.model.sar_encoder(sar)).float().cpu()
            return torch.cat([o, s], dim=-1)
        raise ValueError(f"Unknown modality: {modality}")


def load_model_for_eval(
    checkpoint_path: str,
    device: str = 'cuda',
    force_type: Optional[str] = None,
    pooling: str = 'cls_patchmean',
) -> Tuple[ModelWrapper, Dict]:
    """
    Load a MOSAIC or UniMOSAIC checkpoint for evaluation.

    The model class is inferred from the state dict, so the same evaluation
    scripts run against the DSAA baseline and every new branch without the
    caller having to say which is which.
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(checkpoint_path)

    ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    state = ckpt.get('model_state_dict', ckpt)
    config = ckpt.get('config', {})

    is_uni = _is_uni_checkpoint(state) if force_type is None else (force_type == 'uni')
    optical_channels = _infer_optical_channels(state)

    if is_uni:
        model = create_uni_mosaic(
            model_size=config.get('model', {}).get('size', 'base'),
            img_size=config.get('model', {}).get('img_size', 224),
            proj_dim=config.get('model', {}).get('proj_dim', 512),
            use_checkpoint=False,
            pretrained_optical=False,
            optical_channels=optical_channels,
            p_drop_sar=0.0,
            p_drop_optical=0.0,
        )
    else:
        model = create_mosaic(
            model_size=config.get('model', {}).get('size', 'base'),
            img_size=config.get('model', {}).get('img_size', 224),
            proj_dim=config.get('model', {}).get('proj_dim', 512),
            use_checkpoint=False,
            pretrained_optical=False,
            with_miacl=True,
            optical_channels=optical_channels,
        )

    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"  [load] {len(missing)} missing keys (e.g. {missing[:3]})")
    if unexpected:
        print(f"  [load] {len(unexpected)} unexpected keys (e.g. {unexpected[:3]})")

    model = model.to(device).eval()
    meta = {
        'checkpoint': checkpoint_path,
        'is_uni': is_uni,
        'epoch': ckpt.get('epoch'),
        'optical_channels': optical_channels,
        'tag': config.get('experiment', {}).get('tag'),
        'gamma': config.get('loss', {}).get('gamma'),
        'indices': config.get('loss', {}).get('indices'),
        'use_fusion': config.get('loss', {}).get('use_fusion'),
        'pooling': pooling,
    }
    return ModelWrapper(model, is_uni, pooling=pooling), meta


@torch.no_grad()
def extract_paired_features(
    wrapper: ModelWrapper,
    loader,
    modality: str = 'optical',
    representation: str = 'auto',
    device: str = 'cuda',
    corrupt_fn=None,
    progress_every: int = 20,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract features over a paired loader.

    Args:
        corrupt_fn: optional callable(optical, batch) -> optical, used by the
            cloud-degradation sweep to perturb the optical input while leaving
            everything else in the protocol identical.

    Returns:
        (features, labels)
    """
    feats, labels = [], []

    for i, batch in enumerate(loader):
        optical = batch['optical'].to(device, non_blocking=True)
        sar = batch['sar'].to(device, non_blocking=True)
        if corrupt_fn is not None:
            optical = corrupt_fn(optical, batch)

        with torch.autocast('cuda', enabled=(device == 'cuda')):
            f = wrapper.features(
                sar=sar, optical=optical,
                modality=modality, representation=representation,
            )
        feats.append(f.numpy())
        labels.append(batch['label'].numpy())

        if progress_every and (i + 1) % progress_every == 0:
            print(f"    {(i + 1) * loader.batch_size} scenes", flush=True)

    return np.vstack(feats), np.concatenate(labels)
