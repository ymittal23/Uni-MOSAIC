"""
MOSAIC - Multi-modal Optical-SAR Integrated Contrastive learning

Main model class that combines:
- Dual ViT encoders (SAR and Optical)
- Projection heads for contrastive learning
- Cross-modal MIACL for agricultural consistency
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

from .encoder import (
    create_sar_encoder,
    create_optical_encoder,
    ProjectionHead
)


class MOSAIC(nn.Module):
    """
    MOSAIC: Multi-modal Optical-SAR Integrated Contrastive learning.
    
    The first foundation model for unified SAR-optical representations
    through cross-modal contrastive pretraining.
    
    Architecture:
        SAR Image    → SAR Encoder    → SAR CLS Token    → SAR Projection    → SAR Embedding
        Optical Image → Optical Encoder → Optical CLS Token → Optical Projection → Optical Embedding
        
        Losses:
        - InfoNCE: Align SAR-Optical pairs in shared space
        - Cross-Modal MIACL: Preserve vegetation index information
    """
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        optical_channels: int = 12,
        sar_channels: int = 2,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        proj_dim: int = 512,
        proj_hidden_dim: int = 2048,
        use_checkpoint: bool = True,
        pretrained_optical: bool = True,
        share_projection: bool = False
    ):
        """
        Args:
            img_size: Input image size
            patch_size: ViT patch size
            optical_channels: Number of optical channels (12 for MS-12, 3 for RGB)
            sar_channels: Number of SAR channels (2 for VV+VH)
            embed_dim: ViT embedding dimension
            depth: Number of transformer blocks
            num_heads: Number of attention heads
            proj_dim: Projection head output dimension
            proj_hidden_dim: Projection head hidden dimension
            use_checkpoint: Use gradient checkpointing
            pretrained_optical: Use ImageNet pretrained weights (inflated for non-3-channel)
            share_projection: Share projection head between modalities
        """
        super().__init__()
        
        self.embed_dim = embed_dim
        self.proj_dim = proj_dim
        
        # Dual encoders
        self.sar_encoder = create_sar_encoder(
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            use_checkpoint=use_checkpoint
        )
        
        self.optical_encoder = create_optical_encoder(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=optical_channels,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            use_checkpoint=use_checkpoint,
            pretrained=pretrained_optical
        )
        
        # Get actual embed_dim from encoders (might differ if using pretrained)
        self.sar_embed_dim = self.sar_encoder.embed_dim
        self.optical_embed_dim = self.optical_encoder.embed_dim
        
        # Projection heads
        if share_projection:
            # Shared projection (requires same embed_dim)
            assert self.sar_embed_dim == self.optical_embed_dim
            self.projection = ProjectionHead(
                input_dim=self.sar_embed_dim,
                hidden_dim=proj_hidden_dim,
                output_dim=proj_dim
            )
            self.sar_projection = self.projection
            self.optical_projection = self.projection
        else:
            # Separate projections
            self.sar_projection = ProjectionHead(
                input_dim=self.sar_embed_dim,
                hidden_dim=proj_hidden_dim,
                output_dim=proj_dim
            )
            self.optical_projection = ProjectionHead(
                input_dim=self.optical_embed_dim,
                hidden_dim=proj_hidden_dim,
                output_dim=proj_dim
            )
    
    def encode_sar(self, sar: torch.Tensor, return_all_tokens: bool = False) -> torch.Tensor:
        """
        Encode SAR image.
        
        Args:
            sar: (B, 2, H, W) SAR image (VV, VH channels)
            return_all_tokens: Return all tokens or just CLS
            
        Returns:
            features: (B, D) CLS token or (B, N, D) all tokens
        """
        features = self.sar_encoder(sar)
        
        if return_all_tokens:
            return features
        else:
            return features[:, 0]  # CLS token
    
    def encode_optical(self, optical: torch.Tensor, return_all_tokens: bool = False) -> torch.Tensor:
        """
        Encode optical image.
        
        Args:
            optical: (B, C, H, W) optical image
            return_all_tokens: Return all tokens or just CLS
            
        Returns:
            features: (B, D) CLS token or (B, N, D) all tokens
        """
        features = self.optical_encoder(optical)
        
        if return_all_tokens:
            return features
        else:
            return features[:, 0]  # CLS token
    
    def project_sar(self, sar_features: torch.Tensor) -> torch.Tensor:
        """Project SAR features to shared embedding space."""
        return self.sar_projection(sar_features)
    
    def project_optical(self, optical_features: torch.Tensor) -> torch.Tensor:
        """Project optical features to shared embedding space."""
        return self.optical_projection(optical_features)
    
    def forward(
        self,
        sar: torch.Tensor,
        optical: torch.Tensor,
        return_features: bool = False,
        compute_miacl: bool = False
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass for contrastive pretraining.
        
        Args:
            sar: (B, 2, H, W) SAR image
            optical: (B, C, H, W) optical image
            return_features: Also return intermediate features
            compute_miacl: Ignored in base class (used by MOSAICWithMIACL)
            
        Returns:
            dict with:
                - 'sar_embeddings': (B, proj_dim) SAR embeddings
                - 'optical_embeddings': (B, proj_dim) optical embeddings
                - 'sar_features': (B, embed_dim) SAR features (if return_features)
                - 'optical_features': (B, embed_dim) optical features (if return_features)
        """
        # Encode
        sar_features = self.encode_sar(sar)
        optical_features = self.encode_optical(optical)
        
        # Project
        sar_embeddings = self.project_sar(sar_features)
        optical_embeddings = self.project_optical(optical_features)
        
        # Normalize for contrastive learning
        sar_embeddings = F.normalize(sar_embeddings, p=2, dim=-1)
        optical_embeddings = F.normalize(optical_embeddings, p=2, dim=-1)
        
        output = {
            'sar_embeddings': sar_embeddings,
            'optical_embeddings': optical_embeddings
        }
        
        if return_features:
            output['sar_features'] = sar_features
            output['optical_features'] = optical_features
        
        return output
    
    def get_sar_encoder(self) -> nn.Module:
        """Get SAR encoder for downstream tasks."""
        return self.sar_encoder
    
    def get_optical_encoder(self) -> nn.Module:
        """Get optical encoder for downstream tasks."""
        return self.optical_encoder
    
    @torch.no_grad()
    def compute_similarity(self, sar: torch.Tensor, optical: torch.Tensor) -> torch.Tensor:
        """
        Compute cosine similarity between SAR and optical images.
        
        Useful for evaluation and retrieval tasks.
        """
        output = self.forward(sar, optical)
        similarity = torch.sum(
            output['sar_embeddings'] * output['optical_embeddings'],
            dim=-1
        )
        return similarity


class MOSAICWithMIACL(MOSAIC):
    """
    MOSAIC with integrated Cross-Modal MIACL loss.
    
    Adds vegetation index prediction heads for agricultural consistency.
    """
    
    def __init__(
        self,
        miacl_hidden_dim: int = 256,
        ndvi_weight: float = 1.0,
        ndwi_weight: float = 0.5,
        evi_weight: float = 0.5,
        **kwargs
    ):
        super().__init__(**kwargs)
        
        from ..losses.miacl import CrossModalMIACL
        
        self.miacl = CrossModalMIACL(
            embed_dim=self.optical_embed_dim,
            hidden_dim=miacl_hidden_dim,
            ndvi_weight=ndvi_weight,
            ndwi_weight=ndwi_weight,
            evi_weight=evi_weight
        )
    
    def forward(
        self,
        sar: torch.Tensor,
        optical: torch.Tensor,
        return_features: bool = False,
        compute_miacl: bool = True
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with optional MIACL computation.
        """
        # Get base outputs
        output = super().forward(sar, optical, return_features=True)
        
        if compute_miacl:
            # Compute MIACL loss
            miacl_loss, miacl_metrics = self.miacl(
                output['optical_features'],
                optical,
                output['sar_features']
            )
            output['miacl_loss'] = miacl_loss
            output['miacl_metrics'] = miacl_metrics
        
        if not return_features:
            output.pop('sar_features', None)
            output.pop('optical_features', None)
        
        return output


class GatedFusionHead(nn.Module):
    """
    Bidirectional cross-attention fusion with a learned modality gate.

    Each stream attends to the other so tokens can interact before pooling, and
    a gate then decides how much each modality contributes to the final
    embedding. The gate is returned alongside the embedding because it is
    directly interpretable: under cloud cover the optical weight should fall
    and the SAR weight rise, which is the behaviour the cloud-degradation
    experiment measures.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.norm_opt = nn.LayerNorm(embed_dim)
        self.norm_sar = nn.LayerNorm(embed_dim)

        self.opt_attends_sar = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.sar_attends_opt = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )

        self.norm_gate = nn.LayerNorm(2 * embed_dim)
        self.gate = nn.Sequential(
            nn.Linear(2 * embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, 2),
        )

        hidden = int(embed_dim * mlp_ratio)
        self.norm_mlp = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, embed_dim),
        )
        self.norm_out = nn.LayerNorm(embed_dim)
        self.norm_mean = nn.LayerNorm(embed_dim)
        self.output_dim = 2 * embed_dim

    def forward(
        self,
        optical_tokens: torch.Tensor,
        sar_tokens: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            optical_tokens: (B, N, D) including CLS at position 0
            sar_tokens: (B, M, D) including CLS at position 0

        Returns:
            fused: (B, 2D) unified representation, [gated CLS || gated patch-mean]
            gate: (B, 2) softmax weights over [optical, SAR]

        The CLS and patch-mean streams are both kept because the prior MOSAIC
        evaluation protocol probes CLS concatenated with the patch mean;
        emitting the same structure here keeps joint and single-modality
        features at equal dimensionality, so the comparison between them is
        not confounded by feature width.
        """
        opt_n = self.norm_opt(optical_tokens)
        sar_n = self.norm_sar(sar_tokens)

        opt_ctx, _ = self.opt_attends_sar(query=opt_n, key=sar_n, value=sar_n,
                                          need_weights=False)
        sar_ctx, _ = self.sar_attends_opt(query=sar_n, key=opt_n, value=opt_n,
                                          need_weights=False)

        opt_out = optical_tokens + opt_ctx
        sar_out = sar_tokens + sar_ctx

        opt_cls, sar_cls = opt_out[:, 0], sar_out[:, 0]
        opt_mean, sar_mean = opt_out[:, 1:].mean(dim=1), sar_out[:, 1:].mean(dim=1)

        gate = torch.softmax(self.gate(self.norm_gate(
            torch.cat([opt_cls, sar_cls], dim=-1)
        )), dim=-1)
        w_opt, w_sar = gate[:, 0:1], gate[:, 1:2]

        fused_cls = w_opt * opt_cls + w_sar * sar_cls
        fused_mean = w_opt * opt_mean + w_sar * sar_mean

        fused_cls = fused_cls + self.mlp(self.norm_mlp(fused_cls))
        fused = torch.cat([self.norm_out(fused_cls), self.norm_mean(fused_mean)], dim=-1)
        return fused, gate


class UniMOSAIC(MOSAIC):
    """
    Unified, flexible-input cross-sensor model.

    Extends MOSAIC with a gated cross-attention fusion head and modality
    dropout, so a single set of weights serves optical-only, SAR-only and
    joint inference instead of requiring both sensors at test time.

    Missing modalities are represented by learnable [MISSING_OPT] /
    [MISSING_SAR] embeddings rather than zeros, so "absent" is a state the
    model is explicitly trained to recognize.

    The unimodal projection heads are preserved unchanged, which keeps the
    InfoNCE and PASA objectives - and the single-modality evaluation
    protocol from the prior work - exactly as they were.
    """

    def __init__(
        self,
        fusion_heads: int = 8,
        fusion_mlp_ratio: float = 4.0,
        fusion_dropout: float = 0.0,
        p_drop_sar: float = 0.3,
        p_drop_optical: float = 0.3,
        gial_hidden_dim: int = 256,
        gial_indices=None,
        gial_weights: dict = None,
        with_gial: bool = True,
        **kwargs
    ):
        """
        Args:
            fusion_heads: attention heads in the fusion block
            fusion_mlp_ratio: MLP expansion inside the fusion block
            fusion_dropout: dropout inside the fusion block
            p_drop_sar: probability of masking SAR during training
            p_drop_optical: probability of masking optical during training
                (the remaining mass keeps both modalities)
            gial_hidden_dim: hidden width of the CM-GIAL predictor heads
            gial_indices: spectral indices for CM-GIAL; None uses the full set
            gial_weights: per-index loss weights
            with_gial: attach the CM-GIAL module
        """
        super().__init__(**kwargs)

        if p_drop_sar < 0 or p_drop_optical < 0 or p_drop_sar + p_drop_optical > 1:
            raise ValueError(
                f"Invalid modality dropout: p_drop_sar={p_drop_sar}, "
                f"p_drop_optical={p_drop_optical} must be >=0 and sum to <=1"
            )
        self.p_drop_sar = p_drop_sar
        self.p_drop_optical = p_drop_optical

        embed_dim = self.optical_embed_dim
        self.fusion = GatedFusionHead(
            embed_dim=embed_dim,
            num_heads=fusion_heads,
            mlp_ratio=fusion_mlp_ratio,
            dropout=fusion_dropout,
        )

        # Learnable stand-ins for an absent sensor
        self.missing_optical = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.missing_sar = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.missing_optical, std=0.02)
        nn.init.trunc_normal_(self.missing_sar, std=0.02)

        # Projection for the fused stream (unimodal heads stay untouched).
        # The fusion head emits [CLS || patch-mean], hence the 2x input width.
        self.fusion_projection = ProjectionHead(
            input_dim=self.fusion.output_dim,
            hidden_dim=kwargs.get('proj_hidden_dim', 2048),
            output_dim=self.proj_dim,
        )

        self.with_gial = with_gial
        if with_gial:
            from ..losses.miacl import CrossModalGIAL, GIAL_INDICES
            self.gial = CrossModalGIAL(
                embed_dim=embed_dim,
                hidden_dim=gial_hidden_dim,
                indices=gial_indices if gial_indices is not None else GIAL_INDICES,
                weights=gial_weights,
            )

    def sample_modality_mask(self, batch_size: int, device) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Draw per-sample modality dropout decisions.

        Sampling per sample rather than per batch means every step still sees
        all three regimes, which keeps the gradient signal for each pathway
        alive at any batch size.

        Returns:
            (drop_sar, drop_optical) boolean tensors of shape (B,), never both
            true for the same sample.
        """
        r = torch.rand(batch_size, device=device)
        drop_sar = r < self.p_drop_sar
        drop_optical = (r >= self.p_drop_sar) & (r < self.p_drop_sar + self.p_drop_optical)
        return drop_sar, drop_optical

    def _substitute(self, tokens: torch.Tensor, mask: torch.Tensor,
                    placeholder: nn.Parameter) -> torch.Tensor:
        """Replace every token of masked samples with the learnable placeholder."""
        if mask is None or not bool(mask.any()):
            return tokens
        fill = placeholder.expand(tokens.shape[0], tokens.shape[1], -1)
        return torch.where(mask.view(-1, 1, 1), fill.to(tokens.dtype), tokens)

    def forward(
        self,
        sar: torch.Tensor,
        optical: torch.Tensor,
        return_features: bool = False,
        compute_miacl: bool = True,
        compute_gial: bool = None,
        modality: str = 'both',
        apply_modality_dropout: bool = None,
        optical_targets: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            sar: (B, 2, H, W)
            optical: (B, C, H, W)
            return_features: also return pre-projection features
            compute_miacl: alias kept for launcher compatibility
            compute_gial: compute the CM-GIAL term; defaults to compute_miacl
            optical_targets: optical imagery from which to derive the spectral
                index targets, when it differs from the encoder input. Under
                cloud augmentation the encoder sees an obscured scene but the
                indices must describe the true surface, otherwise the model is
                trained to predict properties of the cloud.
            modality: 'both', 'optical' or 'sar'. Inference-time control;
                the absent stream is replaced by its learnable placeholder.
            apply_modality_dropout: override the training-time default
                (dropout is on in training and off in eval)

        Returns:
            dict with unimodal embeddings, the fused embedding, the gate
            weights, and optionally the CM-GIAL loss.
        """
        if modality not in ('both', 'optical', 'sar'):
            raise ValueError(f"modality must be 'both', 'optical' or 'sar', got {modality}")
        if compute_gial is None:
            compute_gial = compute_miacl
        if apply_modality_dropout is None:
            apply_modality_dropout = self.training

        batch_size = sar.shape[0]
        device = sar.device

        sar_tokens = self.sar_encoder(sar)
        optical_tokens = self.optical_encoder(optical)

        # Explicit modality selection takes precedence over random dropout
        if modality == 'optical':
            drop_sar = torch.ones(batch_size, dtype=torch.bool, device=device)
            drop_optical = torch.zeros(batch_size, dtype=torch.bool, device=device)
        elif modality == 'sar':
            drop_sar = torch.zeros(batch_size, dtype=torch.bool, device=device)
            drop_optical = torch.ones(batch_size, dtype=torch.bool, device=device)
        elif apply_modality_dropout:
            drop_sar, drop_optical = self.sample_modality_mask(batch_size, device)
        else:
            drop_sar = torch.zeros(batch_size, dtype=torch.bool, device=device)
            drop_optical = torch.zeros(batch_size, dtype=torch.bool, device=device)

        sar_tokens_f = self._substitute(sar_tokens, drop_sar, self.missing_sar)
        optical_tokens_f = self._substitute(optical_tokens, drop_optical, self.missing_optical)

        fused_features, gate = self.fusion(optical_tokens_f, sar_tokens_f)
        fused_embeddings = F.normalize(self.fusion_projection(fused_features), p=2, dim=-1)

        # Unimodal streams use the un-masked tokens so InfoNCE and PASA see a
        # clean cross-modal pair regardless of what fusion dropped.
        sar_features = sar_tokens[:, 0]
        optical_features = optical_tokens[:, 0]
        sar_embeddings = F.normalize(self.project_sar(sar_features), p=2, dim=-1)
        optical_embeddings = F.normalize(self.project_optical(optical_features), p=2, dim=-1)

        output = {
            'sar_embeddings': sar_embeddings,
            'optical_embeddings': optical_embeddings,
            'fused_embeddings': fused_embeddings,
            'gate': gate,
            'drop_sar': drop_sar,
            'drop_optical': drop_optical,
        }

        if compute_gial and self.with_gial:
            index_source = optical if optical_targets is None else optical_targets
            gial_loss, gial_metrics = self.gial(
                optical_features, index_source, sar_features)
            output['gial_loss'] = gial_loss
            output['gial_metrics'] = gial_metrics
            # Aliases so existing training/eval code paths keep working
            output['miacl_loss'] = gial_loss
            output['miacl_metrics'] = gial_metrics

        if return_features:
            output['sar_features'] = sar_features
            output['optical_features'] = optical_features
            output['fused_features'] = fused_features
            # Raw encoder tokens, so callers needing a second fusion pass (the
            # modality-invariance teacher) can reuse them instead of paying for
            # another encoder forward.
            output['sar_tokens'] = sar_tokens
            output['optical_tokens'] = optical_tokens

        return output

    @torch.no_grad()
    def encode(
        self,
        sar: torch.Tensor = None,
        optical: torch.Tensor = None,
        modality: str = 'both'
    ) -> Dict[str, torch.Tensor]:
        """
        Inference helper for downstream evaluation.

        Accepts a single modality; the missing input is synthesized as zeros
        and then immediately replaced by the learnable placeholder inside
        forward, so callers never need to fabricate a tensor themselves.
        """
        if sar is None and optical is None:
            raise ValueError("Provide at least one of sar or optical")

        if sar is None:
            ref = optical
            sar = torch.zeros(ref.shape[0], self.sar_encoder.in_chans
                              if hasattr(self.sar_encoder, 'in_chans') else 2,
                              ref.shape[2], ref.shape[3],
                              device=ref.device, dtype=ref.dtype)
            modality = 'optical'
        if optical is None:
            ref = sar
            in_ch = self.optical_encoder.patch_embed.proj.weight.shape[1] \
                if hasattr(self.optical_encoder, 'patch_embed') else 12
            optical = torch.zeros(ref.shape[0], in_ch, ref.shape[2], ref.shape[3],
                                  device=ref.device, dtype=ref.dtype)
            modality = 'sar'

        return self.forward(
            sar, optical,
            return_features=True,
            compute_gial=False,
            modality=modality,
            apply_modality_dropout=False,
        )

    def load_mosaic_weights(self, state_dict: Dict[str, torch.Tensor],
                            verbose: bool = True) -> Dict[str, int]:
        """
        Warm-start from a MOSAICWithMIACL checkpoint.

        Encoders and unimodal projections transfer directly. The legacy
        NDVI/NDWI/EVI predictor heads are mapped onto their CM-GIAL
        counterparts; the fusion head, placeholders and new index heads start
        from scratch.
        """
        own = self.state_dict()
        transferable = {
            k: v for k, v in state_dict.items()
            if k in own and own[k].shape == v.shape and not k.startswith('miacl.')
        }
        missing = [k for k in own if k not in transferable]
        own.update(transferable)
        self.load_state_dict(own)

        absorbed = []
        if self.with_gial:
            absorbed = self.gial.load_miacl_heads(state_dict, prefix='miacl.')

        summary = {
            'transferred': len(transferable),
            'newly_initialized': len(missing),
            'gial_heads_warm_started': absorbed,
        }
        if verbose:
            print(f"Warm-start: transferred {summary['transferred']} tensors, "
                  f"{summary['newly_initialized']} newly initialized")
            print(f"  CM-GIAL heads warm-started from CM-MIACL: {absorbed}")
        return summary


def create_uni_mosaic(
    model_size: str = 'base',
    img_size: int = 224,
    proj_dim: int = 512,
    use_checkpoint: bool = True,
    pretrained_optical: bool = False,
    **kwargs
) -> UniMOSAIC:
    """
    Factory for UniMOSAIC.

    pretrained_optical defaults to False because the intended path is
    warm-starting from an existing MOSAIC checkpoint, which would overwrite
    ImageNet weights anyway.
    """
    configs = {
        'small': {'embed_dim': 384, 'depth': 12, 'num_heads': 6},
        'base': {'embed_dim': 768, 'depth': 12, 'num_heads': 12},
        'large': {'embed_dim': 1024, 'depth': 24, 'num_heads': 16},
    }
    if model_size not in configs:
        raise ValueError(f"Unknown model size: {model_size}")

    config = configs[model_size]
    config.update(kwargs)

    return UniMOSAIC(
        img_size=img_size,
        proj_dim=proj_dim,
        use_checkpoint=use_checkpoint,
        pretrained_optical=pretrained_optical,
        **config
    )


def create_mosaic(
    model_size: str = 'base',
    img_size: int = 224,
    proj_dim: int = 512,
    use_checkpoint: bool = True,
    pretrained_optical: bool = True,
    with_miacl: bool = True,
    **kwargs
) -> nn.Module:
    """
    Factory function to create MOSAIC model.
    
    Args:
        model_size: 'small', 'base', or 'large'
        img_size: Input image size
        proj_dim: Projection dimension
        use_checkpoint: Use gradient checkpointing
        pretrained_optical: Use ImageNet pretrained weights (inflated for non-3-channel)
        with_miacl: Include MIACL loss module
    """
    configs = {
        'small': {'embed_dim': 384, 'depth': 12, 'num_heads': 6},
        'base': {'embed_dim': 768, 'depth': 12, 'num_heads': 12},
        'large': {'embed_dim': 1024, 'depth': 24, 'num_heads': 16}
    }
    
    if model_size not in configs:
        raise ValueError(f"Unknown model size: {model_size}")
    
    config = configs[model_size]
    config.update(kwargs)
    
    ModelClass = MOSAICWithMIACL if with_miacl else MOSAIC
    
    return ModelClass(
        img_size=img_size,
        proj_dim=proj_dim,
        use_checkpoint=use_checkpoint,
        pretrained_optical=pretrained_optical,
        **config
    )


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Per component
    components = {}
    if hasattr(model, 'sar_encoder'):
        components['sar_encoder'] = sum(p.numel() for p in model.sar_encoder.parameters())
    if hasattr(model, 'optical_encoder'):
        components['optical_encoder'] = sum(p.numel() for p in model.optical_encoder.parameters())
    if hasattr(model, 'sar_projection'):
        components['sar_projection'] = sum(p.numel() for p in model.sar_projection.parameters())
    if hasattr(model, 'optical_projection'):
        components['optical_projection'] = sum(p.numel() for p in model.optical_projection.parameters())
    if hasattr(model, 'fusion'):
        components['fusion'] = sum(p.numel() for p in model.fusion.parameters())
    if hasattr(model, 'fusion_projection'):
        components['fusion_projection'] = sum(p.numel() for p in model.fusion_projection.parameters())
    if hasattr(model, 'gial'):
        components['gial_heads'] = sum(p.numel() for p in model.gial.parameters())
    
    return {
        'total': total,
        'trainable': trainable,
        'components': components
    }


if __name__ == '__main__':
    print("Testing MOSAIC model...")
    
    # Create model
    model = create_mosaic(
        model_size='base',
        img_size=224,
        proj_dim=512,
        use_checkpoint=False,
        pretrained_optical=False,
        with_miacl=True
    )
    
    # Count parameters
    params = count_parameters(model)
    print(f"\nModel Parameters:")
    print(f"  Total: {params['total'] / 1e6:.2f}M")
    print(f"  Trainable: {params['trainable'] / 1e6:.2f}M")
    for name, count in params['components'].items():
        print(f"  {name}: {count / 1e6:.2f}M")
    
    # Test forward pass (12-band MS input)
    batch_size = 2
    sar = torch.randn(batch_size, 2, 224, 224)
    optical = torch.randn(batch_size, 12, 224, 224)
    
    output = model(sar, optical, return_features=True, compute_miacl=True)
    
    print(f"\nOutput shapes:")
    print(f"  SAR embeddings: {output['sar_embeddings'].shape}")
    print(f"  Optical embeddings: {output['optical_embeddings'].shape}")
    print(f"  SAR features: {output['sar_features'].shape}")
    print(f"  Optical features: {output['optical_features'].shape}")
    
    if 'miacl_loss' in output:
        print(f"\nMIACL Loss: {output['miacl_loss'].item():.4f}")
        print(f"MIACL Metrics: {output['miacl_metrics']}")
    
    # Test similarity computation
    sim = model.compute_similarity(sar, optical)
    print(f"\nSimilarity scores: {sim}")
    
    # ----- UniMOSAIC -----
    print("\n" + "=" * 60)
    print("Testing UniMOSAIC...")
    
    uni = create_uni_mosaic(
        model_size='base', img_size=224, proj_dim=512,
        use_checkpoint=False, pretrained_optical=False,
    )
    uni_params = count_parameters(uni)
    print(f"\nUniMOSAIC parameters: {uni_params['total'] / 1e6:.2f}M")
    for name, count in uni_params['components'].items():
        print(f"  {name}: {count / 1e6:.2f}M")
    base_total = params['total']
    print(f"  overhead vs MOSAIC: "
          f"+{(uni_params['total'] - base_total) / 1e6:.2f}M "
          f"({100 * (uni_params['total'] - base_total) / base_total:.1f}%)")
    
    uni.eval()
    for mode in ('both', 'optical', 'sar'):
        out = uni(sar, optical, modality=mode, compute_gial=True)
        print(f"\nmodality='{mode}': fused {tuple(out['fused_embeddings'].shape)}, "
              f"gate(opt,sar) = {out['gate'].mean(0).tolist()}")
        assert out['fused_embeddings'].shape == (batch_size, 512)
        norms = out['fused_embeddings'].norm(dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4), \
            "fused embeddings must be L2-normalized"
    
    # Single-modality inference must not depend on the absent tensor's content
    out_a = uni(sar, optical, modality='optical')
    out_b = uni(torch.randn_like(sar), optical, modality='optical')
    assert torch.allclose(out_a['fused_embeddings'], out_b['fused_embeddings'], atol=1e-5), \
        "optical-only output must ignore the SAR input entirely"
    print("\nOptical-only inference correctly ignores the SAR tensor")
    
    out_c = uni(sar, torch.randn_like(optical), modality='sar')
    out_d = uni(sar, optical, modality='sar')
    assert torch.allclose(out_c['fused_embeddings'], out_d['fused_embeddings'], atol=1e-5), \
        "SAR-only output must ignore the optical input entirely"
    print("SAR-only inference correctly ignores the optical tensor")
    
    # Modality dropout should follow the configured 30/30/40 split
    uni.train()
    ds, do = uni.sample_modality_mask(200000, torch.device('cpu'))
    frac_sar, frac_opt = ds.float().mean().item(), do.float().mean().item()
    print(f"\nModality dropout over 200k draws: drop_sar={frac_sar:.3f}, "
          f"drop_opt={frac_opt:.3f}, keep_both={1 - frac_sar - frac_opt:.3f}")
    assert abs(frac_sar - 0.3) < 0.01 and abs(frac_opt - 0.3) < 0.01
    assert not (ds & do).any(), "a sample must never drop both modalities"
    
    # encode() helper accepts one modality at a time
    uni.eval()
    enc_opt = uni.encode(optical=optical)
    enc_sar = uni.encode(sar=sar)
    print(f"encode(optical only): {tuple(enc_opt['fused_embeddings'].shape)}")
    print(f"encode(sar only):     {tuple(enc_sar['fused_embeddings'].shape)}")
    
    print("\nAll tests passed!")









