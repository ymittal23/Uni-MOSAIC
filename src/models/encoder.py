"""
MOSAIC - ViT Encoders for SAR and Optical modalities
Implements dual encoders with gradient checkpointing for memory efficiency
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial

try:
    import timm
    from timm.models.vision_transformer import VisionTransformer
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False
    print("Warning: timm not available, using basic encoder")


class PatchEmbed(nn.Module):
    """2D Image to Patch Embedding with flexible input channels."""
    
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
    
    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x)  # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class ViTEncoder(nn.Module):
    """
    Vision Transformer Encoder for MOSAIC.
    
    Supports both SAR (2 channels) and Optical (3-4 channels) inputs.
    Uses gradient checkpointing for memory efficiency.
    """
    
    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_chans: int = 3,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        use_checkpoint: bool = True,
        pretrained: bool = False,
        pretrained_model: str = 'vit_base_patch16_224'
    ):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.use_checkpoint = use_checkpoint
        self.in_chans = in_chans
        
        if TIMM_AVAILABLE and pretrained and in_chans == 3:
            # Use pretrained ViT from timm for optical (3-channel)
            self.vit = timm.create_model(
                pretrained_model,
                pretrained=True,
                num_classes=0,  # Remove classification head
                global_pool=''  # No pooling, return all tokens
            )
            self.embed_dim = self.vit.embed_dim
            
            # Enable gradient checkpointing
            if use_checkpoint:
                self.vit.set_grad_checkpointing(enable=True)
        
        elif TIMM_AVAILABLE and pretrained and in_chans != 3:
            # Inflated ImageNet initialization for non-3-channel input.
            # 1. Load pretrained 3-channel ViT
            # 2. Inflate patch embedding from 3 -> in_chans channels
            # 3. All other layers (transformer blocks, pos embed, CLS) from ImageNet
            self.vit = timm.create_model(
                pretrained_model,
                pretrained=True,
                num_classes=0,
                global_pool=''
            )
            self.embed_dim = self.vit.embed_dim
            
            # Inflate the patch embedding
            self._inflate_patch_embed(in_chans)
            
            if use_checkpoint:
                self.vit.set_grad_checkpointing(enable=True)
            
            print(f"[ViTEncoder] Inflated ImageNet patch embed: 3 -> {in_chans} channels")
        
        elif TIMM_AVAILABLE:
            # Create ViT from timm without pretrained weights
            self.vit = timm.create_model(
                pretrained_model,
                pretrained=False,
                num_classes=0,
                global_pool='',
                in_chans=in_chans
            )
            self.embed_dim = self.vit.embed_dim
            
            if use_checkpoint:
                self.vit.set_grad_checkpointing(enable=True)
        
        else:
            # Fallback: Build basic ViT
            self._build_basic_vit(img_size, patch_size, in_chans, embed_dim, 
                                   depth, num_heads, mlp_ratio, drop_rate)
    
    def _inflate_patch_embed(self, target_chans: int):
        """
        Inflate the patch embedding Conv2d from 3 channels to target_chans.
        
        Strategy: repeat the 3-channel kernel along the input-channel dimension
        ceil(target_chans / 3) times, slice to target_chans, then divide by
        (target_chans / 3) to preserve the activation magnitude.
        
        This keeps all other pretrained weights (transformer blocks, positional
        embeddings, CLS token, layer norms) intact from ImageNet.
        """
        old_proj = self.vit.patch_embed.proj  # Conv2d(3, embed_dim, kernel, stride)
        old_weight = old_proj.weight.data     # (embed_dim, 3, kH, kW)
        old_bias = old_proj.bias.data if old_proj.bias is not None else None
        
        embed_dim = old_weight.shape[0]
        kH, kW = old_weight.shape[2], old_weight.shape[3]
        src_chans = old_weight.shape[1]       # 3
        
        # Repeat and slice
        repeats = (target_chans + src_chans - 1) // src_chans  # ceil division
        new_weight = old_weight.repeat(1, repeats, 1, 1)[:, :target_chans, :, :]
        # Scale down to preserve activation magnitude
        new_weight = new_weight * (src_chans / target_chans)
        
        # Create new Conv2d with the target number of input channels
        new_proj = nn.Conv2d(
            target_chans, embed_dim,
            kernel_size=(kH, kW), stride=old_proj.stride,
            padding=old_proj.padding, bias=(old_bias is not None)
        )
        new_proj.weight.data = new_weight
        if old_bias is not None:
            new_proj.bias.data = old_bias  # bias is per output channel, unchanged
        
        # Replace in the model
        self.vit.patch_embed.proj = new_proj
        # Update the in_chans attribute on patch_embed if it exists
        if hasattr(self.vit.patch_embed, 'in_chans'):
            self.vit.patch_embed.in_chans = target_chans
    
    def _build_basic_vit(self, img_size, patch_size, in_chans, embed_dim, 
                         depth, num_heads, mlp_ratio, drop_rate):
        """Build a basic ViT without timm dependency."""
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, drop_rate)
            for _ in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.vit = None  # Flag that we're using basic implementation
        
        # Initialize weights
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
    
    def forward_basic(self, x):
        """Forward pass for basic ViT implementation."""
        B = x.shape[0]
        
        x = self.patch_embed(x)
        
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        
        for blk in self.blocks:
            if self.use_checkpoint and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        
        x = self.norm(x)
        return x
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, C, H, W)
            
        Returns:
            features: (B, num_tokens, embed_dim) - all token features including CLS
        """
        if self.vit is not None:
            # Using timm ViT
            features = self.vit.forward_features(x)
            return features
        else:
            # Using basic implementation
            return self.forward_basic(x)
    
    def get_cls_token(self, x):
        """Get CLS token representation."""
        features = self.forward(x)
        return features[:, 0]  # CLS token is first
    
    def get_patch_tokens(self, x):
        """Get patch token representations (excluding CLS)."""
        features = self.forward(x)
        return features[:, 1:]  # Exclude CLS token


class TransformerBlock(nn.Module):
    """Basic Transformer block."""
    
    def __init__(self, dim, num_heads, mlp_ratio=4.0, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(drop)
        )
    
    def forward(self, x):
        # Self-attention with residual
        x_norm = self.norm1(x)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_out
        
        # MLP with residual
        x = x + self.mlp(self.norm2(x))
        return x


class SAREncoder(ViTEncoder):
    """
    SAR-specific encoder (2 input channels: VV, VH).
    """
    
    def __init__(self, **kwargs):
        kwargs['in_chans'] = 2
        kwargs['pretrained'] = False  # No ImageNet pretrained for 2-channel
        super().__init__(**kwargs)


class OpticalEncoder(ViTEncoder):
    """
    Optical-specific encoder.
    
    Supports 3-channel RGB or 12-channel multispectral (MS-12) input.
    When in_chans == 3: loads ImageNet pretrained weights directly.
    When in_chans != 3: uses inflated ImageNet initialization -- loads
    pretrained 3-channel ViT and inflates the patch embedding to match
    the target number of input channels.
    """
    
    def __init__(self, in_chans=12, pretrained=True, **kwargs):
        kwargs['in_chans'] = in_chans
        kwargs['pretrained'] = pretrained
        super().__init__(**kwargs)


class ProjectionHead(nn.Module):
    """
    MLP Projection head for contrastive learning.
    Maps encoder features to embedding space.
    """
    
    def __init__(self, input_dim: int, hidden_dim: int = 2048, output_dim: int = 512):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim)
        )
    
    def forward(self, x):
        """
        Args:
            x: (B, input_dim) feature vector
        Returns:
            z: (B, output_dim) projected embedding
        """
        return self.net(x)


def create_sar_encoder(
    img_size: int = 224,
    patch_size: int = 16,
    embed_dim: int = 768,
    depth: int = 12,
    num_heads: int = 12,
    use_checkpoint: bool = True
) -> SAREncoder:
    """Factory function for SAR encoder."""
    return SAREncoder(
        img_size=img_size,
        patch_size=patch_size,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        use_checkpoint=use_checkpoint
    )


def create_optical_encoder(
    img_size: int = 224,
    patch_size: int = 16,
    in_chans: int = 12,
    embed_dim: int = 768,
    depth: int = 12,
    num_heads: int = 12,
    use_checkpoint: bool = True,
    pretrained: bool = True
) -> OpticalEncoder:
    """Factory function for Optical encoder."""
    return OpticalEncoder(
        img_size=img_size,
        patch_size=patch_size,
        in_chans=in_chans,
        embed_dim=embed_dim,
        depth=depth,
        num_heads=num_heads,
        use_checkpoint=use_checkpoint,
        pretrained=pretrained
    )


if __name__ == '__main__':
    # Test encoders
    print("Testing encoders...")
    
    # Test SAR encoder
    sar_enc = create_sar_encoder(use_checkpoint=False)
    sar_input = torch.randn(2, 2, 224, 224)
    sar_features = sar_enc(sar_input)
    print(f"SAR encoder output shape: {sar_features.shape}")
    
    # Test Optical encoder (12-band MS input)
    opt_enc = create_optical_encoder(use_checkpoint=False, pretrained=False, in_chans=12)
    opt_input = torch.randn(2, 12, 224, 224)
    opt_features = opt_enc(opt_input)
    print(f"Optical encoder output shape: {opt_features.shape}")
    
    # Test projection head
    proj = ProjectionHead(input_dim=768, output_dim=512)
    cls_token = sar_enc.get_cls_token(sar_input)
    z = proj(cls_token)
    print(f"Projection output shape: {z.shape}")
    
    print("All tests passed!")









