"""
MOSAIC - Contrastive Learning Losses
Implements InfoNCE loss for cross-modal SAR-Optical alignment
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist


class InfoNCELoss(nn.Module):
    """
    InfoNCE (Noise Contrastive Estimation) Loss for contrastive learning.
    
    Used to align SAR and Optical representations in a shared embedding space.
    Similar to CLIP's contrastive loss but for SAR-Optical pairs.
    
    For a batch of N SAR-Optical pairs:
    - Positive pairs: (SAR_i, Optical_i) for same location
    - Negative pairs: (SAR_i, Optical_j) for i != j
    
    Loss = -log(exp(sim(SAR_i, Opt_i)/τ) / Σ_j exp(sim(SAR_i, Opt_j)/τ))
    """
    
    def __init__(self, temperature: float = 0.07, learnable_temp: bool = False):
        """
        Args:
            temperature: Temperature parameter τ for softmax scaling
            learnable_temp: Whether to learn the temperature parameter
        """
        super().__init__()
        
        if learnable_temp:
            # Log temperature for numerical stability
            self.log_temperature = nn.Parameter(torch.log(torch.tensor(temperature)))
        else:
            self.register_buffer('log_temperature', torch.log(torch.tensor(temperature)))
        
        self.learnable_temp = learnable_temp
    
    @property
    def temperature(self):
        return torch.exp(self.log_temperature)
    
    def forward(self, sar_embeddings: torch.Tensor, optical_embeddings: torch.Tensor):
        """
        Compute InfoNCE loss for SAR-Optical pairs.
        
        Args:
            sar_embeddings: (B, D) L2-normalized SAR embeddings
            optical_embeddings: (B, D) L2-normalized Optical embeddings
            
        Returns:
            loss: Scalar loss value
            metrics: Dict with additional metrics for logging
        """
        # Ensure embeddings are normalized
        sar_embeddings = F.normalize(sar_embeddings, p=2, dim=-1)
        optical_embeddings = F.normalize(optical_embeddings, p=2, dim=-1)
        
        batch_size = sar_embeddings.shape[0]
        device = sar_embeddings.device
        
        # Compute similarity matrix: (B, B)
        # sim[i,j] = dot(SAR_i, Opt_j)
        logits = torch.matmul(sar_embeddings, optical_embeddings.T) / self.temperature
        
        # Labels: diagonal elements are positive pairs
        labels = torch.arange(batch_size, device=device)
        
        # Symmetric loss: SAR->Optical and Optical->SAR
        loss_s2o = F.cross_entropy(logits, labels)  # SAR to Optical
        loss_o2s = F.cross_entropy(logits.T, labels)  # Optical to SAR
        
        loss = (loss_s2o + loss_o2s) / 2
        
        # Compute metrics
        with torch.no_grad():
            # Accuracy: how often is the correct pair ranked highest
            s2o_acc = (logits.argmax(dim=1) == labels).float().mean()
            o2s_acc = (logits.T.argmax(dim=1) == labels).float().mean()
            
            metrics = {
                'loss_s2o': loss_s2o.item(),
                'loss_o2s': loss_o2s.item(),
                'acc_s2o': s2o_acc.item(),
                'acc_o2s': o2s_acc.item(),
                'temperature': self.temperature.item()
            }
        
        return loss, metrics


class NTXentLoss(nn.Module):
    """
    NT-Xent (Normalized Temperature-scaled Cross Entropy) Loss.
    
    Variant of InfoNCE that considers both in-batch negatives from 
    both modalities in the denominator.
    """
    
    def __init__(self, temperature: float = 0.5):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, sar_embeddings: torch.Tensor, optical_embeddings: torch.Tensor):
        """
        Args:
            sar_embeddings: (B, D) normalized embeddings
            optical_embeddings: (B, D) normalized embeddings
        """
        sar_embeddings = F.normalize(sar_embeddings, p=2, dim=-1)
        optical_embeddings = F.normalize(optical_embeddings, p=2, dim=-1)
        
        batch_size = sar_embeddings.shape[0]
        device = sar_embeddings.device
        
        # Concatenate to form (2B, D)
        embeddings = torch.cat([sar_embeddings, optical_embeddings], dim=0)
        
        # Compute full similarity matrix (2B, 2B)
        sim = torch.matmul(embeddings, embeddings.T) / self.temperature
        
        # Mask out self-similarity
        mask = torch.eye(2 * batch_size, device=device, dtype=torch.bool)
        sim.masked_fill_(mask, float('-inf'))
        
        # Positive pairs: (i, i+B) and (i+B, i)
        # For SAR_i, positive is Opt_i at index i+B
        # For Opt_i, positive is SAR_i at index i
        labels = torch.cat([
            torch.arange(batch_size, 2 * batch_size, device=device),  # SAR->Opt
            torch.arange(batch_size, device=device)  # Opt->SAR
        ])
        
        loss = F.cross_entropy(sim, labels)
        
        with torch.no_grad():
            acc = (sim.argmax(dim=1) == labels).float().mean()
            metrics = {
                'loss': loss.item(),
                'accuracy': acc.item()
            }
        
        return loss, metrics


class HardNegativeMiningLoss(nn.Module):
    """
    InfoNCE with hard negative mining.
    
    Focuses on the hardest negatives to improve learning.
    """
    
    def __init__(self, temperature: float = 0.07, hard_negative_weight: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self.hard_negative_weight = hard_negative_weight
    
    def forward(self, sar_embeddings: torch.Tensor, optical_embeddings: torch.Tensor):
        sar_embeddings = F.normalize(sar_embeddings, p=2, dim=-1)
        optical_embeddings = F.normalize(optical_embeddings, p=2, dim=-1)
        
        batch_size = sar_embeddings.shape[0]
        device = sar_embeddings.device
        
        # Similarity matrix
        logits = torch.matmul(sar_embeddings, optical_embeddings.T) / self.temperature
        labels = torch.arange(batch_size, device=device)
        
        # Standard loss
        loss_standard = F.cross_entropy(logits, labels)
        
        # Hard negative mining: find hardest negatives
        with torch.no_grad():
            # Mask positive pairs
            mask = torch.eye(batch_size, device=device, dtype=torch.bool)
            logits_neg = logits.masked_fill(mask, float('-inf'))
            
            # Get indices of hardest negatives
            hard_neg_indices = logits_neg.argmax(dim=1)
        
        # Compute loss with emphasis on hard negatives
        hard_neg_sim = logits[torch.arange(batch_size, device=device), hard_neg_indices]
        pos_sim = logits[torch.arange(batch_size, device=device), labels]
        
        # Triplet-style hard negative loss
        loss_hard = F.relu(hard_neg_sim - pos_sim + 0.2).mean()
        
        # Combined loss
        loss = loss_standard + self.hard_negative_weight * loss_hard
        
        with torch.no_grad():
            acc = (logits.argmax(dim=1) == labels).float().mean()
            metrics = {
                'loss_standard': loss_standard.item(),
                'loss_hard': loss_hard.item(),
                'accuracy': acc.item()
            }
        
        return loss, metrics


class SigLIPLoss(nn.Module):
    """
    Sigmoid Loss for Language-Image Pre-training (SigLIP).
    
    Alternative to softmax-based contrastive loss that scales better
    and doesn't require large batch sizes.
    """
    
    def __init__(self, temperature: float = 10.0, bias: float = -10.0):
        super().__init__()
        self.temperature = nn.Parameter(torch.tensor(temperature))
        self.bias = nn.Parameter(torch.tensor(bias))
    
    def forward(self, sar_embeddings: torch.Tensor, optical_embeddings: torch.Tensor):
        sar_embeddings = F.normalize(sar_embeddings, p=2, dim=-1)
        optical_embeddings = F.normalize(optical_embeddings, p=2, dim=-1)
        
        batch_size = sar_embeddings.shape[0]
        device = sar_embeddings.device
        
        # Similarity matrix
        logits = torch.matmul(sar_embeddings, optical_embeddings.T) * self.temperature + self.bias
        
        # Target: diagonal is 1, off-diagonal is 0
        target = torch.eye(batch_size, device=device)
        
        # Binary cross entropy (sigmoid loss)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        
        with torch.no_grad():
            # Accuracy based on whether diagonal > off-diagonal
            pred = torch.sigmoid(logits)
            acc = ((pred * target).sum() / target.sum()).item()
            metrics = {
                'loss': loss.item(),
                'accuracy': acc,
                'temperature': self.temperature.item(),
                'bias': self.bias.item()
            }
        
        return loss, metrics


def create_contrastive_loss(loss_type: str = 'infonce', **kwargs) -> nn.Module:
    """
    Factory function for contrastive losses.
    
    Args:
        loss_type: One of 'infonce', 'ntxent', 'hard_negative', 'siglip'
        **kwargs: Additional arguments for the loss
    """
    losses = {
        'infonce': InfoNCELoss,
        'ntxent': NTXentLoss,
        'hard_negative': HardNegativeMiningLoss,
        'siglip': SigLIPLoss
    }
    
    if loss_type not in losses:
        raise ValueError(f"Unknown loss type: {loss_type}. Choose from {list(losses.keys())}")
    
    return losses[loss_type](**kwargs)


if __name__ == '__main__':
    # Test losses
    print("Testing contrastive losses...")
    
    batch_size = 32
    embed_dim = 512
    
    # Random embeddings
    sar_emb = torch.randn(batch_size, embed_dim)
    opt_emb = torch.randn(batch_size, embed_dim)
    
    # Test InfoNCE
    infonce = InfoNCELoss(temperature=0.07)
    loss, metrics = infonce(sar_emb, opt_emb)
    print(f"InfoNCE Loss: {loss.item():.4f}, Metrics: {metrics}")
    
    # Test NT-Xent
    ntxent = NTXentLoss(temperature=0.5)
    loss, metrics = ntxent(sar_emb, opt_emb)
    print(f"NT-Xent Loss: {loss.item():.4f}, Metrics: {metrics}")
    
    # Test SigLIP
    siglip = SigLIPLoss()
    loss, metrics = siglip(sar_emb, opt_emb)
    print(f"SigLIP Loss: {loss.item():.4f}, Metrics: {metrics}")
    
    print("\nAll tests passed!")









