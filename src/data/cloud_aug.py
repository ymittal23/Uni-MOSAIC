"""
Training-time cloud augmentation.

Motivation
----------
Our first Uni-MOSAIC runs trained modality *dropout*: a sensor is either fully
present or replaced by a learned absence embedding. Evaluated on cloud, the
fusion gate turned out to be inert, holding its optical weight at ~0.59 from
clear sky all the way to full overcast. The reason is that dropout only ever
teaches binary presence. A cloudy optical image is not the absence embedding,
it is a plausible-looking image, so nothing in training ever asked the gate to
respond to *degraded* input as opposed to *missing* input.

This module supplies the missing training signal by compositing real cloud
alpha and radiance onto the optical stream at a continuously varying coverage.

Bank split
----------
The cloud bank is also the source of the evaluation sweep. Training and
evaluating on the same 240 cloud fields would let the model memorise them, so
the bank is split into disjoint halves. The split alternates entries after
sorting by coverage, so both halves span the full 0-1 coverage range rather
than one half getting all the thin cloud.
"""

from typing import Optional, Tuple

import numpy as np
import torch


class CloudAugmenter:
    """Composites held-out real clouds onto optical batches during training."""

    def __init__(
        self,
        bank_path: str,
        device: str = 'cuda',
        p_cloud: float = 0.5,
        max_coverage: float = 1.0,
        split: str = 'train',
        seed: int = 0,
    ):
        data = np.load(bank_path)
        alpha = data['alpha'].astype(np.float16)
        radiance = data['radiance'].astype(np.float16)
        coverage = data['coverage'].astype(np.float32)

        # Disjoint, coverage-stratified halves.
        order = np.argsort(coverage)
        take = order[0::2] if split == 'train' else order[1::2]

        self.alpha = torch.from_numpy(alpha[take]).to(device)
        self.radiance = torch.from_numpy(radiance[take]).to(device)
        self.coverage = torch.from_numpy(coverage[take]).to(device)
        self.n = len(take)
        self.p_cloud = p_cloud
        self.max_coverage = max_coverage
        self.device = device
        self.rng = np.random.RandomState(seed)

        print(f"  cloud augmentation: {self.n} held-out fields "
              f"(split={split}), p={p_cloud}, coverage "
              f"{float(self.coverage.min()):.2f}-{float(self.coverage.max()):.2f}")

    @torch.no_grad()
    def __call__(
        self, optical: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns (possibly corrupted optical, mask of corrupted samples, coverage).

        Cloud fields are drawn uniformly, which gives a roughly uniform spread
        of coverage because the bank itself is uniform in coverage. That is what
        we want: the gate has to learn a response across the whole range, not
        just at one operating point.

        Coverage is returned per sample, and is zero for samples left untouched.
        It is the ground truth for how degraded each optical stream now is, which
        makes it available as a supervision target for the gate. Nothing in the
        unsupervised objective uses it; it exists so that a directly supervised
        gate can be compared against one that is only shaped by distillation.
        """
        b = optical.shape[0]
        clouded = torch.from_numpy(
            self.rng.rand(b) < self.p_cloud).to(optical.device)
        coverage = torch.zeros(b, device=optical.device, dtype=torch.float32)
        if not bool(clouded.any()):
            return optical, clouded, coverage

        idx = torch.from_numpy(
            self.rng.randint(0, self.n, size=b)).to(optical.device)
        a = self.alpha[idx].unsqueeze(1).to(optical.dtype)
        r = self.radiance[idx].to(optical.dtype)

        if a.shape[-1] != optical.shape[-1]:
            a = torch.nn.functional.interpolate(
                a.float(), size=optical.shape[-2:], mode='bilinear',
                align_corners=False).to(optical.dtype)
            r = torch.nn.functional.interpolate(
                r.float(), size=optical.shape[-2:], mode='bilinear',
                align_corners=False).to(optical.dtype)

        if self.max_coverage < 1.0:
            a = a * self.max_coverage

        composited = (a * r + (1.0 - a) * optical).clamp(0.0, 1.0)
        # Leave un-selected samples untouched so each batch still contains
        # clear scenes; a batch of uniformly cloudy input would give the gate
        # no contrast to learn from.
        m = clouded.view(-1, 1, 1, 1)
        # Report the coverage each sample actually received, scaled the same way
        # the alpha was, and zero wherever the scene was left alone.
        coverage = torch.where(
            clouded,
            self.coverage[idx].float() * self.max_coverage,
            torch.zeros_like(coverage),
        )
        return torch.where(m, composited, optical), clouded, coverage
