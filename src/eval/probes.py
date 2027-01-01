"""
kNN and linear probes over cached features.

Both probes operate on precomputed feature matrices, so a full evaluation
sweep costs seconds once features exist. Feature extraction dominates, which
is what makes the cloud-degradation sweep across many corruption levels
affordable.
"""

from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn as nn


def knn_probe(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    test_feats: np.ndarray,
    test_labels: np.ndarray,
    k_values: Sequence[int] = (1, 5, 10, 20),
) -> Dict[str, float]:
    """
    Cosine-metric kNN, matching the protocol used in the prior MOSAIC papers.

    Implemented with a normalized matrix product rather than scikit-learn so a
    27k x 27k similarity sweep stays fast on GPU when available.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    tr = torch.from_numpy(train_feats).float().to(device)
    te = torch.from_numpy(test_feats).float().to(device)
    tr = torch.nn.functional.normalize(tr, p=2, dim=1)
    te = torch.nn.functional.normalize(te, p=2, dim=1)

    tr_lab = torch.from_numpy(train_labels).long().to(device)
    num_classes = int(max(train_labels.max(), test_labels.max())) + 1
    max_k = max(k_values)

    # Chunk the similarity matrix to bound memory on large test sets
    preds = {k: [] for k in k_values}
    chunk = 2048
    for start in range(0, te.shape[0], chunk):
        sim = te[start:start + chunk] @ tr.T
        top_sim, top_idx = sim.topk(max_k, dim=1)
        top_lab = tr_lab[top_idx]
        for k in k_values:
            votes = torch.zeros(top_lab.shape[0], num_classes, device=device)
            # Similarity-weighted votes, the standard cosine-kNN formulation
            votes.scatter_add_(
                1, top_lab[:, :k], top_sim[:, :k].clamp_min(0).float()
            )
            preds[k].append(votes.argmax(dim=1).cpu())

    results = {}
    test_lab = torch.from_numpy(test_labels).long()
    for k in k_values:
        pred = torch.cat(preds[k])
        results[f'knn_{k}'] = float((pred == test_lab).float().mean())
    results['knn_best'] = max(results[f'knn_{k}'] for k in k_values)
    results['knn_best_k'] = int(max(k_values, key=lambda k: results[f'knn_{k}']))
    return results


def linear_probe(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    test_feats: np.ndarray,
    test_labels: np.ndarray,
    epochs: int = 100,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    batch_size: int = 1024,
    seed: int = 42,
    verbose: bool = False,
) -> Dict[str, float]:
    """
    Linear probe on frozen features with AdamW, matching the prior protocol.

    Features are standardized with statistics computed on the training split
    only, which keeps the probe from leaking test information.
    """
    torch.manual_seed(seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    mu = train_feats.mean(axis=0, keepdims=True)
    sigma = train_feats.std(axis=0, keepdims=True) + 1e-6
    tr = torch.from_numpy((train_feats - mu) / sigma).float().to(device)
    te = torch.from_numpy((test_feats - mu) / sigma).float().to(device)
    tr_lab = torch.from_numpy(train_labels).long().to(device)
    te_lab = torch.from_numpy(test_labels).long().to(device)

    num_classes = int(max(train_labels.max(), test_labels.max())) + 1
    clf = nn.Linear(tr.shape[1], num_classes).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    n = tr.shape[0]
    for epoch in range(epochs):
        clf.train()
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            loss = criterion(clf(tr[idx]), tr_lab[idx])
            loss.backward()
            opt.step()
        sched.step()
        if verbose and (epoch + 1) % 25 == 0:
            clf.eval()
            with torch.no_grad():
                acc = (clf(te).argmax(1) == te_lab).float().mean().item()
            print(f"      epoch {epoch + 1}: test acc {acc:.4f}")

    clf.eval()
    with torch.no_grad():
        logits = clf(te)
        pred = logits.argmax(1)
        acc = float((pred == te_lab).float().mean())

        per_class = {}
        for c in range(num_classes):
            mask = te_lab == c
            if mask.any():
                per_class[c] = float((pred[mask] == c).float().mean())

    return {
        'linear': acc,
        'linear_per_class': per_class,
        'linear_mean_per_class': float(np.mean(list(per_class.values()))),
    }


def evaluate_features(
    train_feats: np.ndarray,
    train_labels: np.ndarray,
    test_feats: np.ndarray,
    test_labels: np.ndarray,
    do_linear: bool = True,
    **linear_kwargs,
) -> Dict[str, float]:
    """Run both probes and merge the results."""
    results = knn_probe(train_feats, train_labels, test_feats, test_labels)
    if do_linear:
        results.update(
            linear_probe(train_feats, train_labels, test_feats, test_labels,
                         **linear_kwargs)
        )
    results['feature_dim'] = int(train_feats.shape[1])
    results['n_train'] = int(train_feats.shape[0])
    results['n_test'] = int(test_feats.shape[0])
    return results
