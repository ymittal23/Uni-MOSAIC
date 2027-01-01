"""
Uni-MOSAIC - continual pretraining launcher.

Warm-starts from a converged MOSAIC checkpoint and continues training with the
unified objectives, which is what makes the ICVGIP experiment matrix fit the
available compute: 25 epochs per configuration instead of 200 from scratch.

Objectives
----------
  PASA          soft-target cross-modal alignment. gamma=0 reduces the KL to
                cross-entropy against one-hot targets, i.e. exactly InfoNCE,
                so the "-PASA" ablation is obtained by setting gamma=0 rather
                than by swapping in a different loss.
  CM-GIAL       spectral index regression over the generalized index set.
                The "-CM-GIAL" ablation restricts it to the original
                NDVI/NDWI/EVI triple.
  Fusion align  the fused embedding computed under modality dropout is pulled
                toward the fused embedding computed with both sensors present
                (detached teacher). This is what teaches the model to produce
                a stable representation when a sensor is missing.

Learning rate
-------------
Warm-started weights and freshly initialized modules get separate learning
rates. Training the fusion head at the encoder's rate would either leave it
undertrained or wreck a representation that already took 92 GPU-hours.
"""

import argparse
import copy
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
import torch.optim as optim
import yaml
from torch.amp import autocast

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.losses.miacl import PASALoss, BASE_INDICES, GIAL_INDICES
from src.models.mosaic import create_uni_mosaic, count_parameters
from src.pretrain import MOSAICTrainer, AverageMeter, load_config


def parse_args():
    p = argparse.ArgumentParser(description='Uni-MOSAIC continual pretraining')
    p.add_argument('--config', type=str, default='configs/pretrain_uni.yaml')
    p.add_argument('--output_dir', type=str, default='experiments/uni_full')
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--resume', type=str, default=None,
                   help='Resume an interrupted Uni-MOSAIC run')
    p.add_argument('--warm-start', type=str, default=None,
                   help='MOSAIC checkpoint to initialize from (overrides config)')
    # Branch overrides so the ablations do not each need their own YAML
    p.add_argument('--gamma', type=float, default=None,
                   help='PASA mixing weight; 0 disables PASA (= InfoNCE)')
    p.add_argument('--epochs', type=int, default=None)
    p.add_argument('--seed', type=int, default=0,
                   help='Seeds init, dropout masks, cloud draws and batch order')
    p.add_argument('--indices', type=str, default=None,
                   help="'base' for NDVI/NDWI/EVI, 'gial' for the full set")
    p.add_argument('--no-fusion', action='store_true',
                   help='Disable modality dropout and the fusion objective')
    p.add_argument('--tag', type=str, default=None,
                   help='Label recorded in the checkpoint for bookkeeping')
    p.add_argument('--max-batches', type=int, default=None,
                   help='Stop each epoch early; for smoke tests only')
    p.add_argument('--cloud-aug', action='store_true',
                   help='Composite held-out real clouds onto the optical stream '
                        'during training, so the fusion gate is exposed to '
                        'continuous degradation and not only binary absence')
    p.add_argument('--p-cloud', type=float, default=None,
                   help='Per-sample probability of cloud augmentation')
    p.add_argument('--anchor-weight', type=float, default=None,
                   help='Weight on the clear-input anchor. The cloud term is an '
                        'order of magnitude larger in absolute value, so without '
                        'a heavier anchor it lowers the gate on clear input too '
                        'and no clear/cloudy separation appears.')
    p.add_argument('--cloud-weight', type=float, default=None,
                   help='Weight on the cloud-invariance term')
    p.add_argument('--gate-supervision', type=float, default=None,
                   help='Weight on direct gate supervision against known cloud '
                        'coverage, target (1-c)/(2-c). Control arm for whether a '
                        'well-calibrated gate beats a constant one. Needs '
                        '--cloud-aug for the labels.')
    p.add_argument('--frozen-teacher', action='store_true',
                   help='Pin the fusion distillation target to the warm-start '
                        'weights. Without this the live fusion block is its own '
                        'teacher and the objective can be satisfied by closing '
                        'the optical gate rather than by tolerating degradation.')
    p.add_argument('--train-only', type=str, default=None,
                   help='Comma-separated parameter-name prefixes to train; '
                        'everything else is frozen at its warm-start value.')
    p.add_argument('--cache-dir', type=str, default=None,
                   help='Override the memmap cache. Selecting a region-sorted '
                        'cache makes batches region-coherent, which is how '
                        'batch composition is varied as an experiment.')
    return p.parse_args()


class UniMOSAICTrainer(MOSAICTrainer):
    """Continual-pretraining trainer for UniMOSAIC."""

    max_batches = None

    def _init_model(self):
        model_config = self.config.get('model', {})
        data_config = self.config.get('data', {})
        loss_config = self.config.get('loss', {})

        index_set = loss_config.get('indices', 'gial')
        indices = BASE_INDICES if index_set == 'base' else GIAL_INDICES

        self.model = create_uni_mosaic(
            model_size=model_config.get('size', 'base'),
            img_size=model_config.get('img_size', 224),
            proj_dim=model_config.get('proj_dim', 512),
            use_checkpoint=model_config.get('use_checkpoint', True),
            pretrained_optical=model_config.get('pretrained_optical', False),
            optical_channels=data_config.get('optical_channels', 12),
            fusion_heads=model_config.get('fusion_heads', 8),
            fusion_mlp_ratio=model_config.get('fusion_mlp_ratio', 4.0),
            fusion_dropout=model_config.get('fusion_dropout', 0.0),
            p_drop_sar=model_config.get('p_drop_sar', 0.3),
            p_drop_optical=model_config.get('p_drop_optical', 0.3),
            gial_indices=indices,
            gial_weights=loss_config.get('index_weights'),
            with_gial=True,
        )

        # Warm start before moving to device so the load stays on CPU
        warm_start = model_config.get('warm_start')
        self.warm_start_summary = None
        if warm_start:
            if not os.path.exists(warm_start):
                raise FileNotFoundError(f"Warm-start checkpoint not found: {warm_start}")
            print(f"\nWarm-starting from {warm_start}")
            ckpt = torch.load(warm_start, map_location='cpu', weights_only=False)
            state = ckpt.get('model_state_dict', ckpt)
            self.warm_start_summary = self.model.load_mosaic_weights(state)
            print(f"  parent epoch: {ckpt.get('epoch', 'unknown')}")
            # Kept for the frozen distillation teacher. Taking it here rather
            # than copying the live modules later matters on resume: the trainer
            # restores its own newer weights after this point, and a teacher
            # copied from those would drift with the student it is meant to pin.
            self._warm_fusion_state = {
                k: v.clone() for k, v in state.items()
                if k.startswith('fusion.') or k.startswith('fusion_projection.')
            }
        else:
            print("\nNo warm start: training from initialization")

        self.model = self.model.to(self.device)

        params = count_parameters(self.model)
        print(f"\nModel Parameters: {params['total'] / 1e6:.2f}M")
        for name, count in params['components'].items():
            print(f"  {name}: {count / 1e6:.2f}M")
        print(f"CM-GIAL indices: {list(indices)}")

    def _init_losses(self):
        loss_config = self.config.get('loss', {})

        self.gamma = loss_config.get('gamma', 0.1)
        self.pasa = PASALoss(
            temperature=loss_config.get('temperature', 0.07),
            gamma=self.gamma,
            target_temperature=loss_config.get('target_temperature', 0.1),
            indices=GIAL_INDICES,
        )

        self.contrastive_weight = loss_config.get('contrastive_weight', 1.0)
        self.miacl_weight = loss_config.get('gial_weight', loss_config.get('miacl_weight', 0.1))
        self.fusion_weight = loss_config.get('fusion_weight', 1.0)
        self.use_fusion = loss_config.get('use_fusion', True)
        self.anchor_weight = loss_config.get('anchor_weight', 1.0)

        print(f"\nObjective: contrastive={self.contrastive_weight} "
              f"(PASA gamma={self.gamma}), gial={self.miacl_weight}, "
              f"fusion={self.fusion_weight if self.use_fusion else 0.0}")

        # The fusion terms are distillations toward a clear-input target. Using
        # the live fusion block as its own teacher makes them self-defeating:
        # closing the optical gate degrades student and teacher together, so
        # they can agree by discarding optical instead of by tolerating cloud.
        # A run did exactly that, driving the gate 0.39 -> 0.17 over three epochs
        # while the cloud term fell 0.082 -> 0.021 and the clear/cloudy gap
        # closed to zero. Pinning the teacher at warm-start weights removes the
        # shortcut: the target still mixes optical, so a closed gate now costs
        # loss rather than saving it.
        self.teacher_fusion = None
        self.teacher_projection = None
        if self.use_fusion and loss_config.get('frozen_teacher', False):
            warm = getattr(self, '_warm_fusion_state', None)
            if not warm:
                raise ValueError(
                    "frozen_teacher requires a warm start whose checkpoint "
                    "already contains trained fusion weights. The fusion block "
                    "is new in Uni-MOSAIC, so warm-starting from the MOSAIC "
                    "parent would freeze a randomly initialized teacher.")
            self.teacher_fusion = copy.deepcopy(self.model.fusion)
            self.teacher_projection = copy.deepcopy(self.model.fusion_projection)
            self.teacher_fusion.load_state_dict(
                {k[len('fusion.'):]: v for k, v in warm.items()
                 if k.startswith('fusion.')})
            self.teacher_projection.load_state_dict(
                {k[len('fusion_projection.'):]: v for k, v in warm.items()
                 if k.startswith('fusion_projection.')})
            for mod in (self.teacher_fusion, self.teacher_projection):
                mod.to(self.device).requires_grad_(False)
                # Deliberately left in train() mode. The live model trains in
                # that mode, so batch-statistic normalization keeps the teacher
                # numerically comparable to the one it replaces and the frozen
                # weights remain the only change.
                mod.train()
            print("Frozen fusion teacher: target pinned to warm-start weights")

        # Cloud augmentation. Off by default so existing branches reproduce.
        self.cloud_aug = None
        cloud_config = self.config.get('cloud_aug', {})
        self.cloud_weight = cloud_config.get('weight', 1.0)
        if cloud_config.get('enabled', False):
            from src.data.cloud_aug import CloudAugmenter
            self.cloud_aug = CloudAugmenter(
                bank_path=cloud_config.get(
                    'bank', 'experiments/cloud_bank/cloud_bank.npz'),
                device=self.device,
                # Every sample is composited, with coverage varying across the
                # bank's full range. A per-sample skip probability would waste
                # the extra encoder pass on scenes it left untouched.
                p_cloud=cloud_config.get('p_cloud', 1.0),
                split='train',
                seed=cloud_config.get('seed', 0),
            )
            print(f"Cloud-degradation objective: weight={self.cloud_weight}")

        # Direct gate supervision against known coverage. Zero by default, so
        # the unsupervised runs are unchanged; this is the control arm.
        self.gate_sup_weight = cloud_config.get('gate_supervision_weight', 0.0)
        if self.gate_sup_weight > 0.0:
            if self.cloud_aug is None:
                raise ValueError(
                    'gate supervision needs cloud augmentation to supply the '
                    'coverage labels; pass --cloud-aug as well')
            print(f"Supervised gate: weight={self.gate_sup_weight}, "
                  f"target (1-c)/(2-c)")

    def _init_optimizer(self):
        """Two parameter groups: slow for warm-started weights, fast for new ones."""
        opt_config = self.config.get('optimizer', {})
        base_lr = opt_config.get('lr', 2e-5)
        new_lr = opt_config.get('new_module_lr', 1e-4)

        # Gate-only calibration: every other weight keeps its warm-start value,
        # so any accuracy change is attributable to the gate alone.
        train_only = self.config.get('training', {}).get('train_only')
        if train_only:
            prefixes = tuple(train_only)
            for name, param in self.model.named_parameters():
                param.requires_grad_(name.startswith(prefixes))
            trainable = [n for n, p in self.model.named_parameters() if p.requires_grad]
            if not trainable:
                raise ValueError(f'train_only {prefixes} matched no parameters')
            print(f"Training only {len(trainable)} tensors matching {prefixes}")

        new_prefixes = ('fusion', 'fusion_projection', 'missing_optical', 'missing_sar')
        new_params, base_params = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith(new_prefixes) or self._is_fresh_gial_head(name):
                new_params.append(param)
            else:
                base_params.append(param)

        self.optimizer = optim.AdamW(
            [
                {'params': base_params, 'lr': base_lr, 'name': 'warm_started'},
                {'params': new_params, 'lr': new_lr, 'name': 'new_modules'},
            ],
            weight_decay=opt_config.get('weight_decay', 0.05),
            betas=(opt_config.get('beta1', 0.9), opt_config.get('beta2', 0.999)),
        )
        print(f"Optimizer: {len(base_params)} warm-started tensors @ lr={base_lr}, "
              f"{len(new_params)} new tensors @ lr={new_lr}")

        sched_config = self.config.get('scheduler', {})
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.get('training', {}).get('epochs', 25),
            eta_min=sched_config.get('min_lr', 1e-7),
        )

        from torch.amp import GradScaler
        self.scaler = GradScaler('cuda')
        self.accumulation_steps = self.config.get('training', {}).get('accumulation_steps', 4)

    def _init_dataloaders(self):
        """Prefer the memmap cache; fall back to reading TIFFs directly."""
        data_config = self.config.get('data', {})
        cache_dir = data_config.get('cache_dir')

        if cache_dir and os.path.exists(os.path.join(cache_dir, 'train_meta.json')):
            from src.data.sen12ms_cached import create_cached_dataloaders
            print(f"\nUsing memmap cache at {cache_dir}")
            self.dataloaders = create_cached_dataloaders(
                cache_dir=cache_dir,
                batch_size=data_config.get('batch_size', 128),
                num_workers=data_config.get('num_workers', 8),
                optical_channels=data_config.get('optical_channels', 12),
                block_size=data_config.get('block_size', 512),
            )
        else:
            if cache_dir:
                print(f"\nCache {cache_dir} not found; falling back to TIFF loading")
            super()._init_dataloaders()
            return

        print("\nDataset sizes:")
        for split, loader in self.dataloaders.items():
            print(f"  {split}: {len(loader.dataset)} samples, {len(loader)} batches")

    def _is_fresh_gial_head(self, name: str) -> bool:
        """Index heads with no CM-MIACL counterpart start cold and need the higher LR."""
        if not name.startswith('gial.predictors.'):
            return False
        head = name.split('.')[2]
        warm = (self.warm_start_summary or {}).get('gial_heads_warm_started', [])
        return head not in warm

    def _compute_losses(self, sar, optical):
        """Shared by train and validate so both report identical quantities."""
        # Cloud never reaches the contrastive or index objectives. An opaque
        # cloud field carries no scene information, so asking InfoNCE to align
        # it with its SAR counterpart is an impossible target: in a six-batch
        # test that gradient alone drove cross-modal accuracy from 0.997 to
        # 0.672. Degradation is therefore routed only through the fusion
        # pathway, which is the part that has to learn to distrust optical.
        output = self.model(
            sar, optical,
            return_features=True,
            compute_gial=True,
            apply_modality_dropout=self.use_fusion and self.model.training,
        )

        contrastive_loss, contrastive_metrics = self.pasa(
            output['sar_embeddings'], output['optical_embeddings'], optical
        )
        gial_loss = output.get('gial_loss', torch.zeros((), device=sar.device))

        fusion_loss = torch.zeros((), device=sar.device)
        cloud_loss = torch.zeros((), device=sar.device)
        anchor_loss = torch.zeros((), device=sar.device)
        gate_sup_loss = torch.zeros((), device=sar.device)
        gate_cloudy = None
        gate_clear = None
        if self.use_fusion:
            # Teacher: identical encoder tokens, nothing masked. Only the fusion
            # block is recomputed, so this costs a fraction of a forward pass.
            with torch.no_grad():
                fuse = (self.teacher_fusion if self.teacher_fusion is not None
                        else self.model.fusion)
                project = (self.teacher_projection if self.teacher_projection
                           is not None else self.model.fusion_projection)
                teacher = fuse(output['optical_tokens'], output['sar_tokens'])[0]
                teacher = F.normalize(project(teacher), p=2, dim=-1)
            # Restricted to samples that actually lost a modality, which is what
            # this term is about and what the ablation branches measured. With a
            # live teacher intact samples were zero by construction; with a
            # frozen one they would instead penalize any drift from the
            # warm-start fusion, a different objective that we are not testing.
            dropped = (output['drop_sar'] | output['drop_optical']).float()
            per_sample = 1.0 - (output['fused_embeddings'] * teacher).sum(-1)
            fusion_loss = (per_sample * dropped).sum() / dropped.sum().clamp_min(1.0)

            # Anchor: intact samples are held at the frozen teacher's clear-input
            # behavior. Without it the objective is one-sided. Nothing rewards
            # relying on optical when optical is good, because intact samples are
            # excluded from the term above, while the cloud term below pushes
            # optical reliance down on every sample. The only equilibrium is a
            # closed gate, and measurements confirmed it: the gate fell 0.016 per
            # step with the clear and cloudy values staying within 0.005 of each
            # other. Pinning clear behavior leaves cloud as the only thing the
            # gate can respond to, which is the response we want to measure.
            intact = 1.0 - dropped
            if self.teacher_fusion is not None:
                anchor_loss = ((per_sample * intact).sum()
                               / intact.sum().clamp_min(1.0))

            # Gate readings are restricted to intact samples so the clear/cloudy
            # comparison is over the same scenes and is not diluted by samples
            # whose optical stream was replaced by the absence embedding.
            keep = intact.bool()
            if keep.any():
                gate_clear = output['gate'][keep, 0].mean().item()

            if self.cloud_aug is not None and self.model.training:
                # A second student, degraded rather than missing. Pulling its
                # fused embedding toward the clear teacher is what gives the
                # gate a reason to respond to cloud at all; coverage varies
                # continuously across the batch so it learns a response over
                # the whole range instead of at one operating point.
                cloudy, _, coverage = self.cloud_aug(optical)
                cloudy_tokens = self.model.optical_encoder(cloudy)
                student_opt = self.model._substitute(
                    cloudy_tokens, output['drop_optical'], self.model.missing_optical)
                student_sar = self.model._substitute(
                    output['sar_tokens'], output['drop_sar'], self.model.missing_sar)
                fused_cloudy, gate_c = self.model.fusion(student_opt, student_sar)
                cloudy_emb = F.normalize(
                    self.model.fusion_projection(fused_cloudy), p=2, dim=-1)
                cloud_loss = (1.0 - (cloudy_emb * teacher).sum(-1)).mean()
                if keep.any():
                    gate_cloudy = gate_c[keep, 0].mean().item()

                if self.gate_sup_weight > 0.0:
                    # Supervise the gate directly against known coverage, to
                    # separate two explanations of our earlier finding that a
                    # constant gate outperforms the learned one: that per-scene
                    # reweighting is useless here, or merely that distillation
                    # trains the gate badly.
                    #
                    # Target: treat SAR reliability as 1 and optical as (1-c),
                    # so the softmax weight optical deserves is
                    # (1-c)/((1-c)+1). At c=0 this is exactly 0.5, the constant
                    # that won, so a supervised gate strictly generalizes it and
                    # can only lose by reweighting badly.
                    c = coverage.clamp(0.0, 1.0)
                    target = (1.0 - c) / (2.0 - c)
                    # Only where optical is genuinely present: if it was dropped,
                    # the gate should be reacting to absence, not to coverage.
                    present = (1.0 - output['drop_optical'].float()).view(-1)
                    if present.sum() > 0:
                        se = (gate_c[:, 0] - target.to(gate_c.dtype)) ** 2
                        gate_sup_loss = ((se * present).sum()
                                         / present.sum().clamp_min(1.0))

        loss = (
            self.contrastive_weight * contrastive_loss
            + self.miacl_weight * gial_loss
            + (self.fusion_weight * fusion_loss if self.use_fusion else 0.0)
            + (self.cloud_weight * cloud_loss if self.use_fusion else 0.0)
            + (self.anchor_weight * anchor_loss if self.use_fusion else 0.0)
            + (self.gate_sup_weight * gate_sup_loss if self.use_fusion else 0.0)
        )

        metrics = {
            'contrastive': contrastive_loss.item(),
            'miacl': gial_loss.item() if isinstance(gial_loss, torch.Tensor) else gial_loss,
            'fusion': fusion_loss.item() if isinstance(fusion_loss, torch.Tensor) else fusion_loss,
            'cloud': cloud_loss.item() if isinstance(cloud_loss, torch.Tensor) else cloud_loss,
            'anchor': anchor_loss.item() if isinstance(anchor_loss, torch.Tensor) else anchor_loss,
            'gate_sup': gate_sup_loss.item() if isinstance(gate_sup_loss, torch.Tensor)
                        else gate_sup_loss,
            'acc_s2o': contrastive_metrics['pasa_acc_s2o'],
            'acc_o2s': contrastive_metrics['pasa_acc_o2s'],
            'gate_optical': output['gate'][:, 0].mean().item(),
            # Clear and degraded gate on the same intact scenes. The gap between
            # them is the quantity the whole intervention is meant to open up.
            'gate_clear': gate_clear if gate_clear is not None
                          else output['gate'][:, 0].mean().item(),
            'gate_cloudy': gate_cloudy if gate_cloudy is not None
                           else (gate_clear if gate_clear is not None
                                 else output['gate'][:, 0].mean().item()),
        }
        return loss, metrics

    def _meters(self):
        return {k: AverageMeter() for k in
                ('loss', 'contrastive', 'miacl', 'fusion', 'cloud', 'anchor',
                 'gate_sup', 'acc_s2o', 'acc_o2s', 'gate_optical', 'gate_clear',
                 'gate_cloudy')}

    def train_epoch(self) -> dict:
        self.model.train()
        meters = self._meters()
        self.optimizer.zero_grad()

        loader = self.dataloaders['train']
        # Re-randomize the batch layout so epochs do not repeat the same sample
        # groupings. The cached loader drives batching through batch_sampler.
        for attr in ('batch_sampler', 'sampler'):
            s = getattr(loader, attr, None)
            if s is not None and hasattr(s, 'set_epoch'):
                s.set_epoch(self.epoch)
                break
        for batch_idx, batch in enumerate(loader):
            if self.max_batches is not None and batch_idx >= self.max_batches:
                break
            sar = batch['sar'].to(self.device, non_blocking=True)
            optical = batch['optical'].to(self.device, non_blocking=True)

            with autocast('cuda'):
                loss, metrics = self._compute_losses(sar, optical)
                scaled = loss / self.accumulation_steps

            total_loss_val = loss.item()
            if not (torch.isnan(scaled) or torch.isinf(scaled)):
                self.scaler.scale(scaled).backward()
                if (batch_idx + 1) % self.accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    self.global_step += 1
            else:
                self.optimizer.zero_grad()

            bs = sar.shape[0]
            meters['loss'].update(total_loss_val, bs)
            for k, v in metrics.items():
                meters[k].update(v, bs)

            if batch_idx % 25 == 0:
                print(f"  Batch {batch_idx}/{len(loader)}: "
                      f"Loss={meters['loss'].avg:.4f} "
                      f"NCE={meters['contrastive'].avg:.4f} "
                      f"GIAL={meters['miacl'].avg:.4f} "
                      f"Fus={meters['fusion'].avg:.4f} "
                      f"Acc={meters['acc_s2o'].avg:.4f} "
                      f"gate={meters['gate_clear'].avg:.3f}/"
                      f"{meters['gate_cloudy'].avg:.3f}", flush=True)

        return {k: v.avg for k, v in meters.items()}

    def save_checkpoint(self, filename: str, is_best: bool = False):
        """
        Serialize once, then copy.

        The base trainer calls torch.save separately for latest / best /
        epoch_N, which re-serializes the same ~2.5 GB object up to three times
        per epoch and was killing the process mid-write. Writing once to a
        temporary file, renaming it into place atomically, and byte-copying the
        duplicates avoids both the repeated serialization and the risk of a
        half-written checkpoint being mistaken for a complete one.
        """
        ckpt_dir = self.output_dir / 'checkpoints'
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        target = ckpt_dir / filename
        tmp = ckpt_dir / f'.{filename}.tmp'

        # The archival epoch_N.pt is byte-identical to the latest.pt written
        # moments earlier in the same epoch, so copy rather than re-serialize.
        latest = ckpt_dir / 'latest.pt'
        if (filename != 'latest.pt'
                and getattr(self, '_last_serialized_epoch', None) == self.epoch
                and latest.exists()):
            shutil.copyfile(latest, target)
            if is_best:
                shutil.copyfile(latest, ckpt_dir / 'best.pt')
            return

        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'best_loss': self.best_loss,
            'config': self.config,
            'history': self.history,
        }

        with open(tmp, 'wb') as f:
            torch.save(checkpoint, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)

        del checkpoint
        if filename == 'latest.pt':
            self._last_serialized_epoch = self.epoch
        if is_best:
            shutil.copyfile(target, ckpt_dir / 'best.pt')

    @torch.no_grad()
    def validate(self) -> dict:
        self.model.train()  # keep BN on batch stats, matching the base trainer
        meters = self._meters()

        for batch_idx, batch in enumerate(self.dataloaders['val']):
            if self.max_batches is not None and batch_idx >= self.max_batches:
                break
            sar = batch['sar'].to(self.device, non_blocking=True)
            optical = batch['optical'].to(self.device, non_blocking=True)
            with autocast('cuda'):
                loss, metrics = self._compute_losses(sar, optical)
            bs = sar.shape[0]
            meters['loss'].update(loss.item(), bs)
            for k, v in metrics.items():
                meters[k].update(v, bs)

        return {k: v.avg for k, v in meters.items()}


def apply_overrides(config: dict, args) -> dict:
    """CLI overrides so all four branches share one YAML."""
    config.setdefault('model', {})
    config.setdefault('loss', {})
    config.setdefault('training', {})

    if args.warm_start:
        config['model']['warm_start'] = args.warm_start
    if args.gamma is not None:
        config['loss']['gamma'] = args.gamma
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if args.indices is not None:
        config['loss']['indices'] = args.indices
    if args.cache_dir is not None:
        config.setdefault('data', {})['cache_dir'] = args.cache_dir
    if args.cloud_aug:
        config.setdefault('cloud_aug', {})['enabled'] = True
    if args.p_cloud is not None:
        config.setdefault('cloud_aug', {})['p_cloud'] = args.p_cloud
    if args.frozen_teacher:
        config['loss']['frozen_teacher'] = True
    if args.anchor_weight is not None:
        config['loss']['anchor_weight'] = args.anchor_weight
    if args.cloud_weight is not None:
        config.setdefault('cloud_aug', {})['weight'] = args.cloud_weight
    if args.gate_supervision is not None:
        config.setdefault('cloud_aug', {})['gate_supervision_weight'] = \
            args.gate_supervision
    if args.train_only:
        config['training']['train_only'] = [s.strip() for s in args.train_only.split(',')]
    if args.no_fusion:
        config['loss']['use_fusion'] = False
        config['model']['p_drop_sar'] = 0.0
        config['model']['p_drop_optical'] = 0.0
    if args.tag:
        config.setdefault('experiment', {})['tag'] = args.tag
    return config


def main():
    args = parse_args()
    config = load_config(args.config) if os.path.exists(args.config) else {}
    config = apply_overrides(config, args)

    # Seeding every source of randomness, so that replicate runs differ only in
    # the seed and each is reproducible. Without this, run-to-run differences in
    # the gate response could not be attributed: the fusion head's initialization,
    # the modality-dropout masks, the choice of cloud field per sample and the
    # order of cache blocks would all vary uncontrolled. The cloud augmenter draws
    # from its own generator, so it is seeded through the config rather than the
    # global state.
    seed = config.setdefault('training', {}).setdefault('seed', args.seed)
    import random as _random
    import numpy as _np
    _random.seed(seed)
    _np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    config.setdefault('cloud_aug', {}).setdefault('seed', seed)

    print("=" * 70)
    print(f"Uni-MOSAIC continual pretraining -> {args.output_dir}")
    print(f"  tag:     {config.get('experiment', {}).get('tag', 'untagged')}")
    print(f"  seed:    {seed}")
    print(f"  epochs:  {config.get('training', {}).get('epochs')}")
    print(f"  gamma:   {config.get('loss', {}).get('gamma')}")
    print(f"  indices: {config.get('loss', {}).get('indices', 'gial')}")
    print(f"  fusion:  {config.get('loss', {}).get('use_fusion', True)}")
    print("=" * 70)

    trainer = UniMOSAICTrainer(
        config=config, output_dir=args.output_dir, device=args.device
    )
    trainer.max_batches = args.max_batches
    if args.resume:
        trainer.load_checkpoint(args.resume)

    start = time.time()
    trainer.train()

    summary = {
        'tag': config.get('experiment', {}).get('tag'),
        'seed': config.get('training', {}).get('seed'),
        'gamma': config.get('loss', {}).get('gamma'),
        'indices': config.get('loss', {}).get('indices', 'gial'),
        'use_fusion': config.get('loss', {}).get('use_fusion', True),
        'cloud_aug': config.get('cloud_aug', {}).get('enabled', False),
        'frozen_teacher': config.get('loss', {}).get('frozen_teacher', False),
        'p_cloud': config.get('cloud_aug', {}).get('p_cloud', 0.5)
                   if config.get('cloud_aug', {}).get('enabled', False) else None,
        'epochs': config.get('training', {}).get('epochs'),
        'hours': (time.time() - start) / 3600.0,
        'best_loss': trainer.best_loss,
        'final_val': trainer.history['val'][-1] if trainer.history['val'] else None,
    }
    with open(Path(args.output_dir) / 'run_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary: {json.dumps(summary, indent=2)}")


if __name__ == '__main__':
    main()
