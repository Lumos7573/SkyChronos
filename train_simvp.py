"""Video pretraining and shared two-stage training loop."""
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from dataloader_skygpt import SkyGPTDataset, config
from simvp import LatentAlignedSimVP


def video_model(cfg):
    return LatentAlignedSimVP(
        (cfg.context_length, 3, 64, 64),
        cfg.prediction_length,
        cfg.hid_s,
        cfg.hid_t,
        cfg.n_s,
        cfg.n_t,
        groups=cfg.groups,
    )


def video_loss(model, batch, cfg):
    target = batch["future_images"]
    out = model(batch["images"], target)
    image = F.mse_loss(out["predicted_future_images"], target)
    latent = F.smooth_l1_loss(
        out["predicted_future_latent"], out["target_future_latent"], beta=cfg.latent_huber_beta
    )
    return image + cfg.lambda_latent * latent


def schedule(optimizer, steps, cfg):
    warmup = min(steps - 1, round(steps * cfg.warmup_ratio))

    def multiplier(step):
        if step < warmup:
            return cfg.warmup_start_factor + (1 - cfg.warmup_start_factor) * step / warmup
        progress = (step - warmup) / (steps - warmup)
        return (
            cfg.cosine_min_lr_ratio
            + (1 - cfg.cosine_min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def train(cfg, build, objective, *, video=False):
    world = int(os.getenv("WORLD_SIZE", "1"))
    rank = int(os.getenv("RANK", "0"))
    cuda = torch.cuda.is_available()
    device = (
        torch.device("cuda", int(os.getenv("LOCAL_RANK", "0"))) if cuda else torch.device("cpu")
    )
    if cuda:
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if cuda else "gloo")
    try:
        seed = cfg.seed + rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        training = SkyGPTDataset(cfg, "train", video)
        validation = SkyGPTDataset(cfg, "validation", video)
        sampler = DistributedSampler(training, world, rank, seed=cfg.seed) if world > 1 else None
        options = dict(
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            pin_memory=cuda,
            persistent_workers=cfg.num_workers > 0,
        )
        loader = DataLoader(
            training,
            generator=None if video else torch.Generator().manual_seed(seed),
            sampler=sampler,
            shuffle=sampler is None,
            **options,
        )
        # No padding or duplicate samples during distributed validation.
        valid = DataLoader(
            validation,
            generator=None if video else torch.Generator().manual_seed(seed + world),
            sampler=range(rank, len(validation), world),
            **options,
        )
        model = build(cfg).to(device)
        net = (
            DistributedDataParallel(model, device_ids=[device.index] if cuda else None)
            if world > 1
            else model
        )
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        scheduler = schedule(optimizer, len(loader) * cfg.epochs, cfg)
        amp = cuda and cfg.use_amp
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        best, stale = math.inf, 0

        def loss(module, batch):
            inputs = {k: t.to(device, non_blocking=True) for k, t in batch.items()}
            with torch.autocast(device.type, enabled=amp):
                return objective(module, inputs, cfg)

        for epoch in range(cfg.epochs):
            if sampler is not None:
                sampler.set_epoch(epoch)
            net.train()
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss(net, batch)).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, cfg.gradient_clip_norm)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    scheduler.step()

            net.eval()
            total = torch.zeros((), device=device, dtype=torch.float64)
            with torch.no_grad():
                for batch in valid:
                    total += loss(model, batch) * len(next(iter(batch.values())))
            if world > 1:
                dist.all_reduce(total)
            score = total.item() / len(validation)
            if not math.isfinite(score):
                raise ValueError("Non-finite validation loss")
            if rank == 0:
                print(f"Epoch {epoch + 1}: validation loss {score:.7f}")
            if score < best:
                best, stale = score, 0
                if rank == 0:
                    output = Path(cfg.output_dir)
                    output.mkdir(parents=True, exist_ok=True)
                    state = (
                        {"encoder": model.enc.state_dict(), "dynamics": model.hid.state_dict()}
                        if video
                        else model.state_dict()
                    )
                    torch.save(state, output / "checkpoint.pth")
            else:
                stale += 1
                if stale >= cfg.patience:
                    break
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    train(config("simvp"), video_model, video_loss, video=True)
