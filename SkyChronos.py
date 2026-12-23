"""SkyChronos with patch-wise visual covariates and Chronos-2."""
import math
from typing import List

import torch
from torch import nn
from torch.nn import functional as F
from chronos import Chronos2Model

from simvp import Encoder, Mid_Xnet


class LoRALinear(nn.Module):
    def __init__(
        self, original_linear: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0
    ):
        super().__init__()
        self.linear = original_linear
        self.linear.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.zeros(original_linear.in_features, r))
        self.lora_B = nn.Parameter(torch.zeros(r, original_linear.out_features))
        self.scale = alpha / r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.dropout(x) @ self.lora_A @ self.lora_B * self.scale


def inject_lora_into_model(
    model: nn.Module,
    target_module_names: List[str],
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.0,
) -> nn.Module:
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not name.endswith(tuple(target_module_names)):
            continue
        replacement = LoRALinear(module, r=r, alpha=alpha, dropout=dropout)
        if "." in name:
            parent_name, child_name = name.rsplit(".", 1)
            setattr(model.get_submodule(parent_name), child_name, replacement)
        else:
            setattr(model, name, replacement)
    return model


class VisualCovariateAdapter(nn.Module):
    """PI-VCA maps each latent patch to a bounded visual covariate."""

    def __init__(
        self,
        in_channels: int,
        patch_size: int = 2,
        hidden_dim: int = 1,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.hidden_dim = hidden_dim
        self.projection = nn.Conv2d(
            in_channels,
            hidden_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, feat_seq: torch.Tensor) -> torch.Tensor:
        b, t, c, h, w = feat_seq.shape
        feat_flat = feat_seq.reshape(b * t, c, h, w)
        patch_grid = torch.sigmoid(self.projection(feat_flat))
        return patch_grid.reshape(b, t, -1)


class SkyChronos(nn.Module):
    def __init__(self, cfg, video, *, preload=True):
        super().__init__()
        self.history = cfg.use_historical_covariates
        self.future = cfg.use_future_covariates
        self.horizon = cfg.prediction_length
        if self.future and not self.history:
            raise ValueError("Future visual covariates require historical inputs.")
        backbone = Chronos2Model.from_pretrained(cfg.chronos_name)
        if self.history:
            self.encoder = Encoder(3, video.hid_s, video.n_s)
            self.encoder.requires_grad_(cfg.unfreeze_simvp_encoder)
            if self.future:
                self.dynamics = Mid_Xnet(
                    cfg.context_length * video.hid_s,
                    video.hid_t,
                    video.n_t,
                    [3, 5, 7, 11],
                    video.groups,
                )
                self.dynamics.requires_grad_(not cfg.freeze_visual_dynamics)
            if preload:
                state = torch.load(cfg.simvp_checkpoint, map_location="cpu", weights_only=True)
                self.encoder.load_state_dict(state["encoder"], strict=True)
                if self.future:
                    self.dynamics.load_state_dict(state["dynamics"], strict=True)
            self.adapter = VisualCovariateAdapter(video.hid_s, cfg.adapter_patch_size)
            self.adapter.requires_grad_(not cfg.freeze_adapter)

        self.chronos_model = backbone
        self.quantiles = list(backbone.chronos_config.quantiles)
        self.patch_size = backbone.chronos_config.output_patch_size
        backbone.requires_grad_(not cfg.freeze_chronos)
        if cfg.use_lora:
            if not cfg.freeze_chronos:
                raise ValueError("Set freeze_chronos=true for LoRA training.")
            inject_lora_into_model(
                backbone,
                ["self_attention.q", "self_attention.v"],
                cfg.lora_r,
                cfg.lora_alpha,
                cfg.lora_dropout,
            )
            if not any(isinstance(m, LoRALinear) for m in backbone.modules()):
                raise RuntimeError("Chronos-2 attention projections were not found.")
        backbone.output_patch_embedding.requires_grad_(cfg.unfreeze_output_head)

    def train(self, mode=True):
        super().train(mode)
        for name in ("encoder", "dynamics", "adapter"):
            module = getattr(self, name, None)
            if module is not None and not any(p.requires_grad for p in module.parameters()):
                module.eval()
        return self

    def forward(self, power, images=None):
        batch, length = power.shape
        context = power
        future = mask = None
        series = 1
        if self.history:
            if images is None or images.shape[:2] != power.shape:
                raise ValueError("Expected one sky image per historical PV value.")
            latent = self.encoder(images.flatten(0, 1)).unflatten(0, (batch, length))
            past = self.adapter(latent).transpose(1, 2)
            series += past.size(1)
            context = torch.cat([power[:, None], past], dim=1).flatten(0, 1)
            if self.future:
                predicted = self.dynamics(latent)[:, : self.horizon]
                visual = self.adapter(predicted).transpose(1, 2)
                # The future PV row is always masked.
                future = torch.cat([torch.zeros_like(visual[:, :1]), visual], dim=1)
                mask = torch.ones_like(future)
                mask[:, 0] = 0
                future, mask = future.flatten(0, 1), mask.flatten(0, 1)

        groups = torch.arange(batch, device=power.device).repeat_interleave(series)
        result = self.chronos_model(
            context=context,
            context_mask=torch.isfinite(context).to(context.dtype),
            group_ids=groups,
            future_covariates=future,
            future_covariates_mask=mask,
            num_output_patches=math.ceil(self.horizon / self.patch_size),
        )
        predictions = result.quantile_preds[::series, :, : self.horizon]
        return {"predictions": predictions, "median": predictions[:, self.quantiles.index(0.5)]}


def quantile_loss(
    predictions: torch.Tensor,
    target: torch.Tensor,
    quantiles: List[float],
) -> torch.Tensor:
    q = predictions.new_tensor(quantiles).view(1, -1, 1)
    error = target.to(predictions).unsqueeze(1) - predictions
    loss = torch.maximum(q * error, (q - 1.0) * error)
    return loss.mean()


def compute_skychronos_loss(
    outputs: dict[str, torch.Tensor],
    target_power: torch.Tensor,
    quantiles: List[float],
    lambda_median_huber: float = 1.0,
    huber_beta: float = 1.0,
) -> torch.Tensor:
    predictions = outputs["predictions"]
    target_power = target_power.to(predictions)
    q_loss = quantile_loss(predictions, target_power, quantiles)
    median_loss = F.smooth_l1_loss(outputs["median"], target_power, beta=huber_beta)
    return q_loss + lambda_median_huber * median_loss
