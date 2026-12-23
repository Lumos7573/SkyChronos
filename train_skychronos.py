"""Forecast training with the validation-selected video checkpoint."""
from dataloader_skygpt import config
from SkyChronos import SkyChronos, compute_skychronos_loss
from train_simvp import train


def build_model(cfg, *, preload=True):
    video = config("simvp")
    if cfg.use_historical_covariates:
        for key in (
            "context_length",
            "prediction_length",
            "history_stride",
            "future_stride",
            "history_start_offset",
        ):
            if getattr(video, key) != getattr(cfg, key):
                raise ValueError(f"Temporal setting differs between stages: {key}")
    return SkyChronos(cfg, video, preload=preload)


def forecast_loss(model, batch, cfg):
    outputs = model(batch["power"], batch.get("images"))
    module = getattr(model, "module", model)
    return compute_skychronos_loss(
        outputs, batch["target"], module.quantiles, cfg.lambda_median_huber, cfg.huber_beta
    )


if __name__ == "__main__":
    train(config("skychronos"), build_model, forecast_loss)
