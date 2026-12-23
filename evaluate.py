"""Evaluate raw quantile forecasts in kW for all eight horizons."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataloader_skygpt import SkyGPTDataset, config
from train_skychronos import build_model


def scores(y, pred, q):
    errors = y[:, None] - pred
    pinball = np.maximum(q * errors, (q - 1) * errors)
    crps = 2 * np.trapz(pinball, q, axis=1)
    low, median, high = (pred[:, q.tolist().index(p)] for p in (0.05, 0.5, 0.95))
    ws = high - low + 20 * (np.maximum(low - y, 0) + np.maximum(y - high, 0))
    return {
        "RMSE": np.sqrt(np.mean((median - y) ** 2)),
        "MAE": np.mean(np.abs(median - y)),
        "CRPS": crps.mean(),
        "WS90": ws.mean(),
    }


@torch.no_grad()
def evaluate(model, cfg, split, device):
    dataset = SkyGPTDataset(cfg, split)
    loader = DataLoader(dataset, batch_size=cfg.evaluation_batch_size, num_workers=cfg.num_workers)
    predictions, targets = [], []
    for batch in loader:
        images = batch["images"].to(device) if model.history else None
        result = model(batch["power"].to(device), images)
        predictions.append(result["predictions"].cpu())
        targets.append(batch["target"])

    def to_kw(parts):
        return (torch.cat(parts) * (cfg.pv_max - cfg.pv_min) + cfg.pv_min).numpy().astype(float)

    y, pred = to_kw(targets), to_kw(predictions)
    q = np.asarray(model.quantiles)
    times = pd.to_datetime(dataset.times.astype(str))
    data, metrics = {"current_time": times}, []
    for i, minute in enumerate(dataset.future + 1):
        suffix = f"{minute}min"
        data[f"target_{suffix}"] = y[:, i]
        data[f"median_{suffix}"] = pred[:, model.quantiles.index(0.5), i]
        data[f"target_time_{suffix}"] = times + pd.Timedelta(minutes=int(minute))
        for j, level in enumerate(q):
            data[f"q{level:g}_{suffix}"] = pred[:, j, i]
        metrics.append({"Horizon": suffix, **scores(y[:, i], pred[:, :, i], q)})

    output = Path(cfg.output_dir) / "evaluation" / split
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(output / "predictions_all_horizons.csv", index=False)
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False, float_format="%.2f")


def main():
    cfg = config("skychronos")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, preload=False)
    state = torch.load(
        Path(cfg.output_dir) / "checkpoint.pth", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for split in ("validation", "external_test"):
        evaluate(model, cfg, split, device)


if __name__ == "__main__":
    main()
