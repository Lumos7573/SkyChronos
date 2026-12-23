"""Read the prepared SkyGPT windows with a separate HDF5 handle per worker."""
import json
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def config(name):
    path = Path(__file__).parent / "configs" / (name + ".json")
    return SimpleNamespace(**json.loads(path.read_text(encoding="utf-8")))


class SkyGPTDataset(Dataset):
    def __init__(self, cfg, split, video=False):
        root = Path(cfg.data_dir)
        self.video = video
        self.visual = video or cfg.use_historical_covariates
        self.cfg = cfg
        self.group = "trainval" if split == "train" else "test"
        external = split == "external_test"
        self.path = root / (
            "test_set_2019nov_dec.hdf5" if external else "video_prediction_dataset.hdf5"
        )
        self.past = cfg.history_start_offset + np.arange(cfg.context_length) * cfg.history_stride
        self.future = np.arange(cfg.prediction_length) * cfg.future_stride
        if self.past[0] < 0 or self.past[-1] >= 16 or self.future[-1] >= 15:
            raise ValueError("Requested times exceed the benchmark window.")
        with h5py.File(self.path, "r") as f:
            self.size = len(f[self.group]["pv_log"])
        self.file = None
        if split != "train" and not video:
            filename = "times_curr_test_2019nov_dec.npy" if external else "times_curr_test.npy"
            self.times = np.load(root / filename, allow_pickle=True).reshape(-1)
            if len(self.times) != self.size:
                raise ValueError("Timestamp and sample counts differ.")

    def __len__(self):
        return self.size

    @staticmethod
    def images(values):
        frames = torch.from_numpy(values).float().permute(0, 3, 1, 2)
        if values.dtype == np.uint8 or frames.max() > 1.5:
            frames = frames / 255.0
        return frames.contiguous()

    def power(self, values):
        return (torch.from_numpy(values).float() - self.cfg.pv_min) / (
            self.cfg.pv_max - self.cfg.pv_min
        )

    def __getitem__(self, i):
        if self.file is None:
            self.file = h5py.File(self.path, "r")
        group = self.file[self.group]
        sample = {}
        if self.visual:
            sample["images"] = self.images(group["images_log"][i][self.past])
        if self.video:
            sample["future_images"] = self.images(group["images_pred"][i][self.future])
        else:
            sample["power"] = self.power(group["pv_log"][i][self.past])
            sample["target"] = self.power(group["pv_pred"][i][self.future])
        return sample
