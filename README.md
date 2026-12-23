# SkyChronos

## Setup

Use Python 3.10 and a PyTorch 2.6.0 build for your hardware. Run from this directory.

```bash
python -m pip install -r requirements.txt
```

Place the prepared [SkyGPT benchmark](https://purl.stanford.edu/dj417rh1007) files in `data/SkyGPT/`:

- `video_prediction_dataset.hdf5`
- `times_curr_test.npy`
- `test_set_2019nov_dec.hdf5`
- `times_curr_test_2019nov_dec.npy`

The forecasting stage loads [amazon/chronos-2](https://huggingface.co/amazon/chronos-2).
For offline use, set `chronos_name` to a local copy. Video modules are adapted from [SimVP](https://github.com/A4Bio/SimVP).

## Training and evaluation

```bash
torchrun --standalone --nproc_per_node=4 train_simvp.py
torchrun --standalone --nproc_per_node=4 train_skychronos.py
python evaluate.py
```

Use separate output directories for each forecasting run. The visual settings are:

| Configuration | use_historical_covariates | use_future_covariates |
| --- | --- | --- |
| SkyChronos | true | true |
| Without future covariates | true | false |
| Without visual covariates | false | false |

## Archived results

`evaluation_results/` contains the original validation and external test forecasts and metrics.
Each prediction row includes measured PV power, the median and 21 quantiles in kW at eight horizons.
