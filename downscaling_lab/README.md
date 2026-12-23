# downscaling_lab: compare architectures on the same downscaling task

Every architecture here is trained and scored on the **same data** (`postprocessed_data/`: GEFS reforecast 8×11×13 → reanalysis rain 96×132), with the **same losses, metrics and baselines**. Each run's outputs go in their own folder, so they never get mixed up.

```
downscaling_lab/
  architectures/            one file per architecture, auto-registered
    __init__.py             registry + the contract every architecture follows
    unet3d.py               3D-conv U-Nets over a window of consecutive timesteps:
                              unet3d_hr     sequence-to-sequence, learns at the 96x132 target grid,
                                            3 encoder levels, tunable kernels (main model)
                              unet3d_seq    sequence-to-sequence on a 32x44 working grid
                              unet3d_coarse sequence-to-one (time collapsed to the centre step)
                              unet3d        sequence-to-one on the full 96x132 grid (slow)
    unet2d_calendar.py      unet2d_calendar: 2D U-Net on one step at 96x132, conditioned on time of
                                            day + day of year (sin/cos); calendar=false is its control
    unet3d_hr_calendar.py   unet3d_hr_calendar: unet3d_hr + time of day and day of year for every window
                                            step; defaults = the bilinear_reflect_res run;
                                            calendar=false rebuilds unet3d_hr exactly
    srresnet_multitask.py   the repo's original model/Network.py, as the reference
    unet_convlstm.py        unet_convlstm: U-Net at 96x132 with per-step 2D convs and a ConvLSTM temporal core at
                                            the 8x11 bottleneck; bidirectional or forward (causal, past-only)
    cnn_dense.py            cnn_dense: simple CNN on the native 8x11 grid + a dense layer with one output
                                            per 96x132 grid point (DeepESD-style, no interpolation)
  dataio.py                 loads splits, builds time windows, batches, prediction
  losses.py                 MAE + FSS rain loss, weighted cross-entropy for class heads
  train.py                  train any architecture  -> runs/<arch>/<run>/
  evaluate.py               score a run on the test years -> runs/<arch>/<run>/eval/
  compare.py                one table of all evaluated runs -> runs/comparison.csv
  runs/                     outputs (*.keras and *.nc are git-ignored)
```

## Workflow (from the repo root)

```bash
PY=~/.venvs/srgan-metal/bin/python             # TensorFlow + Metal GPU (model/requirements-metal.txt)

$PY downscaling_lab/train.py --list            # what architectures exist
$PY downscaling_lab/train.py --arch unet3d --epochs 20 --name tw5
$PY downscaling_lab/evaluate.py --run downscaling_lab/runs/unet3d/tw5 --save-netcdf
$PY downscaling_lab/train.py --arch srresnet_multitask --epochs 20 --name ref
$PY downscaling_lab/evaluate.py --run downscaling_lab/runs/srresnet_multitask/ref
$PY downscaling_lab/compare.py
```

`train.py` and `evaluate.py` take `--device auto|gpu|cpu`, like `model/train.py`. `auto` (the default) runs 2D
architectures (`srresnet_multitask`, `unet2d_calendar`) on the GPU, about 2-3x faster than the CPU on Apple silicon.
Temporal (3D) architectures stay on the CPU: Metal's Conv3D is slower than the CPU, and `unet3d` and
`unet3d_hr_calendar` deadlock on the GPU at batch 32. Timings are in `device.py`. The device used is recorded in
`config.json` and `metrics.json`.

To change hyper-parameters without editing code, use `--hp`:
`--hp time_window=3 base_filters=32 --name tw3_f32`. The values are saved in that run's `config.json`.

`unet3d_hr` has three options against grid artifacts (the defaults reproduce the first run):

| `--hp` | values | effect |
|---|---|---|
| `upsample` | `transpose` (default), `nearest`, `bilinear` | decoder up-sampling: transposed conv (checkerboard-prone) or resize + Conv 1×3×3-BN-ReLU |
| `pad` | `zero` (default), `reflect` | what convs see beyond the domain edge: zeros (edge frame) or a mirror image |
| `residual` | `false` (default), `true` | add a linear 1×1×1 map of the bilinear input; the U-Net head starts at zero |

Evaluation caps the scaled prediction at 1.0 (the wettest training value) before converting to mm; `--no-clip` turns that off.

After every epoch, training also re-scores a fixed subset of the training years with the epoch-end weights, exactly the way validation is scored. The subset is random blocks of consecutive steps, as many steps as the validation set. These numbers go in the `train_eval_*` columns of `history.csv`. Compare those columns with `val_*`. The plain `loss` / `rain_loss` columns are a running average taken while the weights were still changing, with BatchNorm in training mode, so they run higher. `--train-eval N` sets the subset size and `--train-eval 0` turns it off. It adds about one validation pass per epoch.

`--lr-patience N` lowers the learning rate when validation stops improving (Keras `ReduceLROnPlateau`). After N
epochs without a better `val_loss`, the rate is multiplied by `--lr-factor` (default 0.5), down to `--min-lr`
(default 1e-6). It is off by default. `history.csv` has a `learning_rate` column with the rate used in each epoch,
and `config.json` records `final_learning_rate`. Combined with early stopping, give `--patience` more epochs than
`--lr-patience`, e.g. `--lr-patience 2 --patience 5`, so the lower rate gets a chance before training stops.

For a quick check that everything runs: `--epochs 1 --limit-train 512 --limit-val 256 --name smoke`, and `--limit 200` on evaluate.

## What one run folder contains

| file | content |
|---|---|
| `config.json` | architecture, hyper-parameters, training settings, parameter count, git commit, command, training time |
| `model_summary.txt` | layer-by-layer shapes |
| `history.csv` | loss per epoch (train running average, train re-scored `train_eval_*`, val; per output), learning rate and seconds per epoch |
| `best.keras` / `last.keras` | lowest-validation-loss weights / final weights |
| `eval/metrics.json` | RMSE, MAE, bias, r, FSS, and classes-from-rain scores, plus baselines |
| `eval/spatial_comparison.png` | input, model, truth and error maps |
| `eval/confusion_matrix.png` | classes derived from the downscaled rain |
| `eval/downscaled_test.nc` | (`--save-netcdf`) downscaled test rain in mm/6h, as a NetCDF on lat/lon |

## Adding an architecture

Create `architectures/<name>.py`:

```python
import keras
from keras import layers
from . import register

@register("my_net", temporal=False, defaults=dict(filters=32))
def build(input_shape, output_hw, n_classes, filters):
    inp = keras.Input(input_shape)                  # (8, 11, 13); (T, 8, 11, 13) if temporal=True
    x = layers.Resizing(*output_hw, interpolation="bilinear")(inp)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    rain = layers.Conv2D(1, 1, name="rain")(x)
    return keras.Model(inp, {"rain": rain})         # add "class": (8, 11, n_classes) softmax for multi-task
```

That's all. `train.py --arch my_net` finds it automatically. Temporal architectures must set a default `time_window`; the data pipeline then feeds them `time_window` consecutive 6-hourly steps, centred on the step being predicted.

## The 3D U-Net in one paragraph

The original model downscales each 6-hour step on its own. `unet3d` gets a window of steps (default 5: t−12h … t+12h) with shape (time, lat, lon, channels), so its 3×3×3 kernels see how rain systems move and develop. It first resizes each step bilinearly to 96×132. A 2-level encoder then halves the spatial size twice while keeping the time axis, and the decoder doubles it back with skip connections that restore fine detail. A final (T×1×1) convolution collapses time to the centre step. The model predicts scaled rain, which evaluation converts back to mm.

Using t+6h and t+12h is fine for downscaling a reforecast or a climate-model archive, because the whole time series is available. For real-time use you would want a past-only window.

## The calendar U-Net (`unet2d_calendar`)

A 2D U-Net that downscales one step at a time, like the original model, but is also told *when* the step
is: `[sin, cos]` of the UTC hour and of the day of the year (`dataio.calendar_features`). These let it
correct errors of GEFS that depend on the hour (e.g. convection starting too early in the day; local time
is UTC+8) and on the monsoon season. The calendar is concatenated to the input and again at the 8x11
bottleneck (`time_mode=concat`), or applied as a per-channel scale and shift at the bottleneck and every
decoder level (`time_mode=film`).

The `.npy` splits carry no timestamps; `dataio.split_times` rebuilds them from the reanalysis time axis
once and caches them as `postprocessed_data/time_<split>.npy`. Any model whose input is a dict with a
`"calendar"` entry gets these features automatically in training, `predict` and `evaluate.py`.

```bash
$PY downscaling_lab/train.py --arch unet2d_calendar --epochs 20 --name cal_concat
$PY downscaling_lab/train.py --arch unet2d_calendar --epochs 20 --hp calendar=false --name control
$PY downscaling_lab/train.py --arch unet2d_calendar --epochs 20 --hp time_mode=film --name cal_film
```

Compare `cal_concat` with `control` (same network, no calendar) to see what the calendar adds, and with
`unet3d_hr` to see how a single step plus calendar does against a ±12 h window. `--hp base_filters=12`
(~0.31 M parameters) matches `unet3d_hr`'s size; the default 16 has ~0.54 M.

## The dense-output CNN (`cnn_dense`)

`cnn_dense` is the standard "simple CNN" baseline of statistical downscaling (Baño-Medina et al. 2020; DeepESD 2022). It does not interpolate the input and has no U-Net. Three Conv2D-ReLU layers (50, 25 and 10 filters, 3×3) work on the native 8×11 GEFS grid. The features are then flattened, and a Dense layer predicts all 96×132 = 12,672 target points at once. Each target point is one output neuron with its own weights, so there is no loop over grid points.

Per-point weights let the model learn local effects such as orography and coastlines. The cost is that the model only works for this exact grid and domain, and its output is not translation-equivariant. Almost all of its ~11.2 M parameters are in that output layer. `--hp bottleneck=256` inserts a low-rank Dense layer that brings it to ~3.5 M, and `--hp dropout=0.2` adds dropout before the head. The model is trained with the shared MAE + FSS loss, not DeepESD's Bernoulli-gamma loss for precipitation.

```bash
$PY downscaling_lab/train.py --arch cnn_dense --epochs 20 --patience 5 --name deepesd
$PY downscaling_lab/train.py --arch cnn_dense --epochs 20 --patience 5 --hp bottleneck=256 --name deepesd_bn256
```

## The ConvLSTM U-Net (`unet_convlstm`)

In `unet3d_hr`, time is mixed by 3×3×3 kernels, so one layer sees only ±1 step, and the window comes in
only through depth. `unet_convlstm` splits the work. Every convolution has a time kernel of 1, so the encoder
and decoder work on each step on its own at 96×132. All mixing across time happens in ConvLSTM layers at the
8×11 bottleneck (the native GEFS grid), whose recurrent state runs through the whole window. The ConvLSTM
output is added back through a zero-initialised 1×1×1 conv, so training starts from a per-step 2D U-Net and
the temporal core grows in. The residual bilinear head, reflect padding and bilinear up-sampling are the same
as in the best `unet3d_hr` run. It is sequence-to-sequence, so evaluation works unchanged.

| `--hp` | default | effect |
|---|---|---|
| `direction` | `bi` | `bi`: forward + backward ConvLSTM, each step sees the whole window. `forward`: causal, step t is predicted from t−12h … t only (with the default `--temporal-agg center`), the past-only model for real-time use |
| `lstm_layers` | `1` | stacked ConvLSTM layers; `0` removes the temporal core (a per-step 2D U-Net, the control) |
| `lstm_filters`, `lstm_ks` | `32`, `3` | ConvLSTM width (per direction) and kernel |
| `skip_lstm` | `[]` | encoder levels whose skips also get a ConvLSTM, e.g. `[2]` (24×33); level 0 (96×132) is slow |
| `calendar` | `false` | feed time of day / day of year to the ConvLSTM, as in `unet3d_hr_calendar` |

Defaults: ~0.36 M parameters, about the same as `unet3d_hr` (0.357 M). On the 512-sample smoke test (CPU, batch
32) one epoch took 46 s, against 81 s for `unet3d_hr` with the same options.

```bash
$PY downscaling_lab/train.py --arch unet_convlstm --epochs 20 --name bi
$PY downscaling_lab/train.py --arch unet_convlstm --epochs 20 --hp lstm_layers=0 --name no_time
$PY downscaling_lab/train.py --arch unet_convlstm --epochs 20 --hp direction=forward --name causal
$PY downscaling_lab/train.py --arch unet_convlstm --epochs 20 --hp direction=forward time_window=9 --name causal_tw9
```

`bi` against `no_time` shows what the temporal core adds, and `bi` against `unet3d_hr/bilinear_reflect_res` shows
ConvLSTM against 3D convolution at a similar size. `causal` shows the cost of dropping the future steps. With
`direction=forward` only the steps before the centre are useful, so `time_window=9` gives t−24h … t of history.

## Comparing fairly

- Compare `classification_from_rain`, not `classification_head`: only multi-task models have a head, but every model's rain can be turned into classes.
- Train each architecture for the same number of epochs (or with the same `--patience`), and check `n_params` and `epoch_seconds`. A bigger, slower model must beat the others by a real margin to be worth it.
- The baseline row in `compare.py` (bilinear ensemble mean) is the minimum to beat.
