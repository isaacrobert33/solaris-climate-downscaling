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
    unet_convlstm.py        unet_convlstm: U-Net at 96x132 whose 3x3x3 encoder convs feed a ConvLSTM temporal
                                            core at the 8x11 bottleneck; bidirectional or forward (causal)
    cnn_dense.py            cnn_dense: non-U-Net CNN, no interpolation: convs shrink the 8x11 grid, flatten per
                                            step, fully connected net over the time window, one dense
                                            output per 96x132 grid point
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

`unet3d_coarse` accepts the same `upsample` option (`--hp upsample=bilinear`), also defaulting to `transpose`.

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

`cnn_dense` has no U-Net and does not interpolate the input. It takes a window of `time_window` steps (default 5) on the native 8×11 GEFS grid and works in four steps:

1. **Spatial feature extraction.** Per stage there are two Conv-BN-ReLU units, then a 2×2 max-pool. With filters 32, 64 and 128 the grid goes 8×11 → 4×6 → 2×3 while the channels grow. Each feature therefore summarises a wide area before anything is flattened.
2. **Flatten, keeping time.** Each step becomes a vector: (T, 2·3·128) = (5, 768).
3. **Temporal processing.** A fully connected network (`hidden` = 512, 256, with dropout 0.2) reads the whole time series.
4. **Per-point prediction.** A Dense layer with one output neuron per target grid point predicts all 96×132 = 12,672 points. This is the loop over grid points: the same summary is read out at every point by that point's own weights, computed in one pass.

`kt=1` (default) keeps step 1 purely spatial, so only the fully connected network mixes time; `--hp kt=3` also mixes neighbouring steps in the convolutions. The model has ~5.6 M parameters, 3.3 M of them in the per-point layer. Per-point weights let it learn local effects such as orography and coastlines, but it only works for this exact grid and domain. The head follows DeepESD (Baño-Medina et al. 2020, 2022), trained with the shared MAE + FSS loss.

The first version (runs `deepesd`, `deepesd_120epch`) flattened a full 8×11×10 map of one step right after three unpooled convolutions. Those runs still evaluate: `evaluate.py` takes `temporal` from the run's `config.json`.

```bash
$PY downscaling_lab/train.py --arch cnn_dense --epochs 20 --patience 5 --name conv_fc_tw5
$PY downscaling_lab/train.py --arch cnn_dense --epochs 20 --patience 5 --hp kt=3 --name conv3d_fc_tw5
```

## The ConvLSTM U-Net (`unet_convlstm`)

`unet_convlstm` combines 3D convolution with a ConvLSTM. The encoder and bottleneck extract spatio-temporal
features with true 3×3×3 kernels (`kt=3`), so every level already sees how rain moves between neighbouring
steps. The resulting time series of 8×11 feature maps (the native GEFS grid) goes through ConvLSTM layers,
whose recurrent state runs through the whole window. The ConvLSTM output is added back through a
zero-initialised 1×1×1 conv, so training starts from the 3D-conv U-Net and the temporal core grows in.

The first version (run `bi`) used 1×3×3 kernels everywhere. Every convolution was then a per-step 2D
operation, and the only temporal path was the one ConvLSTM at 8×11, so fine-scale features reached the decoder
through skips with no temporal information. `--hp kt=1` rebuilds that version exactly. The residual bilinear head, reflect padding and bilinear up-sampling are the same
as in the best `unet3d_hr` run. It is sequence-to-sequence, so evaluation works unchanged.

| `--hp` | default | effect |
|---|---|---|
| `kt` | `3` | time size of the encoder and bottleneck kernels: `3` = true 3×3×3, `1` = per step (the first version) |
| `dec_kt` | `1` | time size of the decoder kernels; `3` roughly doubles training time (the decoder works at 96×132) |
| `direction` | `bi` | `bi`: forward + backward ConvLSTM, each step sees the whole window. `forward`: causal, step t is predicted from t−12h … t only (with the default `--temporal-agg center`), the past-only model for real-time use |
| `lstm_layers` | `1` | stacked ConvLSTM layers; `0` removes the temporal core (the same U-Net without the ConvLSTM, the control) |
| `lstm_filters`, `lstm_ks` | `32`, `3` | ConvLSTM width (per direction) and kernel |
| `skip_lstm` | `[]` | encoder levels whose skips also get a ConvLSTM, e.g. `[2]` (24×33); level 0 (96×132) is slow |
| `calendar` | `false` | feed time of day / day of year to the ConvLSTM, as in `unet3d_hr_calendar` |

Defaults: ~0.51 M parameters (`kt=1`: 0.36 M, about the same as `unet3d_hr`). On the CPU, a full epoch of the
first version (`kt=1`) took ~25 min; `kt=3` is ~1.4× slower per batch in short tests, and `unet3d_hr` (`kt=3` everywhere) ~53 min.

```bash
$PY downscaling_lab/train.py --arch unet_convlstm --epochs 20 --patience 5 --name bi_kt3
$PY downscaling_lab/train.py --arch unet_convlstm --epochs 20 --hp kt=1 --name bi                # first version
$PY downscaling_lab/train.py --arch unet_convlstm --epochs 20 --hp lstm_layers=0 --name no_time
$PY downscaling_lab/train.py --arch unet_convlstm --epochs 20 --hp direction=forward --name causal
$PY downscaling_lab/train.py --arch unet_convlstm --epochs 20 --hp direction=forward time_window=9 --name causal_tw9
```

`bi` against `no_time` shows what the temporal core adds, and `bi` against `unet3d_hr/bilinear_reflect_res` shows
ConvLSTM against 3D convolution at a similar size. `causal` shows the cost of dropping the future steps. With
`direction=forward` only the steps before the centre are useful, so `time_window=9` gives t−24h … t of history.

## Wind speed: MIROC-ES2H → ERA5 0.25° (`--task wind`)

The same architectures and trainer can downscale daily-mean near-surface wind speed over Africa. Everything
specific to wind is in `wind.py`; the rain task is unchanged and stays the default.

```bash
$PY downscaling_lab/wind.py                       # prepare the data once (~1.5 min, 3.8 GB in postprocessed_data/wind/)
$PY downscaling_lab/train.py --task wind --arch unet2d_calendar --epochs 10 --batch-size 16 --lr 1e-3 --name my_run
$PY downscaling_lab/evaluate_wind.py --run downscaling_lab/runs_wind/unet2d_calendar/my_run
$PY downscaling_lab/downscale_wind.py --run downscaling_lab/runs_wind/unet2d_calendar/my_run --start 2010-01-01 --end 2014-12-31
```

**Training pairs.** MIROC-ES2H is a free-running climate simulation, so its days are not the real days of ERA5: without
the seasonal cycle, same-date daily winds correlate at r = 0.005. Models therefore learn coarse ERA5 → fine ERA5 (the same real
day) and are then applied to bias-corrected MIROC wind ("perfect prognosis").

| step | what is done |
|---|---|
| splits | train 1979–2004, validation 2005–2009, test 2010–2014; all statistics come from the training years |
| coarse grid | 50×48 nodes, 1.53° apart; ERA5 is area-averaged onto it, MIROC (1.41°) interpolated bilinearly |
| bias correction | quantile mapping of MIROC wind to coarse ERA5 wind, per cell and calendar month (3-month windows) |
| normalisation | wind per grid cell, (x − mean) / std; tas and hurs the same way, after a 31-day running mean |
| target | the part of the 0.25° normalised wind that interpolation misses (residual), on a 300×288 canvas cropped to 293×281 |
| inputs | sfcWind, tas, hurs, lat, lon (+ day of year for the calendar models) |
| loss | area-weighted MSE equal to the error in m/s up to a constant; 1.0 = plain interpolation (`--wind-loss mae` is available) |
| output | back to m/s, floored at 0 |

Not used for wind: log10, MinMax scaling, rain classes, FSS loss, the cap at 1.0, and interpolated "truth".

`tas` and `hurs` exist only for MIROC, so in training they can only describe the season and slow changes, not the weather
of the day. Adding ERA5 tas and hurs would let the model learn their daily link with wind.

### Six-fold cross-validation

```bash
caffeinate -i $PY downscaling_lab/cross_validate_wind.py              # everything, with progress bars
$PY downscaling_lab/cross_validate_wind.py --status                   # what is done so far
```

The years 1979–2014 are cut into six blocks of six years. Each fold trains a new model on the other 30 years, with its own
bias correction, means and standard deviations from those 30 years, and is tested on its block. There are no
validation years: every fold runs the same fixed number of epochs at a constant learning rate and its final weights are
scored. A last model is then trained on all 36 years; the cross-validation score is the estimate of its skill.

To stop, press Ctrl+C. The same command continues after the last finished epoch. Results go to
`runs_wind/<arch>/<name>/` (`fold1/` … `fold6/`, `final/`, `cv_summary.json`, `cv_scores.csv`, `cv_plots.png`). The prepared data of a fold
(about 4 GB, `postprocessed_data/wind_cv/`) is deleted once the fold is scored; `wind.py --fold K` rebuilds it.

### Maps and time series for Africa and West Africa

`$PY downscaling_lab/plot_wind_regions.py` compares coarse MIROC, downscaled MIROC and ERA5 over land (after
`downscale_wind.py` has written 1979–2014) and saves maps, time series, correlation maps and `scores.json` to
`cv6/final/plots/`. West Africa comes from the shapefile in `raw_data/`.

Runs go to `runs_wind/<arch>/<run>/`, so `compare.py` never mixes them with rain. Every architecture works except
`srresnet_multitask` (fixed ×12 upsampling and a rain-class head). In code the output is still named `rain`, because that is the
name all architectures share. The temporal models are much slower on this grid (6.8× more pixels than the rain grid);
use `--batch-size 2` to `4` for them.

## Comparing fairly

- Compare `classification_from_rain`, not `classification_head`: only multi-task models have a head, but every model's rain can be turned into classes.
- Train each architecture for the same number of epochs (or with the same `--patience`), and check `n_params` and `epoch_seconds`. A bigger, slower model must beat the others by a real margin to be worth it.
- The baseline row in `compare.py` (bilinear ensemble mean) is the minimum to beat.
