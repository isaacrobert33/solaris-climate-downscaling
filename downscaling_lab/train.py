"""
Train any registered architecture on the shared GEFS -> 96x132 downscaling data.

Every run gets its own folder, so outputs of different architectures (and of different settings of
the same architecture) never mix:

    downscaling_lab/runs/<arch>/<run-name>/
        config.json         architecture, hyper-parameters, training settings, git commit, timings
        model_summary.txt   layer-by-layer summary
        history.csv         per-epoch train/val losses, learning rate and epoch duration; train_eval_* columns
                            hold the training loss re-scored with the epoch-end weights (see --train-eval)
        best.keras          weights with the lowest validation loss   <- evaluate.py uses this
        last.keras          weights after the final epoch

Usage (from the repo root):
    python downscaling_lab/train.py --list
    python downscaling_lab/train.py --arch unet3d --epochs 20
    python downscaling_lab/train.py --arch unet3d --hp time_window=3 base_filters=32 --name tw3_f32
    python downscaling_lab/train.py --arch srresnet_multitask --epochs 20
    python downscaling_lab/train.py --arch unet3d --epochs 1 --limit-train 512 --limit-val 256 --name smoke
    python downscaling_lab/train.py --arch unet3d_hr --epochs 30 --lr-patience 2 --patience 5   # halve lr on plateau
    python downscaling_lab/train.py --arch srresnet_multitask --device gpu    # fail if no GPU is visible
    python downscaling_lab/train.py --resume downscaling_lab/runs/unet3d/tw3_f32 --epochs 30   # continue to 30

Wind speed (MIROC-ES2H -> ERA5 0.25 deg, see wind.py) uses the same trainer with its own data and loss; its
runs go to runs_wind/ so they never mix with the rain runs:
    python downscaling_lab/wind.py                                            # prepare the data once
    python downscaling_lab/train.py --task wind --arch unet2d_calendar --epochs 15 --batch-size 16

--device auto (default) trains 2D architectures on the GPU when TensorFlow sees one (Apple silicon:
tensorflow-metal, see model/requirements-metal.txt) and temporal/3D ones on the CPU, where Conv3D is faster
than on Metal (see device.py for timings). The device used is saved in config.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import numpy as np

import architectures
from architectures import ArchSpec
import dataio
from device import CHOICES as DEVICE_CHOICES, HELP as DEVICE_HELP, select_device

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
TASK_RUNS = {"rain": RUNS, "wind": os.path.join(HERE, "runs_wind")}
RAIN_ONLY = ["fss_weight", "fss_cutoff", "fss_mask", "heavy_weight", "class_loss_weight"]


def parse_hp(pairs):
    """['time_window=3', 'dropout=0.1', 'act=relu'] -> {'time_window': 3, 'dropout': 0.1, 'act': 'relu'}"""
    out = {}
    for p in pairs or []:
        key, _, val = p.partition("=")
        if not _:
            raise ValueError(f"--hp expects key=value, got '{p}'")
        try:
            out[key] = json.loads(val)
        except json.JSONDecodeError:
            out[key] = val
    return out


def git_commit():
    try:
        return subprocess.check_output(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


RESUMABLE = ["batch_size", "lr", "lr_patience", "lr_factor", "min_lr", "fss_weight", "fss_cutoff", "fss_mask",
             "heavy_weight", "class_loss_weight", "patience", "seed", "limit_train", "limit_val", "train_eval", "wind_loss", "fold"]


def read_history(path):
    import csv
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def write_history(path, rows):
    """Write rows that may have different columns (older runs logged fewer); missing cells stay empty."""
    import csv
    cols = []
    for r in rows:
        cols += [k for k in r if k not in cols]
    cols = ["epoch"] + [c for c in cols if c != "epoch"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


def load_resume(args, given):
    """Fill args from the run being resumed; flags given on the command line win."""
    run_dir = os.path.abspath(args.resume)
    for f in ("config.json", "last.keras", "history.csv"):
        if not os.path.exists(os.path.join(run_dir, f)):
            raise FileNotFoundError(f"cannot resume {run_dir}: no {f}")
    config = json.load(open(os.path.join(run_dir, "config.json")))
    history = read_history(os.path.join(run_dir, "history.csv"))
    if args.arch and args.arch != config["arch"]:
        raise ValueError(f"--arch {args.arch} does not match the resumed run's {config['arch']}")
    if args.hp or args.name:
        raise ValueError("--hp and --name cannot be combined with --resume (the run's own are used)")
    args.arch = config["arch"]
    if "--task" in given and args.task != config.get("task", "rain"):
        raise ValueError("--task does not match the resumed run")
    args.task = config.get("task", "rain")
    old = config.get("training", {})
    for k in RESUMABLE:
        if f"--{k.replace('_', '-')}" not in given and k in old:
            setattr(args, k, old[k])
    if "--epochs" not in given:
        raise ValueError("--resume needs --epochs: the total number of epochs to reach")
    if old.get("fold"):                             # last.keras is saved every epoch, so an interrupted run can go on
        side = os.path.join(run_dir, "history_resume.csv")
        if os.path.exists(side):                    # left behind if a resumed run was killed
            history += read_history(side)
            write_history(os.path.join(run_dir, "history.csv"), history)
            os.remove(side)
    done = len(history)
    if args.epochs <= done and not old.get("fold"):     # a fold run may still need its last epoch redone or closed
        raise ValueError(f"{run_dir} already has {done} epochs; --epochs must be larger")
    return {"run_dir": run_dir, "config": config, "history": history, "done": done,
            "lr_given": "--lr" in given}


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list registered architectures and exit")
    ap.add_argument("--arch", help="architecture name (see --list)")
    ap.add_argument("--task", choices=sorted(TASK_RUNS), default="rain",
                    help="rain: GEFS -> 96x132 rain (default); wind: daily wind speed -> ERA5 0.25 deg (wind.py)")
    ap.add_argument("--wind-loss", choices=["mse", "mae"], default="mse", help="only used by --task wind")
    ap.add_argument("--fold", choices=["1", "2", "3", "4", "5", "6", "all"],
                    help="--task wind: train on a cross-validation fold (wind.py). It has no validation years, so there "
                         "is no best.keras: training runs for exactly --epochs and last.keras is the result")
    ap.add_argument("--hp", nargs="*", metavar="KEY=VALUE", help="override architecture hyper-parameters")
    ap.add_argument("--name", help="run folder name (default: timestamp)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--fss-weight", type=float, default=0.1, help="weight of FSS relative to MAE in the rain loss")
    ap.add_argument("--fss-cutoff", type=float, default=0.5,
                    help="rain threshold of the FSS loss term in scaled units (0.5 ~ 16 mm/6h, 0.65 ~ 38 mm/6h)")
    ap.add_argument("--fss-mask", type=int, default=3, help="neighbourhood (pixels) of the FSS loss term")
    ap.add_argument("--heavy-weight", type=float, default=0.0,
                    help="weight each pixel's absolute error by 1 + heavy_weight * scaled true rain, so errors on "
                         "heavy rain cost more (0 = plain MAE)")
    ap.add_argument("--class-loss-weight", type=float, default=0.01, help="only used by models with a 'class' output")
    ap.add_argument("--patience", type=int, default=0, help="early-stopping patience in epochs (0 = off)")
    ap.add_argument("--lr-patience", type=int, default=0, metavar="N",
                    help="multiply the learning rate by --lr-factor after N epochs without a val_loss "
                         "improvement (ReduceLROnPlateau; 0 = off, constant learning rate)")
    ap.add_argument("--lr-factor", type=float, default=0.5, help="learning-rate multiplier on each plateau")
    ap.add_argument("--min-lr", type=float, default=1e-6, help="the learning rate is never reduced below this")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit-train", type=int, help="use only the first N training steps (quick tests)")
    ap.add_argument("--limit-val", type=int, help="use only the first N validation steps (quick tests)")
    ap.add_argument("--train-eval", type=int, default=-1, metavar="N",
                    help="after each epoch, re-score N training steps with the epoch-end weights in inference "
                         "mode, exactly like validation (logged as train_eval_* in history.csv). "
                         "-1 (default) = as many steps as the validation set, 0 = off")
    ap.add_argument("--verbose", type=int, default=1, choices=[0, 1, 2], help="1 = live progress bar, 2 = one line per epoch")
    ap.add_argument("--overwrite", action="store_true", help="allow reusing an existing run folder")
    ap.add_argument("--device", choices=DEVICE_CHOICES, default="auto", help=DEVICE_HELP)
    ap.add_argument("--resume", metavar="RUN_DIR",
                    help="continue a finished or interrupted run from its last.keras (weights and Adam state) up "
                         "to --epochs in total; architecture, hyper-parameters and training settings come from "
                         "its config.json unless given again on the command line")
    return ap


def main() -> None:
    args = build_parser().parse_args()
    resume = None
    if args.resume:
        given = {a.split("=")[0] for a in sys.argv[1:] if a.startswith("--")}
        resume = load_resume(args, given)
    run(args, resume)


def run(args, resume=None, extra_callbacks=None):
    """Train one run. extra_callbacks(ctx) -> list of Keras callbacks, called once the model and data exist;
    ctx holds model, train, val, spec, hp, time_window, run_dir, device and config. Their logs reach
    history.csv. Returns {"run_dir", "config"}."""
    if args.lr_patience and not 0 < args.lr_factor < 1:
        raise ValueError("--lr-factor must be between 0 and 1")
    if args.lr_patience and args.patience and args.patience <= args.lr_patience:
        print(f"Warning: --patience {args.patience} <= --lr-patience {args.lr_patience}: training stops before "
              "the reduced learning rate gets an epoch to help; use a larger --patience")

    if args.list or not args.arch:
        print("Registered architectures:")
        for name, spec in sorted(architectures.REGISTRY.items()):
            kind = "3D/temporal" if spec.temporal else "2D/single step"
            print(f"  {name:22s} [{kind}] {spec.description}\n  {'':22s} defaults: {spec.defaults}")
        return

    spec: ArchSpec = architectures.get(args.arch)
    is_wind = args.task == "wind"
    if is_wind:
        import wind
        wind.use_fold(args.fold)
        if args.arch in wind.UNSUPPORTED:
            raise ValueError(f"{args.arch} cannot be used for wind: {wind.UNSUPPORTED[args.arch]}")
    if args.fold and not is_wind:
        raise ValueError("--fold needs --task wind")
    if args.fold and (args.patience or args.lr_patience):
        raise ValueError("--patience and --lr-patience need validation years, which a fold does not have")
    if resume:
        hp = resume["config"]["hparams"]
    else:
        unknown = set(parse_hp(args.hp)) - set(spec.defaults)
        if unknown:
            raise ValueError(f"{args.arch} has no hyper-parameter(s) {sorted(unknown)}; it accepts {sorted(spec.defaults)}")
        hp = {**spec.defaults, **(wind.HP.get(args.arch, {}) if is_wind else {}), **parse_hp(args.hp)}
    time_window = int(hp.get("time_window", 1))

    if resume:
        run_dir = resume["run_dir"]
    else:
        run_dir = os.path.join(TASK_RUNS[args.task], args.arch, args.name or datetime.now().strftime("%Y%m%d-%H%M%S"))
        if os.path.exists(os.path.join(run_dir, "config.json")) and not args.overwrite:
            raise FileExistsError(f"{run_dir} already holds a run; pick another --name or pass --overwrite")
    os.makedirs(run_dir, exist_ok=True)

    import keras                                   # late import: TF start-up is slow
    import tensorflow as tf
    from losses import rain_loss, weighted_categorical_crossentropy
    device = select_device(args.device, spec.temporal)   # before any model is built
    keras.utils.set_random_seed(args.seed)

    load_split, hr_hw = (wind.load_split, wind.HR_HW) if is_wind else (dataio.load_split, dataio.HR_HW)
    target_loss = wind.wind_loss(args.wind_loss) if is_wind else rain_loss(
        args.fss_weight, args.fss_mask, args.fss_cutoff, args.heavy_weight)
    train = load_split("train", args.limit_train)
    val = None if args.fold else load_split("val", args.limit_val)
    lr_shape = train["X"].shape[1:]
    input_shape = architectures.input_shape_for(spec, hp, lr_shape)

    with tf.device(device):
        if resume:   # weights + optimizer state; the losses are rebuilt and re-attached below
            model = keras.models.load_model(os.path.join(run_dir, "last.keras"),
                                            custom_objects={"loss": target_loss,
                                                            "wcce": weighted_categorical_crossentropy([1.0])})
            optimizer = model.optimizer
            if args.fold:                           # trust the saved weights if a kill left them out of step with the log
                steps = int(np.ceil(len(train["X"]) / args.batch_size))
                resume["done"] = int(keras.ops.convert_to_numpy(optimizer.iterations)) // steps
                resume["history"] = resume["history"][:resume["done"]]
            if resume["lr_given"]:
                optimizer.learning_rate.assign(args.lr)
        else:
            model = spec.build(input_shape, hr_hw, dataio.N_CLASSES, **hp)
            optimizer = keras.optimizers.Adam(args.lr)
    calendar = dataio.uses_calendar(model)          # model takes {"x", "calendar"}: feed time of day / of year
    dummy = np.zeros((1, *input_shape), np.float32)
    if calendar:
        if not is_wind:                             # wind.load_split already attached it
            train, val = dataio.add_calendar(train, "train"), dataio.add_calendar(val, "val")
        dummy = {"x": dummy, "calendar": np.zeros((1, *input_shape[:-3], 4), np.float32)}
    with tf.device(device):
        outputs = sorted(model(dummy, training=False).keys())
    if "rain" not in outputs or not set(outputs) <= {"rain", "class"}:
        raise ValueError(f"{args.arch} must output a dict with 'rain' (and optionally 'class'), got {outputs}")

    loss, loss_weights = {"rain": target_loss}, {"rain": 1.0}
    if "class" in outputs:
        freq = np.bincount(train["cls"].ravel(), minlength=dataio.N_CLASSES) / train["cls"].size
        loss["class"] = weighted_categorical_crossentropy(1.0 / np.maximum(freq, 1e-6))
        loss_weights["class"] = args.class_loss_weight
    with tf.device(device):
        model.compile(optimizer=optimizer, loss=loss, loss_weights=loss_weights)

    if not resume:
        with open(os.path.join(run_dir, "model_summary.txt"), "w") as f:
            model.summary(print_fn=lambda line, **kw: f.write(line + "\n"))
    config = {
        "task": args.task, "arch": args.arch, "description": spec.description, "temporal": spec.temporal,
        "sequence_output": spec.sequence_output, "calendar_inputs": calendar,
        "hparams": hp, "input_shape": list(input_shape), "outputs": outputs,
        "n_params": int(model.count_params()),
        "training": {k: getattr(args, k) for k in
                     ["epochs", "batch_size", "lr", "lr_patience", "lr_factor", "min_lr",
                      "fss_weight", "fss_cutoff", "fss_mask", "heavy_weight", "class_loss_weight", "patience", "seed",
                      "limit_train", "limit_val", "train_eval", "wind_loss", "fold"]
                     if k not in (RAIN_ONLY if is_wind else ["wind_loss", "fold"])},
        "n_train": len(train["X"]), "n_val": len(val["X"]) if val else 0,
        "device": device, "tensorflow": tf.__version__,
        "git_commit": git_commit(), "created": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([os.path.basename(sys.executable)] + sys.argv),
    }
    initial_epoch = 0
    if resume:
        # keep the original record (created, command, git commit, ...) and log each continuation
        new = config
        config = dict(resume["config"])
        initial_epoch = resume["done"]
        config["training"] = {**config.get("training", {}), **new["training"]}
        config.setdefault("resumes", []).append({
            "from_epoch": initial_epoch, "to_epoch": args.epochs, "command": new["command"],
            "created": new["created"], "git_commit": new["git_commit"], "device": device,
            "tensorflow": new["tensorflow"], "learning_rate": float(keras.ops.convert_to_numpy(optimizer.learning_rate)),
            "optimizer_iterations": int(keras.ops.convert_to_numpy(optimizer.iterations))})
    save_config = lambda: json.dump(config, open(os.path.join(run_dir, "config.json"), "w"), indent=2)  # noqa: E731
    save_config()
    print(f"run folder: {run_dir}\n{args.arch}: {config['n_params']:,} parameters, input {input_shape}, outputs {outputs}")
    if resume:
        print(f"resuming after epoch {initial_epoch} (optimizer step {config['resumes'][-1]['optimizer_iterations']}, "
              f"learning rate {config['resumes'][-1]['learning_rate']:.3g}) up to epoch {args.epochs}")

    class EpochTimer(keras.callbacks.Callback):     # listed before CSVLogger so the column is logged
        def on_epoch_begin(self, epoch, logs=None):
            self.t0 = time.time()

        def on_epoch_end(self, epoch, logs=None):
            logs["epoch_seconds"] = round(time.time() - self.t0, 1)
            # the rate used during this epoch (ReduceLROnPlateau logs the same value, then lowers it)
            logs["learning_rate"] = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))

    class TrainEval(keras.callbacks.Callback):
        """Re-score a fixed training subset at the end of each epoch, the same way Keras scores validation:
        end-of-epoch weights, inference mode (BatchNorm running statistics, no dropout), unshuffled batches
        of consecutive steps. The usual training loss is instead a running average over the epoch while
        the weights change, with BatchNorm in training mode, so it is not directly comparable to val_loss."""
        def __init__(self, data):
            super().__init__()
            self.data = data

        def on_epoch_end(self, epoch, logs=None):
            t0 = time.time()
            res = self.model.evaluate(self.data, verbose=0, return_dict=True)
            for k, v in res.items():
                logs[f"train_eval_{k}"] = float(v)
            logs["train_eval_seconds"] = round(time.time() - t0, 1)
            print(f" - train_eval_loss: {logs['train_eval_loss']:.4f} (epoch-end weights, {len(self.data)} batches)")

    history_path = os.path.join(run_dir, "history.csv")
    # a resumed run logs its new epochs to a side file, merged into history.csv afterwards, because older
    # runs may have logged fewer columns and CSVLogger cannot append rows with a different header
    log_path = os.path.join(run_dir, "history_resume.csv") if resume else history_path
    best_so_far = min((float(r["val_loss"]) for r in resume["history"]), default=None) if resume and val else None

    class SaveLast(keras.callbacks.Callback):
        """last.keras after every epoch, replaced in one step so that an interruption cannot corrupt it."""
        def on_epoch_end(self, epoch, logs=None):
            tmp = os.path.join(run_dir, "last.tmp.keras")
            self.model.save(tmp)
            os.replace(tmp, os.path.join(run_dir, "last.keras"))

    callbacks = [EpochTimer(),
                 keras.callbacks.ModelCheckpoint(os.path.join(run_dir, "best.keras"), monitor="val_loss",
                                                 save_best_only=True, verbose=1,
                                                 initial_value_threshold=best_so_far),  # don't replace a better best
                 keras.callbacks.CSVLogger(log_path)]
    if val is None:
        callbacks = [EpochTimer(), keras.callbacks.CSVLogger(log_path), SaveLast()]
    if args.lr_patience:                            # before CSVLogger, like the others that add columns
        callbacks.insert(-1, keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=args.lr_factor,
                                                               patience=args.lr_patience, min_lr=args.min_lr,
                                                               verbose=1))
    if args.patience:
        callbacks.append(keras.callbacks.EarlyStopping(monitor="val_loss", patience=args.patience))

    make = lambda d, shuffle, indices=None: dataio.Batches(  # noqa: E731
        d, args.batch_size, spec.temporal, time_window, outputs, shuffle, args.seed,
        sequence_output=spec.sequence_output, indices=indices)

    n_eval = (len(val["X"]) if val else 0) if args.train_eval < 0 else min(args.train_eval, len(train["X"]))
    if n_eval:
        # Validation batches are runs of batch_size consecutive steps, and the FSS part of the loss is pooled
        # over a batch, so batch make-up matters. Mirror it: pick random batch-aligned blocks of consecutive
        # steps spread over all training years (fixed for the whole run, so epochs are comparable).
        bs = args.batch_size
        n_blocks = len(train["X"]) // bs
        k = min(n_blocks, int(np.ceil(n_eval / bs)))
        blocks = np.sort(np.random.default_rng(args.seed + 1).choice(n_blocks, k, replace=False))
        idx = (blocks[:, None] * bs + np.arange(bs)).ravel()
        config["train_eval_steps"] = int(len(idx))
        callbacks.insert(1, TrainEval(make(train, False, idx)))   # before CSVLogger, so its columns are logged
    if extra_callbacks:                            # before CSVLogger, so the columns they add are logged
        ctx = {"model": model, "train": train, "val": val, "spec": spec, "hp": hp, "time_window": time_window,
               "run_dir": run_dir, "device": device, "config": config}
        at = next(i for i, c in enumerate(callbacks) if isinstance(c, keras.callbacks.CSVLogger))
        callbacks[at:at] = list(extra_callbacks(ctx))
    train_batches = make(train, True)
    for _ in range(initial_epoch):                 # same shuffle order as an uninterrupted run would use
        train_batches.on_epoch_end()

    def merge_history():
        if resume and os.path.exists(log_path):
            write_history(history_path, resume["history"] + read_history(log_path))
            os.remove(log_path)

    t0 = time.time()
    try:
        with tf.device(device):                    # TrainEval's evaluate runs inside fit, so it uses it too
            model.fit(train_batches, validation_data=make(val, False) if val else None, epochs=args.epochs,
                      initial_epoch=initial_epoch, callbacks=callbacks, verbose=args.verbose)
    finally:                                       # keep finished epochs in history.csv even if interrupted
        merge_history()
    model.save(os.path.join(run_dir, "last.keras"))

    rows = read_history(history_path)
    if val:
        val_losses = [float(r["val_loss"]) for r in rows]
        config.update(best_val_loss=float(np.min(val_losses)), best_epoch=int(np.argmin(val_losses)) + 1)
    config.update(epochs_completed=len(rows),
                  final_learning_rate=float(keras.ops.convert_to_numpy(model.optimizer.learning_rate)),
                  train_minutes=round((resume["config"].get("train_minutes") or 0 if resume else 0)
                                      + (time.time() - t0) / 60, 1))
    save_config()
    result = (f"best val_loss {config['best_val_loss']:.5f} at epoch {config['best_epoch']}" if val
              else f"{len(rows)} epochs, final training loss {float(rows[-1]['loss']):.5f}")
    print(f"\ndone. {result}."
          f"\nnext: python downscaling_lab/{'evaluate_wind' if is_wind else 'evaluate'}.py --run {os.path.relpath(run_dir)}")
    return {"run_dir": run_dir, "config": config}


if __name__ == "__main__":
    main()
