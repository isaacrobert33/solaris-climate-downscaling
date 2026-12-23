"""
Hyper-parameter tuning for heavy and extreme rain, with Optuna (search + pruning) and MLflow (tracking).

Each trial trains one model with train.run() on a training subset, and after every epoch scores the full
validation set in mm on how well it handles extremes:

    CSI_q95, CSI_q99     pixel-level critical success index above the training 95th / 99th percentile
    FSS_q99_9px          fractions skill score above the 99th percentile, 9-pixel neighbourhood
    intensity            1 - min(1, |ln(pred P99.9 / true P99.9)|): 1 when the heaviest 0.1% of pixels
                         are as intense as observed, lower when they are too weak or too strong
    objective = mean(CSI_q95, CSI_q99, FSS_q99_9px, intensity)
                - mae_penalty * max(0, MAE / mae_cap - 1)

The MAE term keeps a trial from buying extreme skill by smearing rain everywhere: mae_cap is the first
(baseline) trial's validation MAE x (1 + --mae-tolerance). The baseline trial is the architecture's best
known setting, so every later trial is compared with it. A trial's value is its best epoch; the weights of
that epoch are saved as best_extreme.keras. Trials that trail the median of earlier trials at the same epoch
are pruned (stopped early).

The test period is never touched: evaluate the winners afterwards with evaluate.py.

Outputs:
    downscaling_lab/tune/optuna.db           Optuna studies (resume by re-running the same command)
    downscaling_lab/tune/mlflow.db           MLflow runs: one parent per invocation, one child per trial
    downscaling_lab/tune/mlartifacts/        each trial's config.json and history.csv
    downscaling_lab/tune/<study>_trials.csv  every trial's settings and scores
    downscaling_lab/runs/<arch>/tune_<study>/trial_NNN/   each trial's run folder (best_extreme.keras)

Usage (from the repo root):
    python downscaling_lab/tune.py --arch unet_convlstm --n-trials 20
    python downscaling_lab/tune.py --arch unet3d_hr --n-trials 15 --epochs 6 --limit-train 4000
    python downscaling_lab/tune.py --arch unet3d_hr_calendar --timeout 43200        # stop after 12 h
    python downscaling_lab/tune.py --arch unet_convlstm --report                      # summary only
    mlflow ui --backend-store-uri sqlite:///downscaling_lab/tune/mlflow.db            # browse the runs
"""
import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dataio                                         # noqa: E402
import train as trainer                               # noqa: E402

TUNE = os.path.join(HERE, "tune")
_spec = importlib.util.spec_from_file_location("srgan_eval", os.path.join(dataio.ROOT, "model", "evaluate.py"))
ref = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ref)

TUNABLE = ("unet3d_hr", "unet3d_hr_calendar", "unet_convlstm")

# The best-known setting of each architecture: enqueued as trial 0 (the baseline every trial is compared with).
BASELINES = {
    "unet3d_hr": {"hp": {"upsample": "bilinear", "pad": "reflect", "residual": True, "kt": 3, "dropout": 0.0}},
    "unet3d_hr_calendar": {"hp": {"upsample": "bilinear", "pad": "reflect", "residual": True, "time_mode": "concat",
                                  "dropout": 0.0}},
    "unet_convlstm": {"hp": {"lstm_filters": 32, "lstm_layers": 1, "skip_lstm": "[]", "dropout": 0.0,
                             "recurrent_dropout": 0.0}},
}
BASE_TRAINING = {"lr": 1e-4, "fss_weight": 0.1, "fss_cutoff": 0.5, "fss_mask": 3, "heavy_weight": 0.0}


def suggest(trial, arch):
    """Search space -> (architecture hyper-parameters, training settings). Loss settings come first: they are
    the main lever on extremes (heavy_weight against MAE's dry bias, FSS threshold and weight for heavy-rain
    areas); the architecture choices are the ones that changed heavy-rain skill in earlier runs."""
    tr = {
        "lr": trial.suggest_float("lr", 3e-5, 1e-3, log=True),
        "fss_weight": trial.suggest_float("fss_weight", 0.0, 1.0),
        "fss_cutoff": trial.suggest_float("fss_cutoff", 0.35, 0.70),       # ~7 to ~50 mm / 6 h
        "fss_mask": trial.suggest_categorical("fss_mask", [3, 9]),
        "heavy_weight": trial.suggest_float("heavy_weight", 0.0, 8.0),
    }
    hp = {"dropout": trial.suggest_float("dropout", 0.0, 0.2)}
    if arch in ("unet3d_hr", "unet3d_hr_calendar"):
        hp["upsample"] = trial.suggest_categorical("upsample", ["bilinear", "transpose"])
        hp["pad"] = trial.suggest_categorical("pad", ["reflect", "zero"])
        hp["residual"] = trial.suggest_categorical("residual", [True, False])
    if arch == "unet3d_hr":
        hp["kt"] = trial.suggest_categorical("kt", [1, 3])
    if arch == "unet3d_hr_calendar":
        hp["time_mode"] = trial.suggest_categorical("time_mode", ["concat", "film"])
    if arch == "unet_convlstm":
        hp["lstm_filters"] = trial.suggest_categorical("lstm_filters", [16, 32, 64])
        hp["lstm_layers"] = trial.suggest_categorical("lstm_layers", [1, 2])
        hp["skip_lstm"] = trial.suggest_categorical("skip_lstm", ["[]", "[2]"])   # strings: Optuna wants scalars
        hp["recurrent_dropout"] = trial.suggest_float("recurrent_dropout", 0.0, 0.2)
    return hp, tr


# --------------------------------------------------------------------------- extreme-rain scores

def reference_stats(cache):
    """Scaling range and rain thresholds (mm / 6 h) from the training targets, cached after the first run."""
    if os.path.exists(cache):
        return json.load(open(cache))
    print("computing the training log range and rain percentiles (once)...")
    tp = ref.load_reanalysis()
    log_min, log_max = ref.train_log_range(tp.sel(time=slice(*ref.TRAIN)).values)
    rain = dataio.load_split("train")["rain"]
    sample = ref.to_mm(np.asarray(rain[::7, ..., 0]), log_min, log_max)           # every 7th step
    stats = {"log_min": log_min, "log_max": log_max,
             "q95_mm": float(np.quantile(sample, 0.95)), "q99_mm": float(np.quantile(sample, 0.99)),
             "q999_mm": float(np.quantile(sample, 0.999))}
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    json.dump(stats, open(cache, "w"), indent=2)
    return stats


def extreme_scores(pred, obs, q95, q99):
    """pred, obs: (N, 96, 132) mm. Pixel-level contingency scores above two thresholds, FSS above q99,
    the ratio of the heaviest 0.1% of pixels and of the mean rain where the truth exceeds q99."""
    out = {"MAE": float(np.mean(np.abs(pred - obs))), "bias": float(np.mean(pred - obs))}
    for name, t in (("q95", q95), ("q99", q99)):
        p, o = pred >= t, obs >= t
        hits, misses, false = np.sum(p & o), np.sum(~p & o), np.sum(p & ~o)
        out[f"CSI_{name}"] = float(hits / max(hits + misses + false, 1))
        out[f"POD_{name}"] = float(hits / max(hits + misses, 1))
        out[f"FAR_{name}"] = float(false / max(hits + false, 1))
    out["FSS_q99_9px"] = ref.fss(pred, obs, q99, 9)
    out["P999_ratio"] = float(np.quantile(pred, 0.999) / max(np.quantile(obs, 0.999), 1e-6))
    wet = obs >= q99
    out["amount_ratio_q99"] = float(pred[wet].mean() / max(obs[wet].mean(), 1e-6)) if wet.any() else float("nan")
    out["intensity"] = 1.0 - min(1.0, abs(math.log(max(out["P999_ratio"], 1e-6))))
    return out


def objective_value(s, mae_cap, mae_penalty):
    skill = float(np.mean([s["CSI_q95"], s["CSI_q99"], s["FSS_q99_9px"], s["intensity"]]))
    penalty = mae_penalty * max(0.0, s["MAE"] / mae_cap - 1.0) if mae_cap else 0.0
    return skill - penalty, skill, penalty


def make_scorer(trial, stats, args, study, mlflow):
    """Factory for train.run(extra_callbacks=...): a callback that scores extremes after every epoch."""
    import keras
    import optuna

    def factory(ctx):
        val, spec, hp, model = ctx["val"], ctx["spec"], ctx["hp"], ctx["model"]
        obs = ref.to_mm(np.asarray(val["rain"][..., 0]), stats["log_min"], stats["log_max"])
        tw = int(hp.get("time_window", 1))

        class ExtremeScore(keras.callbacks.Callback):
            def __init__(self):
                super().__init__()
                self.best = -np.inf

            def on_epoch_end(self, epoch, logs=None):
                t0 = time.time()
                p = dataio.predict(self.model, val["X"], spec.temporal, tw, args.batch_size,
                                   sequence_output=spec.sequence_output, cal=val.get("cal"))["rain"][..., 0]
                pred = ref.to_mm(np.minimum(p, 1.0), stats["log_min"], stats["log_max"])
                s = extreme_scores(pred, obs, stats["q95_mm"], stats["q99_mm"])
                cap = study.user_attrs.get("mae_cap", args.mae_cap)
                value, skill, penalty = objective_value(s, None if trial.user_attrs.get("baseline") else cap,
                                                        args.mae_penalty)
                s.update(objective=value, extreme_skill=skill, mae_penalty=penalty)
                for k, v in s.items():
                    logs[f"x_{k}"] = v
                logs["x_seconds"] = round(time.time() - t0, 1)
                extra = {k: logs[k] for k in ("loss", "val_loss") if logs.get(k) is not None}
                mlflow.log_metrics({k: v for k, v in s.items() if np.isfinite(v)} | extra, step=epoch + 1)
                print(f" - extremes: objective {value:.4f} (CSI95 {s['CSI_q95']:.3f}, CSI99 {s['CSI_q99']:.3f}, "
                      f"FSS99 {s['FSS_q99_9px']:.3f}, P99.9 ratio {s['P999_ratio']:.2f}, MAE {s['MAE']:.3f})")
                if value > self.best:
                    self.best = value
                    self.model.save(os.path.join(ctx["run_dir"], "best_extreme.keras"))
                    trial.set_user_attr("best_epoch", epoch + 1)
                    trial.set_user_attr("best_scores", {k: round(v, 5) for k, v in s.items() if np.isfinite(v)})
                trial.report(value, epoch + 1)
                if trial.should_prune():
                    raise optuna.TrialPruned(f"pruned after epoch {epoch + 1} (objective {value:.4f})")

        return [ExtremeScore()]
    return factory


# --------------------------------------------------------------------------- study

def setup_mlflow(experiment):
    import mlflow
    os.makedirs(TUNE, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///" + os.path.join(TUNE, "mlflow.db"))
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location="file://" + os.path.join(TUNE, "mlartifacts", experiment))
    mlflow.set_experiment(experiment)
    return mlflow


def train_argv(arch, name, args, hp, tr):
    argv = ["--arch", arch, "--name", name, "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
            "--train-eval", "0", "--verbose", str(args.verbose), "--seed", str(args.seed), "--device", args.device,
            "--overwrite"]
    if args.limit_train:
        argv += ["--limit-train", str(args.limit_train)]
    if args.limit_val:
        argv += ["--limit-val", str(args.limit_val)]
    for k, v in tr.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    argv += ["--hp"] + [f"{k}={v if isinstance(v, str) else json.dumps(v)}"
                        for k, v in hp.items()]
    return argv


def write_report(study, path):
    import optuna
    trials = [t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)]
    if not trials:
        print("no finished trials yet")
        return
    keys = sorted({k for t in trials for k in t.params})
    score_keys = ["objective", "extreme_skill", "CSI_q95", "CSI_q99", "FSS_q99_9px", "P999_ratio",
                  "amount_ratio_q99", "POD_q99", "FAR_q99", "MAE", "bias"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial", "state", "baseline", "value", "best_epoch"] + score_keys + keys)
        for t in trials:
            s = t.user_attrs.get("best_scores", {})
            w.writerow([t.number, t.state.name, bool(t.user_attrs.get("baseline")), t.value,
                        t.user_attrs.get("best_epoch")] + [s.get(k) for k in score_keys]
                       + [t.params.get(k) for k in keys])
    done = sorted([t for t in trials if t.value is not None], key=lambda t: -t.value)
    print(f"\n{len(trials)} finished trials ({sum(t.state.name == 'PRUNED' for t in trials)} pruned); table: {path}")
    base = next((t for t in trials if t.user_attrs.get("baseline")), None)
    for t in done[:5]:
        s = t.user_attrs.get("best_scores", {})
        print(f"  trial {t.number:3d}  objective {t.value:.4f}  CSI99 {s.get('CSI_q99', float('nan')):.3f}  "
              f"FSS99 {s.get('FSS_q99_9px', float('nan')):.3f}  P99.9 ratio {s.get('P999_ratio', float('nan')):.2f}  "
              f"MAE {s.get('MAE', float('nan')):.3f}{'  [baseline]' if t is base else ''}")
    if base and base.value is not None and done:
        print(f"  best vs baseline: {done[0].value - base.value:+.4f} objective")
    try:
        imp = optuna.importance.get_param_importances(study)
        print("  parameter importance:", ", ".join(f"{k} {v:.2f}" for k, v in list(imp.items())[:6]))
    except Exception as e:                           # needs enough completed trials (and scikit-learn)
        print(f"  (parameter importance unavailable: {e.__class__.__name__})")
    if done:
        b = done[0]
        hp = {k: v for k, v in b.params.items() if k not in BASE_TRAINING}
        tr = {k: v for k, v in b.params.items() if k in BASE_TRAINING}
        print("\nfull-data training of the best setting:\n  python downscaling_lab/train.py --arch "
              f"{study.user_attrs['arch']} --epochs 20 --lr-patience 2 --patience 5 "
              + " ".join(f"--{k.replace('_', '-')} {v}" for k, v in tr.items())
              + " --hp " + " ".join(f"{k}={v if isinstance(v, str) else json.dumps(v)}"
                                    for k, v in hp.items())
              + f" --name tuned_trial{b.number}")


def main():
    global TUNE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", required=True, choices=TUNABLE)
    ap.add_argument("--study", help="study name (default: <arch>_extremes); re-use it to continue a study")
    ap.add_argument("--n-trials", type=int, default=20, help="trials to run in this invocation")
    ap.add_argument("--timeout", type=float, help="stop starting new trials after this many seconds")
    ap.add_argument("--epochs", type=int, default=6, help="epochs per trial")
    ap.add_argument("--limit-train", type=int, default=4000,
                    help="training steps per trial (first N; 0 = all 20,457). Smaller = faster, noisier")
    ap.add_argument("--limit-val", type=int, help="validation steps (default: all 4,381; extremes are rare)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--mae-tolerance", type=float, default=0.05,
                    help="MAE may exceed the baseline trial's by this fraction before it is penalised")
    ap.add_argument("--mae-penalty", type=float, default=2.0, help="objective lost per 100%% of MAE above the cap")
    ap.add_argument("--mae-cap", type=float, help="fixed MAE cap in mm (default: from the baseline trial)")
    ap.add_argument("--startup-trials", type=int, default=4, help="trials before pruning starts")
    ap.add_argument("--warmup-epochs", type=int, default=2, help="epochs of each trial that are never pruned")
    ap.add_argument("--no-baseline", action="store_true", help="do not enqueue the best-known setting as trial 0")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", choices=["auto", "gpu", "cpu"])
    ap.add_argument("--verbose", type=int, default=2, choices=[0, 1, 2])
    ap.add_argument("--report", action="store_true", help="print the study summary and exit")
    ap.add_argument("--tune-dir", default=TUNE, help="where the Optuna/MLflow databases and reports go")
    args = ap.parse_args()
    TUNE = os.path.abspath(args.tune_dir)

    import optuna
    import keras
    study_name = args.study or f"{args.arch}_extremes"
    os.makedirs(TUNE, exist_ok=True)
    study = optuna.create_study(
        study_name=study_name, storage="sqlite:///" + os.path.join(TUNE, "optuna.db"), load_if_exists=True,
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed, multivariate=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=args.startup_trials, n_warmup_steps=args.warmup_epochs))
    study.set_user_attr("arch", args.arch)
    report_path = os.path.join(TUNE, f"{study_name}_trials.csv")
    if args.report:
        write_report(study, report_path)
        return

    stats = reference_stats(os.path.join(HERE, "tune", "reference_stats.json"))
    print(f"extreme thresholds from training rain: P95 {stats['q95_mm']:.2f} mm, P99 {stats['q99_mm']:.2f} mm, "
          f"P99.9 {stats['q999_mm']:.2f} mm per 6 h")
    if not args.no_baseline and not study.trials:
        study.enqueue_trial({**BASE_TRAINING, **BASELINES[args.arch]["hp"]}, user_attrs={"baseline": True},
                            skip_if_exists=True)

    mlflow = setup_mlflow(study_name)
    limit_train = args.limit_train or None
    args.limit_train = limit_train

    def objective(trial):
        hp, tr = suggest(trial, args.arch)
        name = f"tune_{study_name}/trial_{trial.number:03d}"
        argv = train_argv(args.arch, name, args, hp, tr)
        with mlflow.start_run(run_name=f"trial_{trial.number:03d}", nested=True):
            mlflow.set_tags({"arch": args.arch, "study": study_name, "trial": trial.number,
                             "baseline": bool(trial.user_attrs.get("baseline"))})
            mlflow.log_params({**hp, **tr, "epochs": args.epochs, "limit_train": limit_train or "all",
                               "limit_val": args.limit_val or "all"})
            targs = trainer.build_parser().parse_args(argv)
            state = "COMPLETE"
            try:
                out = trainer.run(targs, extra_callbacks=make_scorer(trial, stats, args, study, mlflow))
                run_dir = out["run_dir"]
            except optuna.TrialPruned:
                state = "PRUNED"
                run_dir = os.path.join(trainer.RUNS, args.arch, name)
                raise
            finally:
                mlflow.set_tag("state", state)
                for f in ("config.json", "history.csv"):
                    p = os.path.join(trainer.RUNS, args.arch, name, f)
                    if os.path.exists(p):
                        mlflow.log_artifact(p)
                keras.backend.clear_session()
            best = trial.user_attrs.get("best_scores", {})
            mlflow.log_metrics({f"best_{k}": v for k, v in best.items()})
            mlflow.log_metric("best_epoch", trial.user_attrs.get("best_epoch", 0))
            if trial.user_attrs.get("baseline") and not args.mae_cap:
                cap = best["MAE"] * (1 + args.mae_tolerance)
                study.set_user_attr("mae_cap", cap)
                print(f"baseline trial done: MAE cap for later trials {cap:.4f} mm")
            return best["objective"]

    with mlflow.start_run(run_name=f"{study_name} {time.strftime('%Y-%m-%d %H:%M')}"):
        mlflow.set_tags({"arch": args.arch, "study": study_name})
        mlflow.log_params({"epochs_per_trial": args.epochs, "limit_train": limit_train or "all",
                           "mae_tolerance": args.mae_tolerance, "mae_penalty": args.mae_penalty,
                           **{k: round(v, 4) for k, v in stats.items()}})
        study.optimize(objective, n_trials=args.n_trials, timeout=args.timeout, gc_after_trial=True,
                       catch=(ValueError,))
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if done:
            mlflow.log_metric("best_objective", study.best_value)
            mlflow.set_tag("best_trial", study.best_trial.number)
    write_report(study, report_path)


if __name__ == "__main__":
    main()
