"""
Learning curves from the history.csv that train.py writes for every run.

  plot_run(run_dir, path)      one run: training vs validation loss per epoch, best epoch marked
                               (evaluate.py writes it to <run>/eval/learning_curves.png)
  plot_runs(run_dirs, path)    every run on one figure, to compare how fast and how far each model learns
                               (compare.py writes it to runs/learning_curves.png)

The compared quantity is the RAIN loss (MAE + fss_weight * (1 - FSS) on scaled rain), which every
architecture is trained on. Multi-task models also log a class loss; their total "loss" includes it, so
for them the "rain_loss" columns are used instead.

Runs trained with --train-eval also log the training loss RE-SCORED at the end of each epoch with the
epoch-end weights in inference mode (train_eval_* columns), measured exactly like validation. That is
the line to compare against validation; the usual training loss is a running average over the epoch.

Usage (from the repo root):
    python downscaling_lab/learning_curves.py                       # all runs -> runs/learning_curves.png
    python downscaling_lab/learning_curves.py --run downscaling_lab/runs/unet3d_hr/<run>
"""
import argparse
import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")

# Okabe-Ito: a colour-blind-safe categorical palette, assigned in fixed order (never cycled by rank)
PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000", "#999999"]
INK, MUTED, GRID = "#1a2230", "#5a6578", "#e3e7ee"


def load_history(run_dir):
    """-> dict with epoch (1-based), train, val (rain loss), seconds, and the raw columns."""
    path = os.path.join(run_dir, "history.csv")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"{path} is empty")
    cols = {k: [float(r[k]) if r[k] not in ("", None) else float("nan") for r in rows] for k in rows[0]
            if any(r[k] != "NA" for r in rows)}      # Keras logs val_* as NA when there are no validation years
    tr = "rain_loss" if "rain_loss" in cols else "loss"
    va = "val_rain_loss" if "val_rain_loss" in cols else "val_loss"
    te = "train_eval_rain_loss" if "train_eval_rain_loss" in cols else "train_eval_loss"
    return {"epoch": [int(e) + 1 for e in cols["epoch"]], "train": cols[tr], "val": cols.get(va),
            "train_eval": cols.get(te),
            "seconds": cols.get("epoch_seconds"), "columns": cols, "uses": (tr, va)}


def run_label(run_dir):
    arch, run = os.path.normpath(run_dir).split(os.sep)[-2:]
    hp = ""
    cfg = os.path.join(run_dir, "config.json")
    if os.path.exists(cfg):
        c = json.load(open(cfg))
        h = c.get("hparams", {})
        bits = [f"{k}={h[k]}" for k in ("upsample", "pad", "residual", "kt", "factorized") if k in h
                and h[k] not in ("transpose", "zero", False, 3)]
        hp = f" ({', '.join(bits)})" if bits else ""
    return f"{arch} / {run}{hp}"


def summary(h):
    """Numbers worth printing next to the curve."""
    val = h["val"] or []
    i = min(range(len(val)), key=lambda k: val[k]) if val else len(h["train"]) - 1
    out = {"epochs": len(h["epoch"]), "best_epoch": h["epoch"][i],
           "best_val_rain_loss": val[i] if val else None,
           "train_rain_loss_at_best": h["train"][i],
           "final_train_rain_loss": h["train"][-1], "final_val_rain_loss": val[-1] if val else None,
           "train_eval_rain_loss_at_best": h["train_eval"][i] if h["train_eval"] else None,
           "loss_columns": list(h["uses"])}
    if h["seconds"]:
        out["minutes_per_epoch"] = sum(h["seconds"]) / len(h["seconds"]) / 60
    # still improving? best epoch among the last 3
    out["still_improving"] = bool(val) and h["epoch"][i] > len(val) - 3
    return out


def _style(ax):
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def plot_run(run_dir, path, label=None, ylabel="rain loss = MAE + 0.1·(1 − FSS), scaled"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = load_history(run_dir)
    s = summary(h)
    label = label or run_label(run_dir)
    multitask = "class_loss" in h["columns"]
    fig, axes = plt.subplots(1, 2 if multitask else 1, figsize=(12 if multitask else 7.5, 4.6),
                             constrained_layout=True, squeeze=False)
    ax = axes[0, 0]
    if h["train_eval"]:
        ax.plot(h["epoch"], h["train"], color=PALETTE[0], lw=1.2, ls="--", alpha=0.6,
                label="training, running average during the epoch")
        ax.plot(h["epoch"], h["train_eval"], color=PALETTE[0], lw=2, marker="o", ms=4,
                label="training, re-scored with epoch-end weights")
    else:
        ax.plot(h["epoch"], h["train"], color=PALETTE[0], lw=2, ls="--", marker="o", ms=4, label="training")
    if h["val"]:
        ax.plot(h["epoch"], h["val"], color=PALETTE[1], lw=2, marker="o", ms=4, label="validation")
        b = s["best_epoch"]
        ax.plot([b], [s["best_val_rain_loss"]], "o", ms=11, mfc="none", mec=INK, mew=1.6)
        ax.annotate(f"best epoch {b}\nval {s['best_val_rain_loss']:.4f}", (b, s["best_val_rain_loss"]),
                    xytext=(0, 18), textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xlabel("epoch", color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.legend(frameon=False, fontsize=9)
    sub = f"{s['minutes_per_epoch']:.0f} min/epoch · " if "minutes_per_epoch" in s else ""
    trend = "no validation years" if not h["val"] else (
        "still improving at the end" if s["still_improving"] else "validation loss levelled off")
    ax.set_title(f"{label}\n{sub}{trend}",
                 fontsize=10, color=INK, loc="left")
    _style(ax)
    if multitask:
        c = h["columns"]
        a2 = axes[0, 1]
        rescored = "train_eval_class_loss" in c
        a2.plot(h["epoch"], c["class_loss"], color=PALETTE[2], lw=1.2 if rescored else 2, ls="--",
                alpha=0.6 if rescored else 1, marker=None if rescored else "o", ms=4,
                label="training, running average during the epoch" if rescored else "training")
        if rescored:
            a2.plot(h["epoch"], c["train_eval_class_loss"], color=PALETTE[2], lw=2, marker="s", ms=4,
                    label="training, re-scored with epoch-end weights")
        if "val_class_loss" in c:
            a2.plot(h["epoch"], c["val_class_loss"], color=PALETTE[3], lw=2, marker="o", ms=4, label="validation")
        a2.set_xlabel("epoch", color=INK)
        a2.set_ylabel("class loss (weighted cross-entropy)", color=INK)
        a2.set_title("Classification head (enters the total loss × class_loss_weight)", fontsize=10, color=INK, loc="left")
        a2.legend(frameon=False, fontsize=9)
        _style(a2)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return s


def plot_runs(run_dirs, path):
    """All runs: validation (left) and training (right) rain loss per epoch, one colour per run."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = []
    for d in sorted(run_dirs):
        try:
            runs.append((d, load_history(d)))
        except (OSError, ValueError, KeyError):
            continue
    if not runs:
        return []
    fig, (av, at) = plt.subplots(1, 2, figsize=(14, 5.6), constrained_layout=True, sharey=True)
    rows = []
    for k, (d, h) in enumerate(runs):
        col = PALETTE[k % len(PALETTE)]
        lab = run_label(d)
        s = summary(h)
        if h["val"]:
            av.plot(h["epoch"], h["val"], color=col, lw=2, marker="o", ms=3.5, label=lab)
            av.plot([s["best_epoch"]], [s["best_val_rain_loss"]], "o", ms=9, mfc="none", mec=col, mew=1.6)
        at.plot(h["epoch"], h["train"], color=col, lw=2, ls="--", marker="o", ms=3.5, label=lab)
        rows.append((lab, s))
    av.set_title("Validation rain loss (circle = best epoch, the checkpoint that is evaluated)",
                 fontsize=10, color=INK, loc="left")
    at.set_title("Training rain loss", fontsize=10, color=INK, loc="left")
    for a in (av, at):
        a.set_xlabel("epoch", color=INK)
        _style(a)
    av.set_ylabel("MAE + 0.1·(1 − FSS) on scaled rain (lower is better)", color=INK)
    handles, labels = av.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("How each model learns: the same rain loss, scored on the same validation years (2014–2016)\n"
                 "Sequence-to-sequence models (unet3d_seq, unet3d_hr) are scored on all 5 steps of each window, including the edge "
                 "steps with one-sided context,\nthe others on one step only, so the curves are close but not identical "
                 "measures. Use the test metrics (comparison.csv) for the final ranking.", fontsize=9.5, color=INK)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return rows


def all_run_dirs():
    return [os.path.dirname(p) for p in glob.glob(os.path.join(RUNS, "*", "*", "history.csv"))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", help="one run folder; default: every run under runs/")
    ap.add_argument("--out", help="output png")
    args = ap.parse_args()
    if args.run:
        out = args.out or os.path.join(args.run, "learning_curves.png")
        print(json.dumps(plot_run(args.run, out), indent=2))
    else:
        out = args.out or os.path.join(RUNS, "learning_curves.png")
        for lab, s in plot_runs(all_run_dirs(), out):
            print(f"{lab:60s} best epoch {s['best_epoch']:>2}/{s['epochs']:<2}  val {s['best_val_rain_loss']:.4f}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
