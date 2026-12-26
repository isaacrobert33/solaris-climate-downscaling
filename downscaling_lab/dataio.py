"""
Shared data pipeline: loads the postprocessed .npy splits and serves batches to any architecture.

For temporal (3D) architectures each sample is a window of `time_window` consecutive 6-hourly steps
centred on the target step. At the start/end of a split the window is padded by repeating the first/
last step, so every step of every split gets a prediction and windows never cross split boundaries.

Calendar inputs: a model built with a dict input containing "calendar" (see uses_calendar) is fed
{"x": X, "calendar": C}, where C holds [sin, cos] of the time of day and of the day of year of each step
(calendar_features). The timestamps are not in the .npy splits; split_times rebuilds them from the
reanalysis time axis (the targets' own times) and caches them as postprocessed_data/time_<split>.npy.
"""
import os

import keras
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POST = os.path.join(ROOT, "postprocessed_data")
LR_HW = (8, 11)
HR_HW = (96, 132)
N_CLASSES = 4


def load_split(split, limit=None):
    """X (N, 8, 11, 13) float32, rain (N, 96, 132, 1) scaled (memory-mapped), cls (N, 8, 11) int."""
    X = np.load(os.path.join(POST, f"X_{split}_ensemble.npy"))
    rain = np.load(os.path.join(POST, f"y_hr_{split}.npy"), mmap_mode="r")
    cls = np.load(os.path.join(POST, f"y_class_{split}.npy"))[..., 0].astype(np.int64)
    if not (len(X) == len(rain) == len(cls)):
        raise ValueError(f"{split}: X, y_hr and y_class have different lengths")
    if X.min() < -0.5 or float(rain[::50].max()) > 1.5:
        raise ValueError(f"{split}: data outside the expected ~[0, 1] range; regenerate it with the notebooks")
    if limit:
        X, rain, cls = X[:limit], rain[:limit], cls[:limit]
    return {"X": X, "rain": rain, "cls": cls}


def split_times(split):
    """(N,) datetime64 valid time of every step of a split, cached in postprocessed_data/time_<split>.npy.
    train = TRAIN period, test = TEST period, val = every step strictly between them (as in the notebooks)."""
    path = os.path.join(POST, f"time_{split}.npy")
    if os.path.exists(path):
        return np.load(path)
    import importlib.util
    spec = importlib.util.spec_from_file_location("srgan_eval", os.path.join(ROOT, "model", "evaluate.py"))
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    t = ref.load_reanalysis().time.values.astype("datetime64[s]")
    (a, b), (c, d) = [np.datetime64(v) for v in ref.TRAIN], [np.datetime64(v) for v in ref.TEST]
    t = {"train": t[(t >= a) & (t <= b)], "val": t[(t > b) & (t < c)], "test": t[(t >= c) & (t <= d)]}[split]
    np.save(path, t)
    return t


def calendar_features(times):
    """(N,) datetime64 -> (N, 4) float32: [sin, cos] of the UTC hour (24 h cycle), [sin, cos] of the day of
    the year (365.25-day cycle). Cyclic, so 18 UTC sits next to 00 UTC and 31 Dec next to 1 Jan."""
    t = np.asarray(times).astype("datetime64[s]")
    days = t.astype("datetime64[D]")
    hour = (t - days).astype(np.int64) / 3600.0
    doy = (days - days.astype("datetime64[Y]")).astype(np.int64)            # 0 = 1 January
    a, b = 2 * np.pi * hour / 24.0, 2 * np.pi * doy / 365.25
    return np.stack([np.sin(a), np.cos(a), np.sin(b), np.cos(b)], axis=-1).astype(np.float32)


def uses_calendar(model):
    """True if the model takes a dict input with a "calendar" entry."""
    return isinstance(model.input, dict) and "calendar" in model.input


def add_calendar(data, split):
    """Attach the calendar features of a (possibly --limit-ed) split as data["cal"]."""
    t = split_times(split)
    if len(t) < len(data["X"]):
        raise ValueError(f"{split}: {len(t)} timestamps for {len(data['X'])} steps")
    data["cal"] = calendar_features(t[:len(data["X"])])
    return data


def window_indices(idx, n, time_window):
    """(B,) target indices -> (B, T) indices of the centred window, clipped to [0, n-1]."""
    half = time_window // 2
    offsets = np.arange(-half, time_window - half)
    return np.clip(np.asarray(idx)[:, None] + offsets, 0, n - 1)


def make_inputs(X, idx, temporal, time_window, cal=None):
    """Model inputs for target steps idx; with cal (N, 4) a dict {"x", "calendar"} (windowed like X)."""
    sel = window_indices(idx, len(X), time_window) if temporal else idx   # (B, T) or (B,)
    if cal is None:
        return X[sel]                                                     # (B, [T,] 8, 11, C)
    return {"x": X[sel], "calendar": cal[sel]}


class Batches(keras.utils.PyDataset):
    """Batches of (inputs, {"rain": ..., "class": ...}) with only the targets the model outputs.
    With sequence_output the rain target is the window of maps, (B, T, 96, 132, 1), aligned with the
    input window (edge steps repeated exactly as in the input)."""

    def __init__(self, data, batch_size, temporal, time_window, outputs, shuffle, seed=0,
                 sequence_output=False, indices=None, **kwargs):
        super().__init__(**kwargs)
        self.d, self.bs, self.temporal, self.T = data, batch_size, temporal, time_window
        self.sequence_output = sequence_output
        self.outputs, self.shuffle = tuple(outputs), shuffle
        self.rng = np.random.default_rng(seed)
        self.n = len(data["X"])                     # always the full series: windows read neighbours
        # indices: serve only these steps (in this order when not shuffled), e.g. a fixed training subset
        self.subset = None if indices is None else np.asarray(indices)
        self.order = self._new_order() if shuffle else (np.arange(self.n) if self.subset is None else self.subset)

    def _new_order(self):
        return self.rng.permutation(self.n) if self.subset is None else self.rng.permutation(self.subset)

    def __len__(self):
        return int(np.ceil(len(self.order) / self.bs))

    def __getitem__(self, i):
        idx = np.sort(self.order[i * self.bs:(i + 1) * self.bs])
        x = make_inputs(self.d["X"], idx, self.temporal, self.T, self.d.get("cal"))
        y = {}
        if "rain" in self.outputs:
            if self.sequence_output:
                win = window_indices(idx, self.n, self.T)                       # (B, T)
                uniq, inv = np.unique(win, return_inverse=True)                # read each map once
                y["rain"] = np.asarray(self.d["rain"][uniq], dtype=np.float32)[inv.reshape(win.shape)]
            else:
                y["rain"] = np.asarray(self.d["rain"][idx], dtype=np.float32)
        if "class" in self.outputs:
            y["class"] = np.eye(N_CLASSES, dtype=np.float32)[self.d["cls"][idx]]
        return x, y

    def on_epoch_end(self):
        if self.shuffle:
            self.order = self._new_order()


def predict(model, X, temporal, time_window, batch_size=32, sequence_output=False, temporal_agg="center",
            cal=None):
    """
    Run the model over every step of X in order; returns a dict of numpy arrays (one per output),
    always with one map per step: rain (N, 96, 132, 1).

    Sequence-output models predict all T steps of each window, so every step is predicted by up to T
    overlapping windows. temporal_agg picks how those become one map per step:
      "center"  use the window centred on the step (full context on both sides)  [default]
      "mean"    average the predictions of every window that contains the step (edge-padded
                positions are skipped, so only genuine neighbours contribute)
    cal: (N, 4) calendar_features of X's steps, required for models that take a calendar input.
    """
    if uses_calendar(model) and cal is None:
        raise ValueError("this model takes calendar inputs: pass cal=calendar_features(times)")
    n = len(X)
    out = {}
    if sequence_output:
        half = time_window // 2
        rain_sum, rain_cnt = None, np.zeros(n, np.float32)

    for start in range(0, n, batch_size):
        idx = np.arange(start, min(start + batch_size, n))
        pred = model.predict_on_batch(make_inputs(X, idx, temporal, time_window,
                                                  cal if uses_calendar(model) else None))
        for k, v in pred.items():
            v = np.asarray(v)
            if k == "rain" and sequence_output:
                if temporal_agg == "center":
                    out.setdefault(k, []).append(v[:, half])
                elif temporal_agg == "mean":
                    if rain_sum is None:
                        rain_sum = np.zeros((n,) + v.shape[2:], np.float32)
                    for pos in range(time_window):
                        tgt = idx + pos - half
                        ok = (tgt >= 0) & (tgt < n)
                        np.add.at(rain_sum, tgt[ok], v[ok, pos])
                        np.add.at(rain_cnt, tgt[ok], 1)
                else:
                    raise ValueError(f"temporal_agg must be 'center' or 'mean', got {temporal_agg!r}")
            else:
                out.setdefault(k, []).append(v)
                
    out = {k: np.concatenate(v) for k, v in out.items()}
    if sequence_output and temporal_agg == "mean":
        out["rain"] = rain_sum / rain_cnt[:, None, None, None]
    return out
