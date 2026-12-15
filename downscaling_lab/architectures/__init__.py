"""
Architecture registry.

To add an architecture, create a new module in this folder (e.g. `my_net.py`) with a build function
decorated by `@register(...)`. Every module here is imported automatically, so nothing else has to
change: `train.py --arch my_net` will find it.

The contract every build function must follow
---------------------------------------------
    build(input_shape, output_hw, n_classes, **hparams) -> keras.Model

    input_shape  (8, 11, 13)      for temporal=False   (one timestep)
                 (T, 8, 11, 13)   for temporal=True    (T = hparams["time_window"] consecutive steps,
                                                        centred on the step being downscaled)
    output_hw    (96, 132)
    returns      a model whose outputs are a dict:
                   "rain"   (96, 132, 1)  scaled rain, required
                            (T, 96, 132, 1) if sequence_output=True (one map per window step)
                   "class"  (8, 11, n_classes) softmax, optional (only for multi-task models)

Everything else (data, losses, training loop, evaluation, run folders) is shared, so architectures
are compared on exactly the same data and scores.
"""
import importlib
import pkgutil
from dataclasses import dataclass
from typing import Callable, Any


@dataclass(frozen=True)
class ArchSpec:
    name: str
    build: Callable
    temporal: bool       # True -> input has a time axis of length hparams["time_window"]
    sequence_output: bool  # True -> "rain" has a time axis too and is trained on every window step
    defaults: dict       # default hyper-parameters, overridable with train.py --hp key=value
    description: str


REGISTRY: dict[str, ArchSpec] = {}


def register(name: str, *, temporal, defaults=None, description="", sequence_output=False):
    defaults = dict(defaults or {})
    if temporal and "time_window" not in defaults:
        raise ValueError(f"{name}: temporal architectures need a default 'time_window'")
    if sequence_output and not temporal:
        raise ValueError(f"{name}: sequence_output needs temporal=True")

    def deco(fn: Any):
        if name in REGISTRY:
            raise ValueError(f"architecture '{name}' is registered twice")
        doc = description or (fn.__doc__ or "").strip().split("\n")[0]
        REGISTRY[name] = ArchSpec(name, fn, temporal, sequence_output, defaults, doc)
        return fn
    return deco


def get(name: str) -> ArchSpec:
    if name not in REGISTRY:
        raise KeyError(f"unknown architecture '{name}'. Available: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[name]


def input_shape_for(spec, hparams, lr_shape) -> tuple:
    """Model input shape for this architecture: lr_shape = (8, 11, n_channels)."""
    return (int(hparams["time_window"]), *lr_shape) if spec.temporal else tuple(lr_shape)


for _m in pkgutil.iter_modules(__path__):
    if not _m.name.startswith("_"):
        importlib.import_module(f"{__name__}.{_m.name}")
