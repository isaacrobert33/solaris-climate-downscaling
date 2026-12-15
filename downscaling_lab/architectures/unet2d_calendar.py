"""
2D U-Net that downscales ONE 6-hourly step, conditioned on the calendar: time of day and day of year.

The calendar input is 4 numbers per step (dataio.calendar_features):
    [sin, cos](2*pi * UTC hour / 24)          diurnal cycle   (00/06/12/18 UTC; local time is UTC+8)
    [sin, cos](2*pi * day of year / 365.25)   seasonal cycle  (NE / SW monsoon)

    x (8, 11, 13) --FixedBilinear--> x0 (96, 132, 13)       calendar (4,)
                                     concat broadcast calendar  -> (96, 132, 17)      [time_mode=concat]
    enc0  n x [Conv2D 3x3 -> BN -> ReLU]  F      (96, 132)  -> skip0, MaxPool 2
    enc1                                  2F     (48,  66)  -> skip1, MaxPool 2
    enc2                                  4F     (24,  33)  -> skip2, MaxPool 3
    bottleneck  (+ calendar concatenated again)   8F (8, 11)   = the native GEFS grid
    dec2/dec1/dec0: upsample, concat skip, n x [Conv-BN-ReLU]  -> (96, 132, F)
    rain = Conv2D 1x1 (x0)  +  Conv2D 1x1 zero-init (decoder)   [residual=true]   -> (96, 132, 1)

time_mode="film" instead conditions with FiLM (Perez et al. 2018): the bottleneck and every decoder level
are rescaled per channel, h * (1 + gamma(calendar)) + beta(calendar), with gamma and beta from a Dense
layer started at zero (so training starts from the unconditioned network).

calendar=false builds the same network without the calendar input: the control run that isolates what
the calendar adds.
"""
import math

import keras
from keras import layers

from . import register
from .unet3d import FixedBilinear


@keras.saving.register_keras_serializable(package="downscaling_lab")
class BroadcastToMap(layers.Layer):
    """(B, C) -> (B, h, w, C): the same value at every grid point."""

    def __init__(self, hw, **kwargs):
        super().__init__(**kwargs)
        self.hw = tuple(hw)

    def call(self, v):
        return keras.ops.tile(v[:, None, None, :], [1, self.hw[0], self.hw[1], 1])

    def compute_output_shape(self, s):
        return (s[0], *self.hw, s[-1])

    def get_config(self):
        return {**super().get_config(), "hw": list(self.hw)}


@keras.saving.register_keras_serializable(package="downscaling_lab")
class FiLM(layers.Layer):
    """h * (1 + gamma) + beta, with gamma, beta (B, C) broadcast over the map."""

    def call(self, h, gamma, beta):
        return h * (1.0 + gamma[:, None, None, :]) + beta[:, None, None, :]

    def compute_output_shape(self, h_shape, *_):
        return h_shape


@keras.saving.register_keras_serializable(package="downscaling_lab")
class Pad2D(layers.Layer):
    """Reflect-pads (lat, lon) so a following 'valid' Conv2D keeps the shape (no zero frame at the edge)."""

    def __init__(self, p, mode="reflect", **kwargs):
        super().__init__(**kwargs)
        self.p, self.mode = int(p), mode

    def call(self, x):
        p = self.p
        return keras.ops.pad(x, [[0, 0], [p, p], [p, p], [0, 0]], mode=self.mode)

    def compute_output_shape(self, s):
        g = lambda n: None if n is None else n + 2 * self.p  # noqa: E731
        return (s[0], g(s[1]), g(s[2]), s[3])

    def get_config(self):
        return {**super().get_config(), "p": self.p, "mode": self.mode}


def _conv_unit(x, filters, ks, pad, name):
    """Conv2D ks x ks (shape-preserving) -> BatchNorm -> ReLU."""
    if pad == "reflect" and ks > 1:
        x = Pad2D(ks // 2, name=f"{name}_pad")(x)
        x = layers.Conv2D(filters, ks, padding="valid", use_bias=False, name=name)(x)
    elif pad in ("zero", "reflect"):
        x = layers.Conv2D(filters, ks, padding="same", use_bias=False, name=name)(x)
    else:
        raise ValueError(f"pad must be 'zero' or 'reflect', got {pad!r}")
    x = layers.BatchNormalization(name=f"{name}_bn")(x)
    return layers.ReLU(name=f"{name}_relu")(x)


def _block(x, filters, n_convs, ks, pad, dropout, name):
    for i in range(1, n_convs + 1):
        x = _conv_unit(x, filters, ks, pad, f"{name}_conv{i}")
    if dropout:
        x = layers.SpatialDropout2D(dropout, name=f"{name}_drop")(x)
    return x


def _upsample(x, filters, p, ks, method, pad, name):
    """transpose: Conv2DTranspose kernel = stride = p (checkerboard-prone);
    nearest / bilinear: fixed resize, then Conv-BN-ReLU (resize-convolution)."""
    if method == "transpose":
        return layers.Conv2DTranspose(filters, p, strides=p, name=name)(x)
    if method not in ("nearest", "bilinear"):
        raise ValueError(f"upsample must be 'transpose', 'nearest' or 'bilinear', got {method!r}")
    x = layers.UpSampling2D(size=p, interpolation=method, name=f"{name}_resize")(x)
    return _conv_unit(x, filters, ks, pad, name)


def _as_bool(v):
    return v in (True, "true", "True", 1)


@register("unet2d_calendar", temporal=False,
          defaults=dict(base_filters=16, pool_factors=[2, 2, 3], enc_convs=2, dec_convs=2, ks=3, dropout=0.0,
                        upsample="bilinear", pad="reflect", residual=True, calendar=True, time_mode="concat"),
          description="2D U-Net on one step at the 96x132 grid, conditioned on time of day + day of year "
                      "(sin/cos channels); calendar=false is the control")
def build(input_shape, output_hw, n_classes, base_filters, pool_factors, enc_convs, dec_convs, ks, dropout,
          upsample, pad, residual, calendar, time_mode):
    h, w, _ = input_shape
    H, W = output_hw
    f = math.prod(pool_factors)
    if H % f or W % f:
        raise ValueError(f"pool_factors {pool_factors} (product {f}) must divide the output grid {H}x{W}")
    if ks % 2 == 0:
        raise ValueError("ks must be odd so the padding is symmetric")
    residual, calendar = _as_bool(residual), _as_bool(calendar)
    if time_mode not in ("concat", "film"):
        raise ValueError(f"time_mode must be 'concat' or 'film', got {time_mode!r}")
    concat, film = calendar and time_mode == "concat", calendar and time_mode == "film"

    inp = keras.Input(shape=input_shape, name="x")
    cal = keras.Input(shape=(4,), name="calendar") if calendar else None
    x0 = FixedBilinear((H, W), (h, w), name="bilinear_to_target")(inp)              # (96, 132, C)

    def condition(x, name):
        """Calendar into feature map x: concatenated (concat) or as a per-channel FiLM (film)."""
        if concat:
            c = BroadcastToMap(x.shape[1:3], name=f"{name}_cal_map")(cal)
            return layers.Concatenate(name=f"{name}_cal_concat")([x, c])
        if film:
            gamma = layers.Dense(x.shape[-1], kernel_initializer="zeros", name=f"{name}_film_gamma")(cal)
            beta = layers.Dense(x.shape[-1], kernel_initializer="zeros", name=f"{name}_film_beta")(cal)
            return FiLM(name=f"{name}_film")(x, gamma, beta)
        return x

    x = condition(x0, "input") if concat else x0

    skips = []
    for level, p in enumerate(pool_factors):
        x = _block(x, base_filters * 2 ** level, enc_convs, ks, pad, dropout, f"enc{level}")
        skips.append(x)
        x = layers.MaxPooling2D(pool_size=p, name=f"pool{level}")(x)

    if concat:
        x = condition(x, "bottleneck")
    x = _block(x, base_filters * 2 ** len(pool_factors), enc_convs, ks, pad, dropout, "bottleneck")
    if film:
        x = condition(x, "bottleneck")

    for level in reversed(range(len(pool_factors))):
        p = pool_factors[level]
        x = _upsample(x, base_filters * 2 ** level, p, ks, upsample, pad, f"up{level}")
        x = layers.Concatenate(name=f"skip{level}")([x, skips[level]])
        x = _block(x, base_filters * 2 ** level, dec_convs, ks, pad, 0.0, f"dec{level}")
        if film:
            x = condition(x, f"dec{level}")

    if not residual:
        rain = layers.Conv2D(1, 1, name="rain")(x)
    else:
        base = layers.Conv2D(1, 1, name="linear_base")(x0)          # smooth, linear in the bilinear input
        corr = layers.Conv2D(1, 1, kernel_initializer="zeros", name="correction")(x)
        rain = layers.Add(name="rain")([base, corr])

    inputs = {"x": inp, "calendar": cal} if calendar else inp
    return keras.Model(inputs, {"rain": rain}, name="unet2d_calendar")
