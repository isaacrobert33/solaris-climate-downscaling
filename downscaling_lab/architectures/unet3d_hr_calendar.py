"""
unet3d_hr with calendar inputs: the same sequence-to-sequence 3D U-Net at the 96x132 target grid, plus
time of day and day of year for EVERY step of the window.

    x         (T, 8, 11, 13)   T consecutive 6-hourly GEFS steps (default 5: t-12h .. t+12h)
    calendar  (T, 4)           [sin, cos](2*pi * UTC hour / 24), [sin, cos](2*pi * day of year / 365.25)
                               of each of those steps (dataio.calendar_features, windowed like x)

    FixedBilinear -> x0 (T, 96, 132, 13)
    concat broadcast calendar  -> (T, 96, 132, 17)                        [time_mode=concat]
    encoder 96x132 -> 48x66 -> 24x33, bottleneck 8x11 (+ calendar again), decoder back to 96x132
    rain = Conv3D 1x1x1 (x0) + zero-init Conv3D 1x1x1 (decoder)    [residual=true]  -> (T, 96, 132, 1)

The window already tells the model how the weather evolves around step t; the calendar adds WHEN it
is: the phase of the diurnal cycle (local time is UTC+8) and the monsoon season. The 3x3x3 kernels also
see the calendar change along the window, so every step of the sequence output knows its own hour.

time_mode="film": per-step, per-channel scale and shift h * (1 + gamma) + beta at the bottleneck and after
every decoder block, gamma and beta from zero-initialised Dense layers on each step's calendar.
calendar=false builds exactly unet3d_hr (same layers), as the control.

Defaults are those of the best unet3d_hr run (bilinear_reflect_res).
"""
import math

import keras
from keras import layers

from . import register
from .unet3d import FixedBilinear, _block, _upsample


@keras.saving.register_keras_serializable(package="downscaling_lab")
class BroadcastSeqToMap(layers.Layer):
    """(B, T, C) -> (B, T, h, w, C): each step's values at every grid point of that step."""

    def __init__(self, hw, **kwargs):
        super().__init__(**kwargs)
        self.hw = tuple(hw)

    def call(self, v):
        return keras.ops.tile(v[:, :, None, None, :], [1, 1, self.hw[0], self.hw[1], 1])

    def compute_output_shape(self, s):
        return (s[0], s[1], *self.hw, s[-1])

    def get_config(self):
        return {**super().get_config(), "hw": list(self.hw)}


@keras.saving.register_keras_serializable(package="downscaling_lab")
class FiLM3D(layers.Layer):
    """h (B, T, H, W, C) * (1 + gamma) + beta, with gamma, beta (B, T, C) broadcast over the map."""

    def call(self, h, gamma, beta):
        return h * (1.0 + gamma[:, :, None, None, :]) + beta[:, :, None, None, :]

    def compute_output_shape(self, h_shape, *_):
        return h_shape


def _as_bool(v):
    return v in (True, "true", "True", 1)


@register("unet3d_hr_calendar", temporal=True, sequence_output=True,
          defaults=dict(time_window=5, base_filters=8, pool_factors=[2, 2, 3], enc_convs=2, dec_convs=2,
                        kt=3, ks=3, factorized=False, dropout=0.0,
                        upsample="bilinear", pad="reflect", residual=True, calendar=True, time_mode="concat"),
          description="unet3d_hr (sequence-to-sequence 3D U-Net at 96x132) + time of day and day of year "
                      "for every window step; calendar=false is the control")
def build(input_shape, output_hw, n_classes, time_window, base_filters, pool_factors, enc_convs, dec_convs,
          kt, ks, factorized, dropout, upsample, pad, residual, calendar, time_mode):
    T, h, w, _ = input_shape
    H, W = output_hw
    f = math.prod(pool_factors)
    if H % f or W % f:
        raise ValueError(f"pool_factors {pool_factors} (product {f}) must divide the output grid {H}x{W}")
    if kt % 2 == 0 or ks % 2 == 0:
        raise ValueError("kt and ks must be odd so the padding is symmetric")
    if time_mode not in ("concat", "film"):
        raise ValueError(f"time_mode must be 'concat' or 'film', got {time_mode!r}")
    residual, calendar = _as_bool(residual), _as_bool(calendar)
    concat, film = calendar and time_mode == "concat", calendar and time_mode == "film"

    inp = keras.Input(shape=input_shape, name="x")
    cal = keras.Input(shape=(T, 4), name="calendar") if calendar else None
    x0 = FixedBilinear((H, W), (h, w), name="bilinear_to_target")(inp)              # (T, 96, 132, C)

    def add_calendar(x, name):
        if concat:
            c = BroadcastSeqToMap(x.shape[2:4], name=f"{name}_cal_map")(cal)
            return layers.Concatenate(name=f"{name}_cal_concat")([x, c])
        if film:
            gamma = layers.Dense(x.shape[-1], kernel_initializer="zeros", name=f"{name}_film_gamma")(cal)
            beta = layers.Dense(x.shape[-1], kernel_initializer="zeros", name=f"{name}_film_beta")(cal)
            return FiLM3D(name=f"{name}_film")(x, gamma, beta)
        return x

    x = add_calendar(x0, "input") if concat else x0

    skips = []
    for level, p in enumerate(pool_factors):
        x = _block(x, base_filters * 2 ** level, enc_convs, kt, ks, factorized, dropout, f"enc{level}", pad)
        skips.append(x)
        x = layers.MaxPooling3D(pool_size=(1, p, p), name=f"pool{level}")(x)

    if concat:
        x = add_calendar(x, "bottleneck")
    x = _block(x, base_filters * 2 ** len(pool_factors), enc_convs, kt, ks, factorized, dropout, "bottleneck", pad)
    if film:
        x = add_calendar(x, "bottleneck")

    for level in reversed(range(len(pool_factors))):
        p = pool_factors[level]
        x = _upsample(x, base_filters * 2 ** level, p, ks, upsample, pad, f"up{level}")
        x = layers.Concatenate(name=f"skip{level}")([x, skips[level]])
        x = _block(x, base_filters * 2 ** level, dec_convs, kt, ks, factorized, 0.0, f"dec{level}", pad)
        if film:
            x = add_calendar(x, f"dec{level}")

    if not residual:
        rain = layers.Conv3D(1, 1, name="rain")(x)
    else:
        base = layers.Conv3D(1, 1, name="linear_base")(x0)
        corr = layers.Conv3D(1, 1, kernel_initializer="zeros", name="correction")(x)
        rain = layers.Add(name="rain")([base, corr])

    inputs = {"x": inp, "calendar": cal} if calendar else inp
    return keras.Model(inputs, {"rain": rain}, name="unet3d_hr_calendar")
