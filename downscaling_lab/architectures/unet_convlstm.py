"""
U-Net with a ConvLSTM temporal core. The encoder extracts spatio-temporal features with true 3D
convolutions (kt x 3 x 3, default 3x3x3), and the resulting time series of feature maps is fed to
ConvLSTM layers at the 8x11 bottleneck. Their recurrent state carries information through the whole
window, beyond the +-1 step that one 3x3x3 kernel sees.

    x         (T, 8, 11, 13)   T consecutive 6-hourly GEFS steps (default 5: t-12h .. t+12h)
    calendar  (T, 4)           optional (calendar=true), as in unet3d_hr_calendar

    FixedBilinear                        -> x0 (T, 96, 132, 13)
    encoder (Conv kt x 3 x 3)            96x132 -> 48x66 -> 24x33, pools (1,2,2) (1,2,2) (1,3,3)
    bottleneck (Conv kt x 3 x 3)         (T, 8, 11, 64)       the native GEFS grid
    temporal core at 8x11                lstm_layers x ConvLSTM2D, return_sequences, + calendar if on
                                         h <- h + Conv 1x1x1 (zero-init) of the ConvLSTM output
    optional ConvLSTM on skips           skip_lstm=[2] also runs one on the 24x33 skip, [1, 2] on 48x66 too
    decoder (bilinear resize + Conv dec_kt x 3 x 3) back to 96x132, with skips
    rain = Conv3D 1x1x1 (x0) + zero-init Conv3D 1x1x1 (decoder)   [residual=true]  -> (T, 96, 132, 1)

kt (default 3) is the time size of the encoder and bottleneck kernels. With kt=3 they are true 3D
kernels, so the features the ConvLSTM receives already describe how rain moves between neighbouring
steps, and the skips carry that temporal information to the decoder too. kt=1 makes every encoder
conv a per-step 2D operation; with dec_kt=1 (the default) the ConvLSTM is then the only path between
steps. --hp kt=1 rebuilds the first version of this model exactly (run "bi"). dec_kt=3 also uses 3D
kernels in the decoder, at roughly twice the training time: the decoder works at the full 96x132 grid.

The zero-init projection means training starts from the U-Net alone and the temporal core grows in
from there (compare with --hp lstm_layers=0, the same net without the ConvLSTM).

direction
    "bi"       bidirectional ConvLSTM (forward + backward, concatenated): every output step sees the
               whole window, like unet3d_hr. Best for archives/reanalysis where the future is known.
    "forward"  causal: output step k only sees steps <= k. Evaluated with the default
               --temporal-agg center, step t is then predicted from t-12h .. t only, the past-only
               model needed for real-time use (combine with a longer time_window for more history).

Metal has no fast path for ConvLSTM either; temporal=True keeps it on the CPU under --device auto.
"""
import math

import keras
from keras import layers

from . import register
from .unet3d import FixedBilinear, _block, _upsample
from .unet3d_hr_calendar import BroadcastSeqToMap, _as_bool


def _temporal_core(x, filters, n_layers, ks, direction, dropout, recurrent_dropout, name, extra=None):
    """n_layers stacked ConvLSTM2D over (B, T, h, w, C), added back to x through a zero-init 1x1x1 conv.
    extra: (B, T, h, w, E) seen by the ConvLSTM only (e.g. the calendar map), not added back."""
    h = x if extra is None else layers.Concatenate(name=f"{name}_extra_concat")([x, extra])
    for i in range(1, n_layers + 1):
        lstm = layers.ConvLSTM2D(filters, ks, padding="same", return_sequences=True, dropout=dropout,
                                 recurrent_dropout=recurrent_dropout, name=f"{name}_convlstm{i}")
        if direction == "bi":
            h = layers.Bidirectional(lstm, merge_mode="concat", name=f"{name}_biconvlstm{i}")(h)
        else:
            h = lstm(h)
        h = layers.LayerNormalization(name=f"{name}_ln{i}")(h)
    delta = layers.Conv3D(x.shape[-1], 1, kernel_initializer="zeros", name=f"{name}_proj")(h)
    return layers.Add(name=f"{name}_residual")([x, delta])


@register("unet_convlstm", temporal=True, sequence_output=True,
          defaults=dict(time_window=5, base_filters=8, pool_factors=[2, 2, 3], enc_convs=2, dec_convs=2, ks=3,
                        kt=3, dec_kt=1, lstm_filters=32, lstm_layers=1, lstm_ks=3, direction="bi", skip_lstm=[],
                        dropout=0.0, recurrent_dropout=0.0,
                        upsample="bilinear", pad="reflect", residual=True, calendar=False),
          description="U-Net at 96x132 with 3x3x3 (kt) encoder convs feeding a ConvLSTM temporal core at "
                      "the 8x11 bottleneck (bi or forward/causal), sequence-to-sequence")
def build(input_shape, output_hw, n_classes, time_window, base_filters, pool_factors, enc_convs, dec_convs, ks,
          kt, dec_kt, lstm_filters, lstm_layers, lstm_ks, direction, skip_lstm, dropout, recurrent_dropout,
          upsample, pad, residual, calendar):
    T, h, w, _ = input_shape
    H, W = output_hw
    f = math.prod(pool_factors)
    if H % f or W % f:
        raise ValueError(f"pool_factors {pool_factors} (product {f}) must divide the output grid {H}x{W}")
    kt, dec_kt = int(kt), int(dec_kt)
    if ks % 2 == 0 or lstm_ks % 2 == 0 or kt % 2 == 0 or dec_kt % 2 == 0:
        raise ValueError("ks, lstm_ks, kt and dec_kt must be odd")
    if direction not in ("bi", "forward"):
        raise ValueError(f"direction must be 'bi' or 'forward', got {direction!r}")
    skip_lstm = [int(l) for l in (skip_lstm if isinstance(skip_lstm, (list, tuple)) else [skip_lstm])]
    if any(not 0 <= l < len(pool_factors) for l in skip_lstm):
        raise ValueError(f"skip_lstm levels must be in 0..{len(pool_factors) - 1}, got {skip_lstm}")
    residual, calendar = _as_bool(residual), _as_bool(calendar)
    if calendar and int(lstm_layers) == 0:
        raise ValueError("calendar=true feeds the ConvLSTM core, so it needs lstm_layers >= 1")
    lstm_args = dict(n_layers=int(lstm_layers), ks=lstm_ks, direction=direction, dropout=dropout,
                     recurrent_dropout=recurrent_dropout)

    inp = keras.Input(shape=input_shape, name="x")
    cal = keras.Input(shape=(T, 4), name="calendar") if calendar else None
    x0 = FixedBilinear((H, W), (h, w), name="bilinear_to_target")(inp)              # (T, 96, 132, C)

    # encoder: kt x ks x ks kernels (3x3x3 by default) extract spatio-temporal features
    x, skips = x0, []
    for level, p in enumerate(pool_factors):
        x = _block(x, base_filters * 2 ** level, enc_convs, kt, ks, False, 0.0, f"enc{level}", pad)
        skips.append(x)
        x = layers.MaxPooling3D(pool_size=(1, p, p), name=f"pool{level}")(x)
    x = _block(x, base_filters * 2 ** len(pool_factors), enc_convs, kt, ks, False, 0.0, "bottleneck", pad)

    # temporal core at the native 8x11 grid: the ConvLSTM reads the time series of encoder features
    if lstm_args["n_layers"] > 0:
        cal_map = BroadcastSeqToMap(x.shape[2:4], name="bottleneck_cal_map")(cal) if calendar else None
        x = _temporal_core(x, lstm_filters, name="core", extra=cal_map, **lstm_args)
        for level in skip_lstm:
            skips[level] = _temporal_core(skips[level], base_filters * 2 ** level, name=f"skip{level}_core",
                                          **{**lstm_args, "n_layers": 1})
    if dropout:
        x = layers.SpatialDropout3D(dropout, name="bottleneck_drop")(x)

    # decoder: dec_kt x ks x ks kernels (per step by default; the skips already carry temporal features)
    for level in reversed(range(len(pool_factors))):
        p = pool_factors[level]
        x = _upsample(x, base_filters * 2 ** level, p, ks, upsample, pad, f"up{level}")
        x = layers.Concatenate(name=f"skip{level}")([x, skips[level]])
        x = _block(x, base_filters * 2 ** level, dec_convs, dec_kt, ks, False, 0.0, f"dec{level}", pad)

    if not residual:
        rain = layers.Conv3D(1, 1, name="rain")(x)
    else:
        base = layers.Conv3D(1, 1, name="linear_base")(x0)
        corr = layers.Conv3D(1, 1, kernel_initializer="zeros", name="correction")(x)
        rain = layers.Add(name="rain")([base, corr])

    inputs = {"x": inp, "calendar": cal} if calendar else inp
    return keras.Model(inputs, {"rain": rain}, name="unet_convlstm")
