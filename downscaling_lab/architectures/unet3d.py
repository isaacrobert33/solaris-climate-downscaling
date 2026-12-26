"""
3D-convolutional U-Nets. The third convolution axis is TIME: the model sees `time_window` consecutive
6-hourly forecast steps (default 5: t-12h .. t+12h), so its 3x3x3 kernels can use how rain systems
move and grow/decay between steps.

Three registered variants share one encoder-decoder (`_unet_trunk`):

unet3d_seq  (sequence-to-sequence, the main model) -- time is kept from input to output
    input                           (5,  8, 11, 13)    5 steps of the 13 coarse GEFS channels
    bilinear resize x4 per step     (5, 32, 44, 13)    fixed, no weights
    enc0  2x Conv3D 3x3x3, 16       (5, 32, 44, 16)
    pool (1,2,2)                    (5, 16, 22, 16)    space only, time untouched
    enc1  2x Conv3D, 32             (5, 16, 22, 32)
    pool (1,2,2)                    (5,  8, 11, 32)
    bottleneck 2x Conv3D, 64        (5,  8, 11, 64)
    up (1,2,2) + skip enc1, 2x Conv (5, 16, 22, 32)
    up (1,2,2) + skip enc0, 2x Conv (5, 32, 44, 16)    = dec0
    Conv3D 1x1x1, 1 filter          (5, 32, 44, 1)     channel collapse only -> rain for all 5 steps
    bilinear resize x3 per step     (5, 96, 132, 1)    fixed, no weights: puts the output on the
                                                       target grid so it is scored against the same
                                                       truth as every other model
    Trained against the 5 target maps of the window; at test time each step's map is taken from the
    window centred on it (or averaged over the windows that contain it, see evaluate.py).

unet3d_coarse  (sequence-to-one) -- same trunk, then a Conv3D with kernel (T,1,1) collapses time to
    the centre step: (5,32,44,16) -> (32,44,16), followed by bilinear x3 and two 3x3 Conv2D refiners.
    upsample="bilinear" (or "nearest") replaces the decoder's Conv3DTranspose with resize-convolution,
    which avoids checkerboard artifacts; the default "transpose" reproduces the earlier runs.

unet3d  (sequence-to-one at full resolution) -- like unet3d_coarse but the trunk runs on 96x132
    (work_factor 12); ~10x slower on CPU.

The work grid (8x11 * work_factor) must divide the 96x132 output and be divisible by 2**depth.
"""
import keras
from keras import layers

from . import register


def _conv_block(x, filters, dropout, name):
    """2 x [Conv3D 3x3x3 (no bias) -> BatchNorm -> ReLU], optional spatial dropout."""
    for i in (1, 2):
        x = layers.Conv3D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv{i}")(x)
        x = layers.BatchNormalization(name=f"{name}_bn{i}")(x)
        x = layers.ReLU(name=f"{name}_relu{i}")(x)
    if dropout:
        x = layers.SpatialDropout3D(dropout, name=f"{name}_drop")(x)
    return x


def _work_grid(input_shape, output_hw, depth, work_factor):
    _, h, w, _ = input_shape
    H, W = output_hw
    wh, ww = h * work_factor, w * work_factor
    if H % wh or W % ww:
        raise ValueError(f"work grid {wh}x{ww} must divide the output grid {H}x{W}")
    if wh % 2 ** depth or ww % 2 ** depth:
        raise ValueError(f"work grid {wh}x{ww} is not divisible by 2**depth = {2 ** depth}; use a smaller depth")
    return wh, ww


def _unet_trunk(input_shape, wh, ww, base_filters, depth, dropout, upsample="transpose"):
    """Input -> bilinear resize -> encoder -> bottleneck -> decoder. Returns (input, dec0 features).
    upsample: how the decoder goes up a level, "transpose" | "nearest" | "bilinear" (see _upsample)."""
    inp = keras.Input(shape=input_shape, name="x")
    x = layers.TimeDistributed(layers.Resizing(wh, ww, interpolation="bilinear"), name="bilinear_resize")(inp)

    skips = []
    for level in range(depth):
        x = _conv_block(x, base_filters * 2 ** level, dropout, f"enc{level}")
        skips.append(x)
        x = layers.MaxPooling3D(pool_size=(1, 2, 2), name=f"pool{level}")(x)

    x = _conv_block(x, base_filters * 2 ** depth, dropout, "bottleneck")

    for level in reversed(range(depth)):
        x = _upsample(x, base_filters * 2 ** level, 2, 3, upsample, "zero", f"up{level}")
        x = layers.Concatenate(name=f"skip{level}")([x, skips[level]])
        x = _conv_block(x, base_filters * 2 ** level, 0.0, f"dec{level}")
    return inp, x


# --------------------------------------------------------------------------- sequence-to-sequence

# @register("unet3d_seq", temporal=True, sequence_output=True,
#           defaults=dict(time_window=5, base_filters=16, depth=2, dropout=0.0, work_factor=4),
#           description="3D U-Net, sequence-to-sequence: keeps time end to end, collapses only channels "
#                       "after dec0 -> (5, 32, 44, 1), fixed bilinear to (5, 96, 132, 1)")
# def build_seq(input_shape, output_hw, n_classes, time_window, base_filters, depth, dropout, work_factor):
#     H, W = output_hw
#     wh, ww = _work_grid(input_shape, output_hw, depth, work_factor)
#     inp, x = _unet_trunk(input_shape, wh, ww, base_filters, depth, dropout)
#     rain_work = layers.Conv3D(1, 1, name="channel_collapse")(x)                 # (T, wh, ww, 1)
#     if (wh, ww) == (H, W):
#         rain = layers.Identity(name="rain")(rain_work)
#     else:
#         rain = layers.TimeDistributed(layers.Resizing(H, W, interpolation="bilinear"), name="rain")(rain_work)
#     return keras.Model(inp, {"rain": rain}, name="unet3d_seq")


# --------------------------------------------------------------------------- sequence-to-one

def _build_seq_to_one(input_shape, output_hw, base_filters, depth, dropout, work_factor, refine_filters, name,
                      upsample="transpose"):
    T = input_shape[0]
    H, W = output_hw
    wh, ww = _work_grid(input_shape, output_hw, depth, work_factor)
    inp, x = _unet_trunk(input_shape, wh, ww, base_filters, depth, dropout, upsample)

    x = layers.Conv3D(base_filters, (T, 1, 1), padding="valid", activation="relu", name="collapse_time")(x)
    x = layers.Reshape((wh, ww, base_filters), name="drop_time_axis")(x)
    if (wh, ww) != (H, W):
        x = layers.UpSampling2D(size=(H // wh, W // ww), interpolation="bilinear", name="final_upsample")(x)
        for i in (1, 2):
            x = layers.Conv2D(refine_filters, 3, padding="same", activation="relu", name=f"refine{i}")(x)
    rain = layers.Conv2D(1, 1, name="rain")(x)
    return keras.Model(inp, {"rain": rain}, name=name)


@register("unet3d", temporal=True,
          defaults=dict(time_window=5, base_filters=16, depth=2, dropout=0.0),
          description="3D U-Net, sequence-to-one (centre step), trunk on the full 96x132 grid")
def build(input_shape, output_hw, n_classes, time_window, base_filters, depth, dropout):
    work_factor = output_hw[0] // input_shape[1]
    return _build_seq_to_one(input_shape, output_hw, base_filters, depth, dropout, work_factor, 0, "unet3d")


@register("unet3d_coarse", temporal=True,
          defaults=dict(time_window=5, base_filters=16, depth=2, dropout=0.0, work_factor=4, refine_filters=16,
                        upsample="transpose"),
          description="3D U-Net, sequence-to-one (centre step), trunk on 32x44, then bilinear + 2D-conv to 96x132")
def build_coarse(input_shape, output_hw, n_classes, time_window, base_filters, depth, dropout, work_factor, refine_filters,
                 upsample="transpose"):
    return _build_seq_to_one(input_shape, output_hw, base_filters, depth, dropout, work_factor, refine_filters,
                             "unet3d_coarse", upsample)


# =========================================================================== target-resolution U-Net

@keras.saving.register_keras_serializable(package="downscaling_lab")
class FixedBilinear(layers.Layer):
    """
    Bilinear interpolation of every time step from (h, w) to (H, W) with the SAME corner-aligned grid
    as scipy.ndimage.zoom(order=1), i.e. exactly how the 96x132 truth and the bilinear baseline were
    made. Coarse index i sits at fine position i*(H-1)/(h-1). Implemented as two fixed (non-trainable)
    interpolation matrices: out = A . x . B^T for each step and channel.
    """

    def __init__(self, out_hw, in_hw, **kwargs):
        kwargs["trainable"] = False                 # fixed interpolation, nothing to learn
        super().__init__(**kwargs)
        self.out_hw, self.in_hw = tuple(out_hw), tuple(in_hw)
        self._A = self._matrix(self.out_hw[0], self.in_hw[0])
        self._B = self._matrix(self.out_hw[1], self.in_hw[1])

    @staticmethod
    def _matrix(n_out, n_in):
        import numpy as np
        pos = np.arange(n_out) * (n_in - 1) / (n_out - 1)
        i0 = np.minimum(np.floor(pos).astype(int), n_in - 2)
        w = pos - i0
        M = np.zeros((n_out, n_in), np.float32)
        M[np.arange(n_out), i0] = 1 - w
        M[np.arange(n_out), i0 + 1] += w
        return M

    def call(self, x):                                   # x: (B, T, h, w, C), or (B, h, w, C) for one step
        A = keras.ops.convert_to_tensor(self._A, dtype=x.dtype)
        B = keras.ops.convert_to_tensor(self._B, dtype=x.dtype)
        if len(x.shape) == 4:
            return keras.ops.einsum("yh,bhwc,xw->byxc", A, x, B)
        return keras.ops.einsum("yh,bthwc,xw->btyxc", A, x, B)

    def compute_output_shape(self, input_shape):
        return (*input_shape[:-3], *self.out_hw, input_shape[-1])

    def get_config(self):
        return {**super().get_config(), "out_hw": list(self.out_hw), "in_hw": list(self.in_hw)}


@keras.saving.register_keras_serializable(package="downscaling_lab")
class Pad3D(layers.Layer):
    """Pads (time, lat, lon) of a (B, T, H, W, C) tensor with `mode` ("reflect" or "symmetric") so a
    following 'valid' Conv3D keeps the shape, without pretending there is zero rain outside the domain."""

    def __init__(self, pt, ps, mode="reflect", **kwargs):
        super().__init__(**kwargs)
        self.pt, self.ps, self.mode = int(pt), int(ps), mode

    def call(self, x):
        return keras.ops.pad(x, [[0, 0], [self.pt, self.pt], [self.ps, self.ps], [self.ps, self.ps], [0, 0]],
                             mode=self.mode)

    def compute_output_shape(self, s):
        g = lambda n, p: None if n is None else n + 2 * p
        return (s[0], g(s[1], self.pt), g(s[2], self.ps), g(s[3], self.ps), s[4])

    def get_config(self):
        return {**super().get_config(), "pt": self.pt, "ps": self.ps, "mode": self.mode}


def _conv(x, filters, kernel, pad, name, use_bias=False, **kw):
    """Conv3D that keeps (T, H, W): 'same' zero padding, or explicit reflect padding + 'valid'."""
    kt, kh, kw_ = kernel
    if pad == "zero" or (kt == 1 and kh == 1 and kw_ == 1):
        return layers.Conv3D(filters, kernel, padding="same", use_bias=use_bias, name=name, **kw)(x)
    if pad == "reflect":
        # reflect mirrors without repeating the edge; it needs more steps than the pad width, so the
        # (short) time axis falls back to "symmetric" (mirror including the edge) when it is too short
        mode = "reflect" if x.shape[1] > kt // 2 else "symmetric"
    else:
        raise ValueError(f"pad must be 'zero' or 'reflect', got {pad!r}")
    x = Pad3D(kt // 2, kh // 2, mode, name=f"{name}_pad")(x)
    return layers.Conv3D(filters, kernel, padding="valid", use_bias=use_bias, name=name, **kw)(x)


def _conv_unit(x, filters, kt, ks, factorized, name, pad="zero"):
    """One convolution unit -> BatchNorm -> ReLU.
    factorized=True splits a kt x ks x ks kernel into a spatial 1 x ks x ks conv and a temporal
    kt x 1 x 1 conv, each followed by BN + ReLU ("(2+1)D", Tran et al. 2018)."""
    if factorized and kt > 1 and ks > 1:
        parts = [((1, ks, ks), "s"), ((kt, 1, 1), "t")]
    else:
        parts = [((kt, ks, ks), "")]
    for kernel, tag in parts:
        x = _conv(x, filters, kernel, pad, f"{name}{tag}")
        x = layers.BatchNormalization(name=f"{name}{tag}_bn")(x)
        x = layers.ReLU(name=f"{name}{tag}_relu")(x)
    return x


def _block(x, filters, n_convs, kt, ks, factorized, dropout, name, pad="zero"):
    for i in range(1, n_convs + 1):
        x = _conv_unit(x, filters, kt, ks, factorized, f"{name}_conv{i}", pad)
    if dropout:
        x = layers.SpatialDropout3D(dropout, name=f"{name}_drop")(x)
    return x


def _upsample(x, filters, p, ks, method, pad, name):
    """Spatial upsampling by p (time untouched).
    transpose: Conv3DTranspose (1,p,p) stride (1,p,p) -- learned, but kernel = stride, so each of the
               p x p output phases gets its own weights -> checkerboard (Odena et al. 2016)
    nearest / bilinear: fixed resize, then a (1,ks,ks) conv + BN + ReLU ("resize-convolution"): every
               output pixel is made by the same weights, so no phase pattern."""
    if method == "transpose":
        return layers.Conv3DTranspose(filters, (1, p, p), strides=(1, p, p), name=name)(x)
    if method not in ("nearest", "bilinear"):
        raise ValueError(f"upsample must be 'transpose', 'nearest' or 'bilinear', got {method!r}")
    x = layers.TimeDistributed(layers.UpSampling2D(size=p, interpolation=method), name=f"{name}_resize")(x)
    return _conv_unit(x, filters, 1, ks, False, name, pad)


@register("unet3d_hr", temporal=True, sequence_output=True,
          defaults=dict(time_window=5, base_filters=8, pool_factors=[2, 2, 3], enc_convs=2, dec_convs=2,
                        kt=3, ks=3, factorized=False, dropout=0.0,
                        upsample="transpose", pad="zero", residual=False),
          description="3D U-Net, sequence-to-sequence, learning at the target 96x132 grid: corner-aligned "
                      "bilinear input, 3 encoder levels (96x132 -> 48x66 -> 24x33) and an 8x11 bottleneck")
def build_hr(input_shape, output_hw, n_classes, time_window, base_filters, pool_factors, enc_convs, dec_convs,
             kt, ks, factorized, dropout, upsample="transpose", pad="zero", residual=False):
    """
    input (T, 8, 11, C) -> FixedBilinear -> (T, 96, 132, C)
    encoder level l (l = 0..L-1): block of enc_convs units with base_filters * 2**l filters, then
        MaxPool (1, p_l, p_l). Default pools 2, 2, 3: 96x132 -> 48x66 -> 24x33 -> 8x11.
    bottleneck at 8x11 (the native GEFS grid) with base_filters * 2**L filters
    decoder: upsample (1, p_l, p_l), concatenate the encoder skip, block of dec_convs units
    head: Conv3D 1x1x1 -> (T, 96, 132, 1) scaled rain. No resizing after the learned layers.

    Artifact-control options (defaults reproduce the first unet3d_hr run):
      upsample  "transpose" | "nearest" | "bilinear"   how the decoder goes up a level (see _upsample)
      pad       "zero" | "reflect"   what the 3x3x3 convs see beyond the domain edge / window ends
      residual  False | True   True: rain = linear 1x1x1 map of the bilinear input (smooth by
                construction, learns the "bilinear forecast" part) + U-Net correction (head starts at
                zero, so training begins from the smooth linear field)
    """
    T, h, w, _ = input_shape
    H, W = output_hw
    import math
    f = math.prod(pool_factors)
    if H % f or W % f:
        raise ValueError(f"pool_factors {pool_factors} (product {f}) must divide the output grid {H}x{W}")
    if kt % 2 == 0 or ks % 2 == 0:
        raise ValueError("kt and ks must be odd so 'same' padding is symmetric")
    residual = residual in (True, "true", "True", 1)

    inp = keras.Input(shape=input_shape, name="x")
    x0 = FixedBilinear((H, W), (h, w), name="bilinear_to_target")(inp)
    x = x0

    skips = []
    for level, p in enumerate(pool_factors):
        x = _block(x, base_filters * 2 ** level, enc_convs, kt, ks, factorized, dropout, f"enc{level}", pad)
        skips.append(x)
        x = layers.MaxPooling3D(pool_size=(1, p, p), name=f"pool{level}")(x)

    x = _block(x, base_filters * 2 ** len(pool_factors), enc_convs, kt, ks, factorized, dropout, "bottleneck", pad)

    for level in reversed(range(len(pool_factors))):
        p = pool_factors[level]
        x = _upsample(x, base_filters * 2 ** level, p, ks, upsample, pad, f"up{level}")
        x = layers.Concatenate(name=f"skip{level}")([x, skips[level]])
        x = _block(x, base_filters * 2 ** level, dec_convs, kt, ks, factorized, 0.0, f"dec{level}", pad)

    if not residual:
        rain = layers.Conv3D(1, 1, name="rain")(x)                                # (T, H, W, 1)
    else:
        base = layers.Conv3D(1, 1, name="linear_base")(x0)                        # smooth: linear in the bilinear input
        corr = layers.Conv3D(1, 1, kernel_initializer="zeros", name="correction")(x)
        rain = layers.Add(name="rain")([base, corr])
    return keras.Model(inp, {"rain": rain}, name="unet3d_hr")
