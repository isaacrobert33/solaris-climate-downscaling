"""
Simple CNN with a dense output layer (DeepESD / CNN10 style): no U-Net, no interpolation of the input.

The convolutions work on the native GEFS grid. A fully connected layer then predicts every point of the
96x132 target grid directly, with one output neuron (its own weight vector) per fine grid point:

    x (8, 11, 13)                                   native coarse grid, no Resizing
    for f in filters:  Conv2D f, ks x ks, 'same', ReLU   -> (8, 11, filters[-1])
    Flatten                                         (8 * 11 * filters[-1],)       880 with the defaults
    [Dropout]                                       dropout > 0
    [Dense bottleneck, ReLU]                        bottleneck > 0: low-rank head, far fewer parameters
    Dense 96*132, linear                            one output per target grid point
    Reshape -> rain (96, 132, 1)

All 12,672 points are predicted in one pass. They are not looped over, and the output weights are not
shared between points. So the model learns local effects (orography, coast) point by point. The cost is
that it only works for this exact target grid and domain, and its output is not translation-equivariant.

Defaults follow Baño-Medina et al. (2020, GMD 13, 2109-2124) and DeepESD (Baño-Medina et al. 2022, GMD 15,
6747-6758): 50-25-10 filters, 3x3 kernels, no BatchNorm. That gives about 11.2 M parameters, almost all in
the output layer. --hp bottleneck=256 brings it to about 3.5 M. DeepESD fits precipitation with a
Bernoulli-gamma loss. Here the shared MAE + FSS rain loss is kept, so the scores compare fairly with
the other architectures.
"""

import keras
from keras import layers

from . import register


@register("cnn_dense", temporal=False,
          defaults=dict(filters=[50, 25, 10], ks=3, dropout=0.0, bottleneck=0),
          description="Simple CNN on the native 8x11 grid + dense layer with one output per 96x132 grid "
                      "point (DeepESD-style, no interpolation)")
def build(input_shape, output_hw, n_classes, filters, ks, dropout, bottleneck):
    H, W = output_hw
    inp = keras.Input(shape=input_shape, name="x")
    x = inp
    for i, f in enumerate(filters, start=1):
        x = layers.Conv2D(int(f), int(ks), padding="same", activation="relu", name=f"conv{i}")(x)
    x = layers.Flatten(name="flatten")(x)
    if dropout:
        x = layers.Dropout(float(dropout), name="dropout")(x)
    if bottleneck:
        x = layers.Dense(int(bottleneck), activation="relu", name="bottleneck")(x)
    x = layers.Dense(H * W, name="points")(x)                      # one neuron per target grid point
    rain = layers.Reshape((H, W, 1), name="rain")(x)
    return keras.Model(inp, {"rain": rain}, name="cnn_dense")
