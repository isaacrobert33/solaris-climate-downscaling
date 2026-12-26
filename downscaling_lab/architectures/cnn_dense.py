"""
Simple CNN with no U-Net and no interpolation of the input. Convolutions shrink the native grid into
features, a fully connected network processes the window of steps as a time series, and a dense layer
predicts every 96x132 target grid point:

    x (T, 8, 11, 13)                     T consecutive 6-hourly GEFS steps (default 5: t-12h .. t+12h)
    1. spatial feature extraction, per stage: n_convs x [Conv3D kt x ks x ks -> BN -> ReLU],
       then MaxPool (1, 2, 2), except after the last stage
         filters [32, 64, 128]:  (T, 8, 11, 32) -> (T, 4, 6, 64) -> (T, 2, 3, 128)
       space shrinks and channels grow, so each feature summarises a wide area before flattening
    2. flatten each step, keeping time   (T, 2*3*128) = (T, 768)
    3. temporal processing: Flatten the time series -> Dense hidden[0] ReLU -> Dropout -> Dense hidden[1]
       ReLU ...   a fully connected network over all steps -> (hidden[-1],) = 256
    4. per-point prediction: Dense 96*132, linear. Output neuron p is the prediction at grid point p,
       w_p . z + b_p, with its own weights -> Reshape -> rain (96, 132, 1) for the centre step

Step 4 is the "loop over every target grid point": the same summary z is read out at each of the
12,672 points by that point's own weights. It is written as one Dense layer, so all points are computed
in a single pass. The output weights are not shared, so the model learns local effects (orography,
coast) point by point. It works only for this target grid and domain, and its output is not
translation-equivariant.

kt=1 (default) keeps step 1 purely spatial, so time is mixed only by the fully connected network in
step 3. kt=3 also mixes neighbouring steps in the convolutions.

The per-point dense head follows DeepESD (Baño-Medina et al. 2020, GMD 13, 2109-2124; 2022, GMD 15,
6747-6758). The convolutions here shrink the grid before flattening, and the input is a window of steps
rather than one. It is trained with the shared MAE + FSS rain loss, not DeepESD's Bernoulli-gamma loss.
"""
import keras
from keras import layers

from . import register


@register("cnn_dense", temporal=True,
          defaults=dict(time_window=5, filters=[32, 64, 128], n_convs=2, kt=1, ks=3, hidden=[512, 256],
                        dropout=0.2),
          description="Non-U-Net CNN: convs shrink the native 8x11 grid -> flatten per step (time kept) -> "
                      "fully connected net over the time series -> one dense output per 96x132 grid point")
def build(input_shape, output_hw, n_classes, time_window, filters, n_convs, kt, ks, hidden, dropout):
    T, h, w, _ = input_shape
    H, W = output_hw
    if int(kt) % 2 == 0 or int(ks) % 2 == 0:
        raise ValueError("kt and ks must be odd")
    hidden = [int(u) for u in (hidden if isinstance(hidden, (list, tuple)) else [hidden])]

    inp = keras.Input(shape=input_shape, name="x")
    x = inp
    # 1. spatial feature extraction: space shrinks, channels grow
    for s, f in enumerate(filters):
        for i in range(1, int(n_convs) + 1):
            x = layers.Conv3D(int(f), (int(kt), int(ks), int(ks)), padding="same", use_bias=False,
                              name=f"stage{s}_conv{i}")(x)
            x = layers.BatchNormalization(name=f"stage{s}_conv{i}_bn")(x)
            x = layers.ReLU(name=f"stage{s}_conv{i}_relu")(x)
        if s < len(filters) - 1:
            x = layers.MaxPooling3D((1, 2, 2), padding="same", name=f"stage{s}_pool")(x)

    # 2. flatten each step, keeping the time axis
    x = layers.Reshape((T, x.shape[2] * x.shape[3] * x.shape[4]), name="flatten_per_step")(x)

    # 3. fully connected network over the whole time series
    x = layers.Flatten(name="flatten_time_series")(x)
    for j, units in enumerate(hidden):
        x = layers.Dense(units, activation="relu", name=f"temporal_fc{j}")(x)
        if dropout:
            x = layers.Dropout(float(dropout), name=f"temporal_fc{j}_drop")(x)

    # 4. one output neuron per target grid point
    x = layers.Dense(H * W, name="points")(x)
    rain = layers.Reshape((H, W, 1), name="rain")(x)
    return keras.Model(inp, {"rain": rain}, name="cnn_dense")
