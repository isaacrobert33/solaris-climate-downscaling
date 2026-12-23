"""Losses shared by all architectures (same definitions as the fixed model/train.py)."""
import numpy as np
import tensorflow as tf


def weighted_categorical_crossentropy(weights):
    """Cross-entropy where each pixel is weighted by the weight of its true class."""
    w = tf.constant(np.asarray(weights, dtype=np.float32))

    def wcce(y_true, y_pred):
        y_true = tf.cast(y_true, y_pred.dtype)
        ce = -tf.reduce_sum(y_true * tf.math.log(tf.clip_by_value(y_pred, 1e-7, 1.0)), axis=-1)
        return tf.reduce_mean(ce * tf.reduce_sum(y_true * w, axis=-1))
    return wcce


def _as_maps(t):
    """(B, H, W, 1) stays; (B, T, H, W, 1) -> (B*T, H, W, 1), so every step is scored as its own map."""
    if t.shape.rank == 5:
        return tf.reshape(t, tf.concat([[-1], tf.shape(t)[2:]], axis=0))
    return t


def fss_loss(mask_size=3, cutoff=0.5, c=10.0):
    """1 - Fractions Skill Score, soft-thresholded at `cutoff` (scaled units; 0.5 ~ 16 mm / 6 h)."""
    def loss(y_true, y_pred):
        y_true, y_pred = _as_maps(y_true), _as_maps(y_pred)
        o = tf.nn.avg_pool2d(tf.math.sigmoid(c * (y_true - cutoff)), mask_size, 1, "SAME")
        m = tf.nn.avg_pool2d(tf.math.sigmoid(c * (y_pred - cutoff)), mask_size, 1, "SAME")
        mse_n = tf.reduce_mean(tf.square(o - m))
        mse_ref = tf.reduce_mean(tf.square(o)) + tf.reduce_mean(tf.square(m))
        return mse_n / (mse_ref + 1e-7)
    return loss


def rain_loss(fss_weight=0.1, mask_size=3, cutoff=0.5, heavy_weight=0.0):
    """MAE (gets the amounts right) + fss_weight * FSS (gets heavy-rain areas right).
    heavy_weight > 0 weights each pixel's absolute error by 1 + heavy_weight * y_true (scaled, 0..1), so
    errors on heavy rain cost more; MAE's pull towards the median (a dry bias on skewed rain) weakens.
    The defaults reproduce the original loss exactly."""
    fss = fss_loss(mask_size, cutoff)

    def loss(y_true, y_pred):
        err = tf.abs(y_true - y_pred)
        if heavy_weight:
            err = err * (1.0 + heavy_weight * y_true)
        return tf.reduce_mean(err) + fss_weight * fss(y_true, y_pred)
    return loss
