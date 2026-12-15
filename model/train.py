"""
Train the multi-task generator (Network.py): head 1 classifies rain on the 8x11 grid, head 2 outputs the
96x132 downscaled rain map.

Usage (from the repo root):
    python model/train.py --epochs 30 --batch-size 64
    python model/train.py --device gpu --epochs 30 --batch-size 64

Writes to --out (default model/checkpoints/):
    gen_best.keras   model with the lowest total validation loss  -> evaluate this one with evaluate.py
    gen_last.keras   model after the final epoch
    losses.txt       per-epoch train and validation losses
"""
import argparse
import os

import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical
from tqdm import tqdm

from Network import Generator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PATH = os.path.join(ROOT, 'postprocessed_data') + os.sep

n_classes = 4
image_shape_lr = (8, 11, 13)  # coarse input: 8x11 grid, 13 channels
mask_size = 3                 # FSS neighbourhood (3x3 pixels)


def weighted_categorical_crossentropy(weights):
    """Cross-entropy where each pixel is weighted by the weight of its true class."""
    w = tf.constant(np.asarray(weights, dtype=np.float32))

    def wcce(y_true, y_pred):
        y_true = tf.cast(y_true, y_pred.dtype)
        ce = -tf.reduce_sum(y_true * tf.math.log(tf.clip_by_value(y_pred, 1e-7, 1.0)), axis=-1)
        return tf.reduce_mean(ce * tf.reduce_sum(y_true * w, axis=-1))
    return wcce


def make_FSS_loss(mask_size, cutoff=0.5, c=10.0):
    """
    1 - FSS (Roberts & Lean 2008), soft-thresholded so it is differentiable.
    cutoff is in scaled units: 0.5 ~ 16 mm / 6 h with the log10(x+1) + MinMax target scaling.

    Both MSE terms are means over the same elements (batch x pixels). The original version divided a
    sum over the whole batch by the pixel count of a single image, which shrank the loss by a factor
    of batch_size (64x) and left the downscaling head almost untrained.
    """
    def fss_loss(y_true, y_pred):
        o = tf.math.sigmoid(c * (y_true - cutoff))
        m = tf.math.sigmoid(c * (y_pred - cutoff))
        o = tf.nn.avg_pool2d(o, ksize=mask_size, strides=1, padding='SAME')
        m = tf.nn.avg_pool2d(m, ksize=mask_size, strides=1, padding='SAME')
        mse_n = tf.reduce_mean(tf.square(o - m))
        mse_ref = tf.reduce_mean(tf.square(o)) + tf.reduce_mean(tf.square(m))
        return mse_n / (mse_ref + tf.keras.backend.epsilon())
    return fss_loss


def make_rain_loss(mask_size, fss_weight):
    """
    MAE + weighted FSS. FSS alone only checks whether pixels are above the cutoff, so nothing
    constrained the rain *amounts*; the MAE term does.
    """
    fss = make_FSS_loss(mask_size)

    def rain_loss(y_true, y_pred):
        return tf.reduce_mean(tf.abs(y_true - y_pred)) + fss_weight * fss(y_true, y_pred)
    return rain_loss


def load_data():
    data = {}
    for split in ['train', 'val']:
        x = np.load(PATH + f'X_{split}_ensemble.npy')
        y_hr = np.load(PATH + f'y_hr_{split}.npy')
        y_class = np.load(PATH + f'y_class_{split}.npy')
        if not (len(x) == len(y_hr) == len(y_class)):
            raise ValueError(f'{split}: X, y_hr and y_class have different lengths')
        if y_hr.max() > 1.5 or x.min() < -0.5:
            raise ValueError(f'{split}: data is outside the expected ~[0, 1] range. Regenerate it by '
                             'running the downscaling and preprocessing notebooks top to bottom.')
        data[split] = (x, to_categorical(y_class, num_classes=n_classes), y_hr, y_class)
    return data


def select_device(requested):
    if requested == 'cpu':
        return '/CPU:0'
    gpus = tf.config.list_physical_devices('GPU')
    if requested == 'gpu' and not gpus:
        raise RuntimeError(
            'No TensorFlow GPU is available. On Apple silicon, install the compatible dependencies '
            'from model/requirements-metal.txt in a supported Python environment.'
        )
    if gpus:
        print('TensorFlow GPU(s):', ', '.join(gpu.name for gpu in gpus))
        return '/GPU:0'
    print('No TensorFlow GPU detected; training on CPU.')
    return '/CPU:0'


def train(epochs, batch_size, out_dir, fss_weight, class_loss_weight, seed, device_mode):
    os.makedirs(out_dir, exist_ok=True)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    device = select_device(device_mode)
    print(f'TensorFlow {tf.__version__}; selected device: {device}')
    data = load_data()
    x_train, y_train_class, y_train_hr, raw_class = data['train']
    x_val, y_val_class, y_val_hr, _ = data['val']

    # Inverse class frequency from the training labels. The old hard-coded [4, 19, 23, 56] did not
    # match this data (its real inverse frequencies are about [1.9, 4.4, 5.1, 20]).
    freq = np.bincount(raw_class.astype(int).ravel(), minlength=n_classes) / raw_class.size
    class_weights = 1.0 / freq
    print('class frequencies', np.round(freq, 3), '-> weights', np.round(class_weights, 2))

    with tf.device(device):
        generator = Generator(image_shape_lr).generator()
        generator.compile(loss=[weighted_categorical_crossentropy(class_weights),
                                make_rain_loss(mask_size, fss_weight)],
                          optimizer=Adam(learning_rate=0.0001, beta_1=0.9),
                          loss_weights=[class_loss_weight, 1.0])

    log_path = os.path.join(out_dir, 'losses.txt')
    open(log_path, 'w').close()

    best = np.inf
    batch_count = len(x_train) // batch_size
    for e in range(1, epochs + 1):
        print('-' * 15, 'Epoch %d' % e, '-' * 15)
        order = np.random.permutation(len(x_train))  # every sample seen once per epoch
        losses = []
        for b in tqdm(range(batch_count)):
            idx = np.sort(order[b * batch_size:(b + 1) * batch_size])
            with tf.device(device):
                out = generator.train_on_batch(x_train[idx], [y_train_class[idx], y_train_hr[idx]])
            losses.append(float(np.ravel(out)[0]))

        with tf.device(device):
            val = generator.evaluate(x_val, [y_val_class, y_val_hr], batch_size=batch_size, verbose=0,
                                     return_dict=True)
        line = f'epoch {e}: train_loss {np.mean(losses):.5f}; ' + ', '.join(f'val_{k} {v:.5f}' for k, v in val.items())
        print(line)
        with open(log_path, 'a') as f:
            f.write(line + '\n')

        if val['loss'] < best:
            best = val['loss']
            generator.save(os.path.join(out_dir, 'gen_best.keras'))
            print(f'  new best validation loss {best:.5f} -> saved gen_best.keras')
    generator.save(os.path.join(out_dir, 'gen_last.keras'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--out', default=os.path.join(ROOT, 'model', 'checkpoints'))
    ap.add_argument('--fss-weight', type=float, default=0.1, help='weight of the FSS term relative to MAE')
    ap.add_argument('--class-loss-weight', type=float, default=0.01, help='weight of the classification head')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--device', choices=['auto', 'gpu', 'cpu'], default='auto',
                    help='auto uses a visible TensorFlow GPU when available; gpu requires one')
    args = ap.parse_args()
    train(args.epochs, args.batch_size, args.out, args.fss_weight, args.class_loss_weight, args.seed, args.device)
