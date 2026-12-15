"""
Pick the TensorFlow device for train.py and evaluate.py, the same way model/train.py does.

    auto  use the first visible GPU (Apple silicon: Metal via tensorflow-metal), else the CPU  [default]
    gpu   require a GPU; fail with install instructions if TensorFlow sees none
    cpu   hide every GPU from TensorFlow, so nothing is placed on one

Call select_device() before building or loading a model: hiding GPUs only works before TensorFlow
initialises its devices. Ops without a GPU kernel still fall back to the CPU (soft placement).
"""
import tensorflow as tf

CHOICES = ("auto", "gpu", "cpu")
HELP = "auto uses a visible TensorFlow GPU when available; gpu requires one; cpu hides all GPUs"


def select_device(requested="auto"):
    """Returns the device string to use with tf.device(...), e.g. '/GPU:0' or '/CPU:0'."""
    gpus = tf.config.list_physical_devices("GPU")
    if requested == "cpu":
        if gpus:
            tf.config.set_visible_devices([], "GPU")
        device = "/CPU:0"
    elif gpus:
        print("TensorFlow GPU(s):", ", ".join(g.name for g in gpus))
        device = "/GPU:0"
    elif requested == "gpu":
        raise RuntimeError(
            "No TensorFlow GPU is available. On Apple silicon, use the environment built from "
            "model/requirements-metal.txt (Python 3.12, tensorflow 2.18 + tensorflow-metal)."
        )
    else:
        print("No TensorFlow GPU detected; running on CPU.")
        device = "/CPU:0"
    print(f"TensorFlow {tf.__version__}; selected device: {device}")
    return device
