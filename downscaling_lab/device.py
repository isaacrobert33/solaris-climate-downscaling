"""
Pick the TensorFlow device for train.py and evaluate.py, the same way model/train.py does.

    auto  2D architectures: the first visible GPU (Apple silicon: Metal via tensorflow-metal), else CPU.
          temporal (3D) architectures: CPU, see below.                                     [default]
    gpu   require a GPU; fail with install instructions if TensorFlow sees none
    cpu   hide every GPU from TensorFlow, so nothing is placed on one

Why 3D models stay on the CPU under auto (measured on Apple silicon, tensorflow 2.18 + tensorflow-metal
1.2.0, 256 training steps per epoch, batch 32):
    srresnet_multitask   GPU  8 s/epoch  vs CPU 23 s     2D: GPU ~3x faster
    unet2d_calendar      GPU  2 s        vs CPU  5 s
    unet3d_coarse        GPU  8 s        vs CPU  7 s     3D: GPU no faster, usually slower
    unet3d_hr            GPU 43 s        vs CPU 31 s
    unet3d_seq           GPU  8 s        vs CPU  6 s
    unet3d, unet3d_hr_calendar: training deadlocks on the GPU at batch 32 (GPU idle, never finishes)
Metal's Conv3D kernels are the bottleneck. Pass --device gpu to try the GPU anyway (e.g. on CUDA).

Call select_device() before building or loading a model: hiding GPUs only works before TensorFlow
initialises its devices. Ops without a GPU kernel still fall back to the CPU (soft placement).
"""
import tensorflow as tf

CHOICES = ("auto", "gpu", "cpu")
HELP = ("auto (default): GPU for 2D architectures when TensorFlow sees one, CPU for temporal/3D ones "
        "(Metal Conv3D is slower than the CPU and can hang); gpu: require a GPU; cpu: hide all GPUs")


def select_device(requested="auto", temporal=False):
    """Returns the device string to use with tf.device(...), e.g. '/GPU:0' or '/CPU:0'.
    temporal: the architecture uses 3D (time) convolutions; auto then keeps it on the CPU."""
    gpus = tf.config.list_physical_devices("GPU")
    if requested == "gpu" and not gpus:
        raise RuntimeError(
            "No TensorFlow GPU is available. On Apple silicon, use the environment built from "
            "model/requirements-metal.txt (Python 3.12, tensorflow 2.18 + tensorflow-metal)."
        )
    if gpus:
        print("TensorFlow GPU(s):", ", ".join(g.name for g in gpus))
    use_gpu = bool(gpus) and (requested == "gpu" or (requested == "auto" and not temporal))
    if gpus and not use_gpu:
        tf.config.set_visible_devices([], "GPU")
        if requested == "auto":
            print("Temporal (3D) architecture: running on the CPU, which is faster than Metal's Conv3D. "
                  "Pass --device gpu to override.")
    elif requested == "gpu" and temporal:
        print("Warning: 3D convolutions on Metal are slower than the CPU and some models deadlock at "
              "batch 32; lower --batch-size if training stalls.")
    elif not gpus:
        print("No TensorFlow GPU detected; running on CPU.")
    device = "/GPU:0" if use_gpu else "/CPU:0"
    print(f"TensorFlow {tf.__version__}; selected device: {device}")
    return device
