"""
The repo's original multi-task generator (model/Network.py), registered here so it can be trained and
scored with exactly the same pipeline as the other architectures and serve as their reference.
"""
import os
import sys

import keras
from keras import layers

from . import register

_MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "model")


@register("srresnet_multitask", temporal=False, defaults={},
          description="Original Network.py generator: 2D SRResNet trunk + class head + x12 upsampling head")
def build(input_shape, output_hw, n_classes):
    sys.path.insert(0, _MODEL_DIR)
    from Network import Generator

    base = Generator(tuple(input_shape)).generator()
    inp = keras.Input(shape=input_shape, name="x")
    cls, rain = base(inp)
    if tuple(rain.shape[1:3]) != tuple(output_hw):
        raise ValueError(f"Network.py outputs {rain.shape[1:3]}, expected {output_hw}")
    return keras.Model(inp, {"class": layers.Identity(name="class")(cls),
                             "rain": layers.Identity(name="rain")(rain)}, name="srresnet_multitask")
