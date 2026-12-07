"""Manual Keras implementations of AlexNet, VGG16, Inception-v1 (GoogLeNet) and ResNet-18.

All models: input (96, 96, 3) scaled to [0, 1], 10-class *logits* head (float32).
Adapted for CIFAR-10 upsampled to 96x96; see the deviation table in the notebook.
"""
import tensorflow as tf
from tensorflow.keras import layers, Model, Input

NUM_CLASSES = 10
INPUT_SHAPE = (96, 96, 3)
HE = "he_normal"


def logits_head(x, name="logits"):
    # dtype float32 keeps logits stable under the mixed_float16 policy
    return layers.Dense(NUM_CLASSES, dtype="float32", name=name)(x)


# --------------------------------------------------------------------------- AlexNet
def build_alexnet(input_shape=INPUT_SHAPE):
    """5 conv stages (96,256,384,384,256), 11x11/s4 -> 5x5 -> 3x3 x3, overlapping 3x3/s2 pools
    after conv1, conv2, conv5, two 4096 FC + dropout. LRN and grouped convs are OMITTED."""
    inp = Input(input_shape, name="input")
    x = layers.Conv2D(96, 11, strides=4, padding="same", activation="relu",
                      kernel_initializer=HE, name="conv1")(inp)          # 24x24x96
    x = layers.MaxPool2D(3, strides=2, name="pool1")(x)                  # 11x11x96
    x = layers.Conv2D(256, 5, padding="same", activation="relu",
                      kernel_initializer=HE, name="conv2")(x)            # 11x11x256
    x = layers.MaxPool2D(3, strides=2, name="pool2")(x)                  # 5x5x256
    x = layers.Conv2D(384, 3, padding="same", activation="relu", kernel_initializer=HE, name="conv3")(x)
    x = layers.Conv2D(384, 3, padding="same", activation="relu", kernel_initializer=HE, name="conv4")(x)
    x = layers.Conv2D(256, 3, padding="same", activation="relu", kernel_initializer=HE, name="conv5")(x)
    x = layers.MaxPool2D(3, strides=2, name="pool5")(x)                  # 2x2x256
    x = layers.Flatten(name="flatten")(x)                                # 1024
    x = layers.Dense(4096, activation="relu", kernel_initializer=HE, name="fc6")(x)
    x = layers.Dropout(0.5, name="drop6")(x)
    x = layers.Dense(4096, activation="relu", kernel_initializer=HE, name="fc7")(x)
    x = layers.Dropout(0.5, name="drop7")(x)
    return Model(inp, logits_head(x), name="AlexNet")


# --------------------------------------------------------------------------- VGG16
def build_vgg16(input_shape=INPUT_SHAPE, head="fc"):
    """13 conv (2,2,3,3,3 x 64,128,256,512,512) + 3 dense. head='fc' (canonical) or 'gap'."""
    inp = Input(input_shape, name="input")
    x = inp
    cfg = [(2, 64), (2, 128), (3, 256), (3, 512), (3, 512)]
    for b, (n, f) in enumerate(cfg, start=1):
        for i in range(1, n + 1):
            x = layers.Conv2D(f, 3, padding="same", activation="relu",
                              kernel_initializer=HE, name=f"block{b}_conv{i}")(x)
        x = layers.MaxPool2D(2, strides=2, name=f"block{b}_pool")(x)     # 96->48->24->12->6->3
    if head == "fc":
        x = layers.Flatten(name="flatten")(x)                            # 3*3*512 = 4608
        x = layers.Dense(4096, activation="relu", kernel_initializer=HE, name="fc1")(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(4096, activation="relu", kernel_initializer=HE, name="fc2")(x)
        x = layers.Dropout(0.5)(x)
    else:
        x = layers.GlobalAveragePooling2D(name="gap")(x)
    return Model(inp, logits_head(x), name="VGG16" if head == "fc" else "VGG16_GAP")


# --------------------------------------------------------------------------- Inception-v1
# (1x1, 3x3-reduce, 3x3, 5x5-reduce, 5x5, pool-proj)  -- Szegedy et al. 2015, Table 1
INCEPTION_CFG = {
    "3a": (64, 96, 128, 16, 32, 32),   "3b": (128, 128, 192, 32, 96, 64),
    "4a": (192, 96, 208, 16, 48, 64),  "4b": (160, 112, 224, 24, 64, 64),
    "4c": (128, 128, 256, 24, 64, 64), "4d": (112, 144, 288, 32, 64, 64),
    "4e": (256, 160, 320, 32, 128, 128),
    "5a": (256, 160, 320, 32, 128, 128), "5b": (384, 192, 384, 48, 128, 128),
}


def inception_module(x, cfg, name):
    c1, r3, c3, r5, c5, pp = cfg
    conv = lambda f, k, nm, inp: layers.Conv2D(f, k, padding="same", activation="relu",
                                               kernel_initializer=HE, name=f"{name}_{nm}")(inp)
    b1 = conv(c1, 1, "1x1", x)
    b2 = conv(c3, 3, "3x3", conv(r3, 1, "3x3_reduce", x))
    b3 = conv(c5, 5, "5x5", conv(r5, 1, "5x5_reduce", x))
    b4 = conv(pp, 1, "pool_proj", layers.MaxPool2D(3, strides=1, padding="same", name=f"{name}_pool")(x))
    assert b1.shape[1:3] == b2.shape[1:3] == b3.shape[1:3] == b4.shape[1:3]
    return layers.Concatenate(name=f"{name}_concat")([b1, b2, b3, b4])


def build_inception_v1(input_shape=INPUT_SHAPE):
    """Stem + 9 inception modules. Aux classifiers described, NOT trained. LRN omitted."""
    inp = Input(input_shape, name="input")
    x = layers.Conv2D(64, 7, strides=2, padding="same", activation="relu", kernel_initializer=HE, name="stem_conv7")(inp)  # 48
    x = layers.MaxPool2D(3, strides=2, padding="same", name="stem_pool1")(x)                                               # 24
    x = layers.Conv2D(64, 1, padding="same", activation="relu", kernel_initializer=HE, name="stem_conv1")(x)
    x = layers.Conv2D(192, 3, padding="same", activation="relu", kernel_initializer=HE, name="stem_conv3")(x)
    x = layers.MaxPool2D(3, strides=2, padding="same", name="stem_pool2")(x)                                               # 12
    for k in ("3a", "3b"):
        x = inception_module(x, INCEPTION_CFG[k], f"inc{k}")
    x = layers.MaxPool2D(3, strides=2, padding="same", name="pool3")(x)                                                    # 6
    for k in ("4a", "4b", "4c", "4d", "4e"):
        x = inception_module(x, INCEPTION_CFG[k], f"inc{k}")
    x = layers.MaxPool2D(3, strides=2, padding="same", name="pool4")(x)                                                    # 3
    for k in ("5a", "5b"):
        x = inception_module(x, INCEPTION_CFG[k], f"inc{k}")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.4, name="dropout")(x)
    return Model(inp, logits_head(x), name="InceptionV1")


# --------------------------------------------------------------------------- ResNet-18
def basic_block(x, filters, stride, name, use_residual=True):
    """Two 3x3 convs (BN after each); identity or 1x1-projection shortcut when shape changes.
    use_residual=False gives the matched *plain* block (used by A3-P vs A3-R)."""
    in_ch = x.shape[-1]
    y = layers.Conv2D(filters, 3, strides=stride, padding="same", use_bias=False,
                      kernel_initializer=HE, name=f"{name}_conv1")(x)
    y = layers.BatchNormalization(name=f"{name}_bn1")(y)
    y = layers.ReLU(name=f"{name}_relu1")(y)
    y = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                      kernel_initializer=HE, name=f"{name}_conv2")(y)
    y = layers.BatchNormalization(name=f"{name}_bn2")(y)
    if not use_residual:
        return layers.ReLU(name=f"{name}_out")(y)
    if stride != 1 or in_ch != filters:
        s = layers.Conv2D(filters, 1, strides=stride, use_bias=False,
                          kernel_initializer=HE, name=f"{name}_proj")(x)
        s = layers.BatchNormalization(name=f"{name}_proj_bn")(s)
    else:
        s = x
    assert s.shape[1:] == y.shape[1:], f"{name}: Add shapes differ {s.shape} vs {y.shape}"
    y = layers.Add(name=f"{name}_add")([y, s])
    return layers.ReLU(name=f"{name}_out")(y)


def build_resnet18(input_shape=INPUT_SHAPE):
    inp = Input(input_shape, name="input")
    x = layers.Conv2D(64, 7, strides=2, padding="same", use_bias=False, kernel_initializer=HE, name="stem_conv")(inp)  # 48
    x = layers.BatchNormalization(name="stem_bn")(x)
    x = layers.ReLU(name="stem_relu")(x)
    x = layers.MaxPool2D(3, strides=2, padding="same", name="stem_pool")(x)                                            # 24
    for si, (f, stride) in enumerate([(64, 1), (128, 2), (256, 2), (512, 2)], start=1):  # 24,12,6,3
        for bi in range(2):
            x = basic_block(x, f, stride if bi == 0 else 1, name=f"s{si}b{bi+1}")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    return Model(inp, logits_head(x), name="ResNet18")


BUILDERS = {"AlexNet": build_alexnet, "VGG16": build_vgg16,
            "InceptionV1": build_inception_v1, "ResNet18": build_resnet18}
