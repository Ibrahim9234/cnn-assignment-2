"""Part III: A0-A3 lightweight baseline family (64x64) and the separate A4 transfer branch."""
import tensorflow as tf
from tensorflow.keras import layers, Model, Input
from tensorflow.keras.applications import resnet50
from .models import basic_block, HE, NUM_CLASSES

SHAPE64 = (64, 64, 3)


def augmentation(name="augment"):
    """Label-preserving: horizontal flip, +-10% translation, +-10% contrast. Active only in training."""
    return tf.keras.Sequential([layers.RandomFlip("horizontal"),
                                layers.RandomTranslation(0.1, 0.1),
                                layers.RandomContrast(0.1)], name=name)


def _head(x):
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    return layers.Dense(NUM_CLASSES, dtype="float32", name="logits")(x)


def build_ablation(variant, input_shape=SHAPE64):
    """variant in {A0, A1, A2, A3P, A3R}. Each variant changes exactly one thing vs its reference:
    A0 base | A1 = A0 + BN | A2 = A1 + augmentation | A3P = A2 + deeper plain blocks | A3R = A3P + shortcuts."""
    inp = Input(input_shape, name="input")
    x = inp
    if variant in ("A2", "A3P", "A3R"):
        x = augmentation()(x)

    if variant in ("A0", "A1", "A2"):
        bn = variant != "A0"
        for i, f in enumerate((32, 64), start=1):
            x = layers.Conv2D(f, 3, padding="same", kernel_initializer=HE, name=f"conv{i}")(x)
            if bn:
                x = layers.BatchNormalization(name=f"bn{i}")(x)     # after conv, before ReLU
            x = layers.ReLU(name=f"relu{i}")(x)
            x = layers.MaxPool2D(2, name=f"pool{i}")(x)
    else:  # A3P / A3R: stem + 3 two-conv blocks (32, 64, 128). Only difference: Add shortcut.
        res = variant == "A3R"
        x = layers.Conv2D(32, 3, padding="same", use_bias=False, kernel_initializer=HE, name="stem_conv")(x)
        x = layers.BatchNormalization(name="stem_bn")(x)
        x = layers.ReLU(name="stem_relu")(x)
        for si, (f, s) in enumerate([(32, 1), (64, 2), (128, 2)], start=1):
            x = basic_block(x, f, s, name=f"s{si}", use_residual=res)
    return Model(inp, _head(x), name=f"Ablation_{variant}")


# ------------------------------------------------------------------ A4: ImageNet-pretrained ResNet50
def build_a4(weights="imagenet", input_shape=(96, 96, 3)):
    """Input arrives scaled to [0,1] (shared pipeline). We undo /255 and apply resnet50.preprocess_input,
    so the backbone sees exactly what it was pretrained on. Backbone is called with training=False
    so its BatchNorm layers stay in inference mode (also after unfreezing)."""
    inp = Input(input_shape, name="input")
    x = layers.Rescaling(255.0, dtype="float32", name="to_255")(inp)
    x = layers.Lambda(lambda t: resnet50.preprocess_input(t), dtype="float32", name="rn50_preprocess")(x)
    base = resnet50.ResNet50(include_top=False, weights=weights, input_shape=input_shape, name="resnet50")
    base.trainable = False                                     # A4-F: frozen
    x = base(x, training=False)
    return Model(inp, _head(x), name="A4_ResNet50")


def unfreeze_top(model, prefix="conv5_"):
    """A4-T: unfreeze the last ResNet50 stage (conv5_*), but keep every BatchNorm layer frozen."""
    base = model.get_layer("resnet50")
    base.trainable = True
    for l in base.layers:
        l.trainable = l.name.startswith(prefix) and not isinstance(l, layers.BatchNormalization)
    return model
