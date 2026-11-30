from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import (
    CONV_FILTERS,
    DENSE_UNITS,
    DROPOUT_RATE,
    EMBED_DIM,
    KERNEL_SIZES,
    LEARNING_RATE,
    MAX_DOMAIN_LEN,
    VOCAB_SIZE,
)


def build_char_cnn(
    vocab_size: int = VOCAB_SIZE,
    max_len: int = MAX_DOMAIN_LEN,
    embed_dim: int = EMBED_DIM,
    conv_filters: int = CONV_FILTERS,
    kernel_sizes: tuple[int, ...] = KERNEL_SIZES,
    dense_units: int = DENSE_UNITS,
    dropout_rate: float = DROPOUT_RATE,
    learning_rate: float = LEARNING_RATE,
) -> keras.Model:
    """Hafif, çok ölçekli Depthwise-Separable 1D Karakter-CNN oluşturur."""
    inputs = keras.Input(shape=(max_len,), dtype="int32", name="domain_chars")

    # 1) Her karakter numarasını 16 boyutlu öğrenilebilir vektöre çevir
    x = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim, name="char_embedding")(inputs)

    # 2) Aynı anda 3, 5 ve 7 karakterlik pencerelerle alan adını tara
    branches = []
    for k in kernel_sizes:
        conv = layers.SeparableConv1D(
            filters=conv_filters,
            kernel_size=k,
            padding="same",
            activation="relu",
            name=f"sep_conv_k{k}",
        )(x)
        pooled = layers.GlobalMaxPooling1D(name=f"global_max_pool_k{k}")(conv)
        branches.append(pooled)

    # 3) Üç daldan gelen özellikleri birleştir ve karar katmanına gönder
    merged = layers.Concatenate(name="concat_multiscale")(branches)
    merged = layers.Dropout(dropout_rate, name="dropout_1")(merged)

    hidden = layers.Dense(dense_units, activation="relu", name="fc_hidden")(merged)
    hidden = layers.Dropout(dropout_rate / 2.0, name="dropout_2")(hidden)

    # 4) Çıktı: 0 ile 1 arasında reklam/izleyici olasılığı
    outputs = layers.Dense(1, activation="sigmoid", name="ad_probability")(hidden)

    model = keras.Model(inputs=inputs, outputs=outputs, name="LightweightCharCNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )
    return model


def export_to_tflite(model: keras.Model, fp32_path: Path, quant_path: Path) -> dict[str, float]:
    """Modeli hafif TFLite (FP32 ve Quantized) formatlarına dönüştürür."""
    fp32_path.parent.mkdir(parents=True, exist_ok=True)
    quant_path.parent.mkdir(parents=True, exist_ok=True)

    converter_fp32 = tf.lite.TFLiteConverter.from_keras_model(model)
    fp32_path.write_bytes(converter_fp32.convert())

    converter_quant = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_quant.optimizations = [tf.lite.Optimize.DEFAULT]
    quant_path.write_bytes(converter_quant.convert())

    return {
        "tflite_fp32_kb": round(fp32_path.stat().st_size / 1024.0, 2),
        "tflite_quant_kb": round(quant_path.stat().st_size / 1024.0, 2),
    }