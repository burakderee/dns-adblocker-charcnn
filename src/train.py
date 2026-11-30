import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupShuffleSplit

from src.config import (
    BATCH_SIZE,
    DATASET_PATH,
    DEFAULT_THRESHOLD,
    EPOCHS,
    KERAS_MODEL_PATH,
    METRICS_PATH,
    RANDOM_SEED,
    REPORTS_DIR,
    TFLITE_FP32_PATH,
    TFLITE_QUANT_PATH,
)
from src.model import build_char_cnn, export_to_tflite
from src.tokenizer import encode_domains


def set_seeds(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


def group_split_dataset(df: pd.DataFrame, seed: int = RANDOM_SEED):
    """Aynı root_domain altındaki alt alan adlarını tek grupta tutarak %70/%15/%15 böler."""
    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    train_idx, temp_idx = next(gss_outer.split(df, df["label"], groups=df["root_domain"]))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    temp_df = df.iloc[temp_idx].reset_index(drop=True)

    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed + 1)
    val_idx, test_idx = next(gss_inner.split(temp_df, temp_df["label"], groups=temp_df["root_domain"]))

    val_df = temp_df.iloc[val_idx].reset_index(drop=True)
    test_df = temp_df.iloc[test_idx].reset_index(drop=True)
    return train_df, val_df, test_df


def benchmark_tflite(tflite_path: Path, samples: np.ndarray, n_runs: int = 300) -> dict[str, float]:
    interpreter = tf.lite.Interpreter(model_content=tflite_path.read_bytes())
    interpreter.allocate_tensors()
    input_idx = interpreter.get_input_details()[0]["index"]
    output_idx = interpreter.get_output_details()[0]["index"]

    for i in range(min(20, len(samples))):
        interpreter.set_tensor(input_idx, samples[i : i + 1])
        interpreter.invoke()

    latencies_ms = []
    for i in range(min(n_runs, len(samples))):
        t0 = time.perf_counter()
        interpreter.set_tensor(input_idx, samples[i : i + 1])
        interpreter.invoke()
        _ = interpreter.get_tensor(output_idx)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    return {
        "mean_ms": round(float(arr.mean()), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "qps": round(float(1000.0 / arr.mean()), 1),
    }


def benchmark_keras(model: tf.keras.Model, samples: np.ndarray, n_runs: int = 100) -> dict[str, float]:
    for i in range(min(10, len(samples))):
        _ = model(samples[i : i + 1], training=False)

    latencies_ms = []
    for i in range(min(n_runs, len(samples))):
        t0 = time.perf_counter()
        _ = model(samples[i : i + 1], training=False)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies_ms)
    return {
        "mean_ms": round(float(arr.mean()), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "qps": round(float(1000.0 / arr.mean()), 1),
    }


def save_plots(history, y_test, y_prob, cm, sizes_kb, latencies) -> None:
    sns.set_theme(style="whitegrid")

    # 1) Eğitim Eğrileri
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    epochs_range = range(1, len(history["loss"]) + 1)
    axes[0].plot(epochs_range, history["loss"], marker="o", label="Eğitim Kaybı")
    axes[0].plot(epochs_range, history["val_loss"], marker="s", label="Doğrulama Kaybı")
    axes[0].set_title("Model Kaybı (Binary Cross-Entropy)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Kayıp (Loss)")
    axes[0].legend()

    axes[1].plot(epochs_range, history["auc"], marker="o", label="Eğitim AUC")
    axes[1].plot(epochs_range, history["val_auc"], marker="s", label="Doğrulama AUC")
    axes[1].set_title("ROC-AUC Gelişimi")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("AUC")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "training_curves.png", dpi=160)
    plt.close(fig)

    # 2) Karışıklık Matrisi
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    cm_pct = cm / cm.sum(axis=1, keepdims=True) * 100.0
    annot = np.array([[f"{cm[i, j]:,}\n({cm_pct[i, j]:.1f}%)" for j in range(2)] for i in range(2)])
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=False,
        xticklabels=["Tahmin: Normal (0)", "Tahmin: Reklam/İzleyici (1)"],
        yticklabels=["Gerçek: Normal (0)", "Gerçek: Reklam/İzleyici (1)"],
        ax=ax,
    )
    ax.set_title("Test Kümesi Karışıklık Matrisi (Görülmemiş Kök Alan Adları)")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # 3) ROC Eğrisi
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.plot(fpr, tpr, color="#2563eb", lw=2.2, label=f"Karakter-CNN (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1.2, label="Rastgele Sınıflandırıcı")
    ax.set_xlabel("Yanlış Pozitif Oranı (FPR)")
    ax.set_ylabel("Doğru Pozitif Oranı (TPR)")
    ax.set_title("ROC Eğrisi")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "roc_curve.png", dpi=160)
    plt.close(fig)

    # 4) Boyut ve Hız Kıyaslaması
    labels = ["Keras (.keras)", "TFLite FP32", "TFLite Quant"]
    size_vals = [sizes_kb["keras_kb"], sizes_kb["tflite_fp32_kb"], sizes_kb["tflite_quant_kb"]]
    lat_vals = [
        latencies["keras"]["mean_ms"],
        latencies["tflite_fp32"]["mean_ms"],
        latencies["tflite_quant"]["mean_ms"],
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    bars1 = axes[0].bar(labels, size_vals, color=["#64748b", "#2563eb", "#16a34a"])
    axes[0].set_title("Model Dosya Boyutu (KB)")
    axes[0].set_ylabel("KB")
    for b, v in zip(bars1, size_vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + max(size_vals) * 0.02, f"{v:.1f} KB", ha="center")

    bars2 = axes[1].bar(labels, lat_vals, color=["#64748b", "#2563eb", "#16a34a"])
    axes[1].set_title("Tek DNS Sorgusu Tahmin Süresi (ms)")
    axes[1].set_ylabel("Milisaniye")
    for b, v in zip(bars2, lat_vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + max(lat_vals) * 0.02, f"{v:.3f} ms", ha="center")

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "lightweight_benchmark.png", dpi=160)
    plt.close(fig)


def train(epochs: int = EPOCHS, batch_size: int = BATCH_SIZE) -> dict:
    set_seeds(RANDOM_SEED)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Veri seti bulunamadı: {DATASET_PATH}")

    print(f"[1/6] Veri seti yükleniyor: {DATASET_PATH}")
    df = pd.read_csv(DATASET_PATH).dropna(subset=["domain", "label", "root_domain"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)

    train_df, val_df, test_df = group_split_dataset(df, seed=RANDOM_SEED)
    print(f"      Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    print("[2/6] Alan adları 64 sayılık vektörlere dönüştürülüyor...")
    X_train = encode_domains(train_df["domain"].tolist())
    y_train = train_df["label"].to_numpy(dtype=np.float32)
    X_val = encode_domains(val_df["domain"].tolist())
    y_val = val_df["label"].to_numpy(dtype=np.float32)
    X_test = encode_domains(test_df["domain"].tolist())
    y_test = test_df["label"].to_numpy(dtype=np.int32)

    print("[3/6] Hafif Karakter-CNN modeli oluşturuluyor...")
    model = build_char_cnn()
    total_params = int(model.count_params())

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=4, restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1),
    ]

    print(f"[4/6] Eğitim başlıyor ({epochs} epoch)...")
    t_start = time.perf_counter()
    hist_obj = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs, batch_size=batch_size,
        callbacks=callbacks, verbose=1,
    )
    train_seconds = round(time.perf_counter() - t_start, 2)

    model.save(KERAS_MODEL_PATH)
    tflite_sizes = export_to_tflite(model, TFLITE_FP32_PATH, TFLITE_QUANT_PATH)
    sizes_kb = {"keras_kb": round(KERAS_MODEL_PATH.stat().st_size / 1024.0, 2), **tflite_sizes}

    print("[5/6] Görülmemiş test kümesinde değerlendirme ve hız testi yapılıyor...")
    y_prob = model.predict(X_test, batch_size=512, verbose=0).ravel()
    y_pred = (y_prob >= DEFAULT_THRESHOLD).astype(int)

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    fpr = fp / max(1, (fp + tn))

    threshold_analysis = []
    for thr in (0.30, 0.50, 0.70, 0.85):
        preds_t = (y_prob >= thr).astype(int)
        tn_t, fp_t, fn_t, tp_t = confusion_matrix(y_test, preds_t).ravel()
        threshold_analysis.append({
            "threshold": thr,
            "accuracy": round(float(accuracy_score(y_test, preds_t)), 4),
            "precision": round(float(precision_score(y_test, preds_t, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds_t, zero_division=0)), 4),
            "f1": round(float(f1_score(y_test, preds_t, zero_division=0)), 4),
            "fpr": round(float(fp_t / max(1, fp_t + tn_t)), 4),
        })

    latencies = {
        "keras": benchmark_keras(model, X_test, n_runs=100),
        "tflite_fp32": benchmark_tflite(TFLITE_FP32_PATH, X_test, n_runs=300),
        "tflite_quant": benchmark_tflite(TFLITE_QUANT_PATH, X_test, n_runs=300),
    }

    metrics = {
        "dataset": {
            "total_samples": int(len(df)),
            "train_samples": int(len(train_df)),
            "val_samples": int(len(val_df)),
            "test_samples": int(len(test_df)),
            "split_strategy": "GroupShuffleSplit(root_domain)",
        },
        "model": {
            "name": "LightweightCharCNN",
            "total_params": total_params,
            "train_seconds": train_seconds,
            "epochs_ran": len(hist_obj.history["loss"]),
            "sizes_kb": sizes_kb,
        },
        "test_metrics": {
            "threshold": DEFAULT_THRESHOLD,
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
            "fpr": round(float(fpr), 4),
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        },
        "threshold_analysis": threshold_analysis,
        "latency_benchmark": latencies,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[6/6] Rapor grafikleri oluşturuluyor...")
    save_plots(hist_obj.history, y_test, y_prob, cm, sizes_kb, latencies)

    print("\n================ EĞİTİM VE TEST ÖZETİ ================")
    print(f"Parametre Sayısı     : {total_params:,}")
    print(f"Model Boyutları      : Keras={sizes_kb['keras_kb']} KB | TFLite FP32={sizes_kb['tflite_fp32_kb']} KB | TFLite Quant={sizes_kb['tflite_quant_kb']} KB")
    tm = metrics["test_metrics"]
    print(f"Test Accuracy        : {tm['accuracy']:.4f} | F1: {tm['f1_score']:.4f} | ROC-AUC: {tm['roc_auc']:.4f}")
    print(f"Yanlış Pozitif (FPR) : {tm['fpr']:.4f}")
    print(f"TFLite FP32 Hız      : {latencies['tflite_fp32']['mean_ms']:.4f} ms/sorgu (~{latencies['tflite_fp32']['qps']:,.0f} sorgu/sn)")
    print("======================================================\n")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()