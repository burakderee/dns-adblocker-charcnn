import os
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf

from src.config import DEFAULT_THRESHOLD, TFLITE_FP32_PATH, TFLITE_QUANT_PATH
from src.tokenizer import encode_domain, normalize_domain


class DomainClassifier:
    """Alan adlarını reklam/izleyici (1) veya normal (0) olarak sınıflandıran hafif motor."""

    def __init__(
        self,
        model_path: Path | None = None,
        threshold: float = DEFAULT_THRESHOLD,
        cache_size: int = 10000,
    ) -> None:
        if model_path is None:
            model_path = TFLITE_FP32_PATH if TFLITE_FP32_PATH.exists() else TFLITE_QUANT_PATH
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Eğitilmiş model bulunamadı: {self.model_path}. Önce 'python -m src.train' çalıştırın."
            )

        self.threshold = float(threshold)
        self._lock = threading.Lock()
        self._interpreter = tf.lite.Interpreter(model_content=self.model_path.read_bytes())
        self._interpreter.allocate_tensors()
        self._input_idx = self._interpreter.get_input_details()[0]["index"]
        self._output_idx = self._interpreter.get_output_details()[0]["index"]

        @lru_cache(maxsize=cache_size)
        def _cached_prob(norm_domain: str) -> float:
            return self._infer_raw(norm_domain)

        self._cached_prob = _cached_prob

    def _infer_raw(self, norm_domain: str) -> float:
        vec = encode_domain(norm_domain).reshape(1, -1)
        with self._lock:
            self._interpreter.set_tensor(self._input_idx, vec)
            self._interpreter.invoke()
            return float(self._interpreter.get_tensor(self._output_idx)[0][0])

    def predict(self, domain: str, threshold: float | None = None, use_cache: bool = True) -> dict:
        thr = self.threshold if threshold is None else float(threshold)
        norm = normalize_domain(domain)

        t0 = time.perf_counter()
        if use_cache:
            hits_before = self._cached_prob.cache_info().hits
            prob = self._cached_prob(norm)
            cached = self._cached_prob.cache_info().hits > hits_before
        else:
            prob = self._infer_raw(norm)
            cached = False
        latency_ms = (time.perf_counter() - t0) * 1000.0

        is_ad = prob >= thr
        return {
            "domain": domain,
            "normalized": norm,
            "probability": round(prob, 4),
            "threshold": thr,
            "is_ad": is_ad,
            "label": "ENGELLE (Reklam/İzleyici)" if is_ad else "İZİN VER (Normal)",
            "latency_ms": round(latency_ms, 4),
            "cached": cached,
        }

    def predict_batch(self, domains: list[str], threshold: float | None = None) -> list[dict]:
        return [self.predict(d, threshold=threshold, use_cache=False) for d in domains]


def main() -> None:
    domains = sys.argv[1:] or [
        "google.com",
        "github.com",
        "wikipedia.org",
        "ads.doubleclick.net",
        "analytics.tiktok.com",
        "pixel-tracker-9942.adserve-net.com",
    ]
    clf = DomainClassifier()
    print(f"Model: {clf.model_path.name} ({clf.model_path.stat().st_size / 1024:.1f} KB)\n")
    for d in domains:
        res = clf.predict(d, use_cache=False)
        status = "BLOCK" if res["is_ad"] else "ALLOW"
        print(f"[{status:5s}] p={res['probability']:.4f} | {res['latency_ms']:.3f} ms | {d}")


if __name__ == "__main__":
    main()