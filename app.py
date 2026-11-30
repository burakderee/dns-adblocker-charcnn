import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import (
    DEFAULT_THRESHOLD,
    DNS_LISTEN_HOST,
    DNS_LISTEN_PORT,
    DNS_LOG_PATH,
    METRICS_PATH,
    REPORTS_DIR,
)
from src.inference import DomainClassifier
from src.test_dns_client import query_dns

st.set_page_config(
    page_title="Char-CNN DNS Reklam/İzleyici Engelleyici",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_classifier() -> DomainClassifier:
    return DomainClassifier()


def load_metrics() -> dict | None:
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return None


def load_dns_logs(limit: int = 100) -> pd.DataFrame:
    if not DNS_LOG_PATH.exists():
        return pd.DataFrame()
    lines = DNS_LOG_PATH.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines[-limit:] if line.strip()]
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).iloc[::-1].reset_index(drop=True)


st.title("🛡️ Ağ Seviyesinde Reklam/İzleyici Engelleyici — Hafif Karakter-CNN")
st.caption("DNS katmanında çalışan, 30 KB boyutunda TFLite Karakter-CNN tabanlı canlı alan adı sınıflandırıcısı")

clf = load_classifier()
metrics = load_metrics()

# Yan Menü (Ayarlar ve Model Özeti)
with st.sidebar:
    st.header("⚙️ Karar Ayarları")
    threshold = st.slider(
        "Engelleme Eşiği (Threshold)",
        min_value=0.10,
        max_value=0.95,
        value=float(DEFAULT_THRESHOLD),
        step=0.05,
        help="Eşik yükseldikçe normal siteleri yanlış engelleme (FPR) azalır.",
    )
    st.divider()
    if metrics:
        st.subheader("📊 Model Özeti")
        st.metric("Parametre Sayısı", f"{metrics['model']['total_params']:,}")
        st.metric("TFLite FP32 Boyut", f"{metrics['model']['sizes_kb']['tflite_fp32_kb']} KB")
        st.metric("Test ROC-AUC", f"{metrics['test_metrics']['roc_auc']:.4f}")
        st.metric("TFLite Hız", f"{metrics['latency_benchmark']['tflite_fp32']['mean_ms']:.4f} ms")

tab1, tab2, tab3 = st.tabs(["🔍 Canlı Alan Adı Testi", "📡 Canlı DNS Proxy Logları", "📈 Model Performansı & Grafikler"])

# --- SEKME 1: CANLI TEST ---
with tab1:
    st.subheader("Tekli Alan Adı Testi")
    col_in, col_btn = st.columns([4, 1])
    with col_in:
        domain_input = st.text_input(
            "Test edilecek alan adı veya URL:",
            value="pixel-tracker-9942.adserve-net.com",
            placeholder="Örn: ads.doubleclick.net veya google.com",
        )
    with col_btn:
        st.write("")
        st.write("")
        test_clicked = st.button("Sınıflandır", type="primary", use_container_width=True)

    if domain_input.strip() and (test_clicked or domain_input):
        res = clf.predict(domain_input.strip(), threshold=threshold, use_cache=False)
        c1, c2, c3 = st.columns(3)
        if res["is_ad"]:
            c1.error(f"🚫 {res['label']}")
        else:
            c1.success(f"✅ {res['label']}")
        c2.metric("Reklam/İzleyici Olasılığı", f"%{res['probability'] * 100:.2f}")
        c3.metric("Tahmin Süresi", f"{res['latency_ms']:.3f} ms")
        st.progress(min(max(res["probability"], 0.0), 1.0))

        if st.button(f"📡 Canlı DNS Proxy'ye Sor ({DNS_LISTEN_HOST}:{DNS_LISTEN_PORT})"):
            try:
                ips, ms = query_dns(res["normalized"])
                if "0.0.0.0" in ips:
                    st.error(f"DNS Sinkhole Devrede -> Dönen IP: 0.0.0.0 ({ms:.2f} ms)")
                elif ips:
                    st.success(f"DNS İzin Verdi -> Gerçek IP: {', '.join(ips)} ({ms:.2f} ms)")
                else:
                    st.warning(f"DNS yanıtında IPv4 kaydı yok ({ms:.2f} ms)")
            except Exception as exc:
                st.warning(f"DNS Proxy çalışmıyor olabilir ('python -m src.dns_proxy' ile başlatın): {exc}")

    st.divider()
    st.subheader("Toplu Alan Adı Testi")
    default_batch = "\n".join([
        "google.com",
        "github.com",
        "wikipedia.org",
        "ads.doubleclick.net",
        "analytics.tiktok.com",
        "ads.popcash.net",
        "pixel-tracker-9942.adserve-net.com",
    ])
    batch_text = st.text_area("Her satıra bir alan adı yazın:", value=default_batch, height=170)
    if st.button("Toplu Test Et"):
        domains = [line.strip() for line in batch_text.splitlines() if line.strip()]
        rows = clf.predict_batch(domains, threshold=threshold)
        df_res = pd.DataFrame(rows)[["domain", "label", "probability", "latency_ms"]]
        df_res.columns = ["Alan Adı", "Karar", "Olasılık", "Süre (ms)"]
        st.dataframe(df_res, use_container_width=True, hide_index=True)

# --- SEKME 2: CANLI DNS LOGLARI ---
with tab2:
    st.subheader("Canlı DNS Proxy Trafiği")
    if st.button("🔄 Logları Yenile"):
        st.rerun()

    df_logs = load_dns_logs(limit=200)
    if df_logs.empty:
        st.info("Henüz DNS logu yok. Bir terminalde `python -m src.dns_proxy`, diğerinde `python -m src.test_dns_client` çalıştırın.")
    else:
        total = len(df_logs)
        blocked = int((df_logs["action"] == "BLOCKED").sum())
        allowed = total - blocked
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Toplam Sorgu", total)
        m2.metric("Engellenen (0.0.0.0)", blocked)
        m3.metric("İzin Verilen", allowed)
        m4.metric("Engelleme Oranı", f"%{(blocked / total) * 100:.1f}")
        st.dataframe(df_logs, use_container_width=True, hide_index=True)

# --- SEKME 3: MODEL PERFORMANSI VE GRAFİKLER ---
with tab3:
    if not metrics:
        st.warning("Metrik dosyası bulunamadı. Önce `python -m src.train` çalıştırın.")
    else:
        tm = metrics["test_metrics"]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Accuracy", f"%{tm['accuracy'] * 100:.2f}")
        k2.metric("Precision", f"%{tm['precision'] * 100:.2f}")
        k3.metric("Recall", f"%{tm['recall'] * 100:.2f}")
        k4.metric("ROC-AUC", f"{tm['roc_auc']:.4f}")
        k5.metric("FPR (Yanlış Engel)", f"%{tm['fpr'] * 100:.2f}")

        st.subheader("Eşik (Threshold) Analizi — Yanlış Pozitif Dengesi")
        st.dataframe(pd.DataFrame(metrics["threshold_analysis"]), use_container_width=True, hide_index=True)

        st.subheader("Rapor Grafikleri")
        plots = [
            ("Eğitim Eğrileri", REPORTS_DIR / "training_curves.png"),
            ("Karışıklık Matrisi", REPORTS_DIR / "confusion_matrix.png"),
            ("ROC Eğrisi", REPORTS_DIR / "roc_curve.png"),
            ("Hafiflik ve Hız Kıyaslaması", REPORTS_DIR / "lightweight_benchmark.png"),
        ]
        c_left, c_right = st.columns(2)
        for idx, (title, path) in enumerate(plots):
            target = c_left if idx % 2 == 0 else c_right
            if path.exists():
                target.image(str(path), caption=title, use_container_width=True)