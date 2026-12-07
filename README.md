# 🛡️ Ağ Seviyesinde Reklam/İzleyici Alan Adı Engelleyici (Hafif Karakter-CNN)

**Ağ ve Bilgi Güvenliği** dersi kapsamında geliştirilen; geleneksel sabit engelleme listelerine (blocklist) ek olarak, daha önce hiç görülmemiş reklam ve izleyici (tracker) alan adlarını karakter düzeyinde sınıflandırarak ağ seviyesinde engelleyen hafif (lightweight) derin öğrenme tabanlı DNS proxy projesi.

- **Ders:** Ağ ve Bilgi Güvenliği — Kastamonu Üniversitesi Mühendislik ve Mimarlık Fakültesi
- **Geliştirici:** Burak Dere

---

## 🎯 Projenin Amacı

Klasik DNS reklam engelleyiciler yalnızca bilinen alan adlarını içeren statik listelere güvenir. Bu projede, alan adlarının karakter dizilimindeki örüntüleri öğrenen **5.665 parametreli** çok-ölçekli bir **1D Depthwise-Separable Karakter-CNN** modeli eğitilmiş ve TFLite formatına dönüştürülerek **canlı bir UDP DNS Proxy** içine entegre edilmiştir.

---

## 🧠 Model Mimarisi ve Veri Seti

- **Veri Seti (`src/dataset.py`):**
  - **Reklam / İzleyici (40.000):** StevenBlack Unified Hosts + Peter Lowe Ad List
  - **Temiz Alan Adları (40.000):** Tranco Top 1M
  - **Toplam:** 80.000 dengeli alan adı
  - **Bölme Stratejisi:** Veri sızıntısını (data leakage) önlemek için `root_domain` bazlı `GroupShuffleSplit` (%70 Eğitim: `56.587`, %15 Doğrulama: `11.787`, %15 Test: `11.626`).
- **Karakter Tokenizer (`src/tokenizer.py`):**
  - 41 karakterlik RFC 1035 uyumlu alfabe (`0=PAD`, `1=UNK`, `a-z`, `0-9`, `-`, `.`, `_`) ve sabit `64` karakter vektör uzunluğu.
- **Hafif Karakter-CNN (`src/model.py`):**
  - `Embedding(41, 16)` → paralel `SeparableConv1D` (`kernel_size=3, 5, 7`, `32` filtre) → `GlobalMaxPooling1D` → `Concatenate` → `Dense(32)` + `Dropout(0.25)` → `Dense(1, sigmoid)`.
  - Toplam parametre sayısı: **5.665**.

---

## 📊 Test Performansı ve Hafiflik Kıyaslaması

Görülmemiş kök alan adları (unseen root domains) test seti (`11.626` örnek) ve varsayılan `0.50` eşik değeri sonuçları (`models/metrics.json`):

| Metrik | Değer |
| :--- | :---: |
| **Accuracy** | **%88.72** |
| **Precision** | **%95.76** |
| **Recall** | **%79.96** |
| **F1-Score** | **%87.15** |
| **ROC-AUC** | **0.9391** |
| **PR-AUC** | **0.9519** |
| **Yanlış Pozitif Oranı (FPR)** | **%3.25** |

### Boyut ve CPU Hız Kıyaslaması

| Model Formatı | Boyut | Ortalama Gecikme (CPU) | P95 Gecikme | İşlem Hacmi (QPS) |
| :--- | :---: | :---: | :---: | :---: |
| **Keras (`.keras`)** | 128.11 KB | 15.8791 ms | 19.4071 ms | 63.0 sorgu/sn |
| **TFLite FP32 (`.tflite`)** | **30.55 KB** | **0.0185 ms** | **0.0193 ms** | **54.003,5 sorgu/sn** |
| **TFLite Quantized (`.tflite`)** | **21.98 KB** | **0.0160 ms** | **0.0202 ms** | **62.307,9 sorgu/sn** |

### Eğitim ve Değerlendirme Grafikleri

`reports/` klasöründe üretilen görseller:
- `reports/training_curves.png` — Eğitim ve doğrulama kayıp/doğruluk eğrileri
- `reports/confusion_matrix.png` — Karmaşıklık matrisi (`TN: 5870`, `FP: 197`, `FN: 1114`, `TP: 4445`)
- `reports/roc_curve.png` — ROC ve Precision-Recall eğrileri
- `reports/lightweight_benchmark.png` — Keras vs. TFLite boyut ve gecikme kıyaslaması

---

## 📁 Proje Yapısı

```text
dns-adblocker/
├── app.py                     # Streamlit sunum ve canlı test arayüzü
├── data/
│   ├── raw/                   # Ham engelleme listeleri ve Tranco Top 1M
│   └── domains_dataset.csv    # İşlenmiş ve dengelenmiş 80.000 alan adı
├── logs/
│   └── dns_queries.jsonl      # Canlı DNS proxy sorgu kayıtları
├── models/
│   ├── char_cnn_adblocker.keras
│   ├── char_cnn_adblocker_fp32.tflite
│   ├── char_cnn_adblocker_quant.tflite
│   └── metrics.json           # Eğitim, eşik ve hız ölçüm sonuçları
├── reports/                   # Performans ve kıyaslama grafikleri (.png)
└── src/
    ├── config.py              # Yol, tokenizer, model ve DNS proxy ayarları
    ├── dataset.py             # Veri seti indirme, temizleme ve dengeleme
    ├── tokenizer.py           # RFC 1035 karakter kodlayıcı
    ├── model.py               # Hafif 1D Separable Karakter-CNN mimarisi
    ├── train.py               # Eğitim, TFLite dönüşümü ve grafik üretimi
    ├── inference.py           # Thread-safe TFLite + lru_cache tahmin motoru
    ├── dns_proxy.py           # Canlı UDP DNS sinkhole proxy (0.0.0.0)
    └── test_dns_client.py     # Canlı DNS proxy doğrulama istemcisi
```

---

## 🚀 Kurulum ve Çalıştırma

### 1. Veri Setini Hazırlama ve Modeli Eğitme
```bash
python -m src.dataset
python -m src.train
```

### 2. Canlı UDP DNS Proxy Sunucusunu Başlatma
Windows üzerinde UDP `5353` portu mDNS tarafından rezerve edildiği için varsayılan dinleme portu `15353` olarak ayarlanmıştır:
```bash
python -m src.dns_proxy --host 127.0.0.1 --port 15353 --threshold 0.50
```
- **Reklam / İzleyici tahmini:** `0.0.0.0` (DNS sinkhole) döndürülür.
- **Temiz alan adı tahmini:** Sorgu upstream DNS'e (`1.1.1.1:53`) yönlendirilir.

### 3. Canlı DNS İstemcisi ile Test Etme
Proxy çalışırken ikinci bir terminalden:
```bash
python -m src.test_dns_client
```

### 4. Streamlit Arayüzünü Başlatma
Tekli/toplu alan adı analizi, eşik değeri (`threshold`) simülasyonu, canlı DNS logları ve model grafiklerini görüntülemek için:
```bash
streamlit run app.py
```

---

## 🔍 Canlı Test Bulguları ve Mühendislik Değerlendirmesi

- **Türkçe Klasör Yolu Uyumluluğu:** Windows'ta Türkçe karakter içeren dosya yollarında TFLite C++ `model_path` hatası `tf.lite.Interpreter(model_content=path.read_bytes())` yaklaşımıyla çözülmüştür.
- **Gerçek Trafik Gözlemi (Hibrit Mimari Gereksinimi):** Sistem DNS'i `127.0.0.1` yapılarak gerçek tarayıcı trafiğinde test edildiğinde, `googlevideo.com` ve `googleapis.com` gibi uzun/tireli CDN alt alan adlarında yanlış pozitif (false positive) ve DNS cevap önbelleği eksikliği nedeniyle gecikme gözlemlenmiştir. Bu nedenle üretim sistemlerinde Karakter-CNN'in tek başına değil, **Allowlist (Beyaz Liste) + DNS Cevap Önbelleği + Karakter-CNN** şeklinde **hibrit bir mimari** ile konumlandırılması önerilir.