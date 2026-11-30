from pathlib import Path

# 1. Klasör ve dosya yolları
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOGS_DIR = PROJECT_ROOT / "logs"

for folder in (DATA_DIR, RAW_DATA_DIR, MODELS_DIR, REPORTS_DIR, LOGS_DIR):
    folder.mkdir(parents=True, exist_ok=True)

DATASET_PATH = DATA_DIR / "domains_dataset.csv"
KERAS_MODEL_PATH = MODELS_DIR / "char_cnn_adblocker.keras"
TFLITE_FP32_PATH = MODELS_DIR / "char_cnn_adblocker_fp32.tflite"
TFLITE_QUANT_PATH = MODELS_DIR / "char_cnn_adblocker_quant.tflite"
METRICS_PATH = MODELS_DIR / "metrics.json"
DNS_LOG_PATH = LOGS_DIR / "dns_queries.jsonl"

# 2. Karakter Tokenizer ayarları (a-z, 0-9, -, ., _)
CHARS = "abcdefghijklmnopqrstuvwxyz0123456789-._"
PAD_IDX = 0
UNK_IDX = 1
VOCAB_SIZE = len(CHARS) + 2  # 41 karakter
MAX_DOMAIN_LEN = 64

# 3. Hafif Karakter-CNN ayarları
EMBED_DIM = 16
CONV_FILTERS = 32
KERNEL_SIZES = (3, 5, 7)
DENSE_UNITS = 32
DROPOUT_RATE = 0.25

# 4. Eğitim ayarları
RANDOM_SEED = 42
BATCH_SIZE = 256
EPOCHS = 15
LEARNING_RATE = 1e-3
DEFAULT_THRESHOLD = 0.50

# 5. DNS Proxy ayarları
DNS_LISTEN_HOST = "127.0.0.1"
DNS_LISTEN_PORT = 15353
UPSTREAM_DNS_HOST = "1.1.1.1"
UPSTREAM_DNS_PORT = 53