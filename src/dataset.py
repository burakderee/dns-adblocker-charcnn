import argparse
import io
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

from src.config import DATASET_PATH, RANDOM_SEED, RAW_DATA_DIR
from src.tokenizer import normalize_domain

DOMAIN_REGEX = re.compile(r"^(?:[a-z0-9](?:[a-z0-9-_]{0,61}[a-z0-9])?\.)+[a-z]{2,}$")

BLOCKLIST_SOURCES = {
    "stevenblack": {
        "url": "https://raw.githubusercontent.com/StevenBlack/hosts/master/hosts",
        "format": "hosts",
    },
    "peter_lowe": {
        "url": "https://pgl.yoyo.org/adservers/serverlist.php?hostformat=nohtml&showintro=0&mimetype=plaintext",
        "format": "plain",
    },
    "hagezi_light": {
        "url": "https://raw.githubusercontent.com/hagezi/dns-blocklists/main/domains/light.txt",
        "format": "plain",
    },
}

BENIGN_SOURCES = {
    "tranco_top1m": {
        "url": "https://tranco-list.eu/top-1m.csv.zip",
        "format": "tranco_zip",
    },
    "umbrella_top1m": {
        "url": "https://s3-us-west-1.amazonaws.com/umbrella-static/top-1m.csv.zip",
        "format": "tranco_zip",
    },
}


def is_valid_domain(domain: str) -> bool:
    if not domain or len(domain) < 4 or len(domain) > 120:
        return False
    if domain in {"localhost", "localhost.localdomain", "broadcasthost", "local"}:
        return False
    return bool(DOMAIN_REGEX.match(domain))


def extract_root_domain(domain: str) -> str:
    """Aynı ana sitenin alt alan adlarının eğitim ve teste karışmasını önlemek için kök domaini çıkarır."""
    parts = domain.split(".")
    if len(parts) >= 3 and parts[-2] in {"co", "com", "org", "net", "gov", "edu", "ac"} and len(parts[-1]) == 2:
        return ".".join(parts[-3:])
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return domain


def download_content(url: str, cache_path: Path, timeout: int = 30) -> bytes:
    if cache_path.exists() and cache_path.stat().st_size > 0:
        print(f"[CACHE] {cache_path.name} mevcut, önbellekten okunuyor.")
        return cache_path.read_bytes()

    print(f"[İNDİRİLİYOR] {url}")
    resp = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": "Mozilla/5.0 (DNS-AdBlocker-Research-Project)"},
    )
    resp.raise_for_status()
    cache_path.write_bytes(resp.content)
    print(f"[TAMAM] {cache_path.name} kaydedildi ({len(resp.content) / 1024:.1f} KB).")
    return resp.content


def parse_hosts_file(text: str) -> set[str]:
    domains: set[str] = set()
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2 and parts[0] in {"0.0.0.0", "127.0.0.1"}:
            d = normalize_domain(parts[1])
            if is_valid_domain(d):
                domains.add(d)
    return domains


def parse_plain_list(text: str) -> set[str]:
    domains: set[str] = set()
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("!"):
            continue
        d = normalize_domain(line)
        if is_valid_domain(d):
            domains.add(d)
    return domains


def parse_tranco_zip(raw_bytes: bytes, limit: int = 250_000) -> list[str]:
    domains: list[str] = []
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        csv_name = zf.namelist()[0]
        with zf.open(csv_name) as f:
            for line in io.TextIOWrapper(f, encoding="utf-8", errors="ignore"):
                parts = line.strip().split(",")
                if len(parts) >= 2:
                    d = normalize_domain(parts[1])
                    if is_valid_domain(d):
                        domains.append(d)
                        if len(domains) >= limit:
                            break
    return domains


def build_dataset(max_per_class: int = 40_000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    ad_domains: dict[str, str] = {}

    for name, info in BLOCKLIST_SOURCES.items():
        cache_file = RAW_DATA_DIR / f"{name}.txt"
        try:
            raw = download_content(info["url"], cache_file)
            text = raw.decode("utf-8", errors="ignore")
            parsed = parse_hosts_file(text) if info["format"] == "hosts" else parse_plain_list(text)
            for d in parsed:
                ad_domains.setdefault(d, name)
            print(f"  -> {name}: {len(parsed):,} geçerli reklam/izleyici domaini eklendi.")
        except Exception as exc:
            print(f"  [UYARI] {name} indirilemedi: {exc}")

    if not ad_domains:
        raise RuntimeError("Hiçbir engelleme listesi indirilemedi!")

    benign_domains: list[str] = []
    benign_source_used = "unknown"
    for name, info in BENIGN_SOURCES.items():
        cache_file = RAW_DATA_DIR / f"{name}.zip"
        try:
            raw = download_content(info["url"], cache_file)
            benign_domains = parse_tranco_zip(raw, limit=max_per_class * 4)
            benign_source_used = name
            print(f"  -> {name}: {len(benign_domains):,} geçerli temiz domain okundu.")
            break
        except Exception as exc:
            print(f"  [UYARI] {name} indirilemedi: {exc}")

    if not benign_domains:
        raise RuntimeError("Temiz domain listesi indirilemedi!")

    ad_set = set(ad_domains.keys())
    clean_benign = [d for d in dict.fromkeys(benign_domains) if d not in ad_set]

    n_samples = min(max_per_class, len(ad_domains), len(clean_benign))
    ad_df = pd.DataFrame(
        {"domain": list(ad_domains.keys()), "label": 1, "source": list(ad_domains.values())}
    ).sample(n=n_samples, random_state=seed)

    benign_df = pd.DataFrame(
        {"domain": clean_benign, "label": 0, "source": benign_source_used}
    ).sample(n=n_samples, random_state=seed)

    df = pd.concat([ad_df, benign_df], ignore_index=True)
    df["root_domain"] = df["domain"].map(extract_root_domain)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    df.to_csv(DATASET_PATH, index=False)
    print(f"\n[BAŞARILI] Dengeli veri seti kaydedildi: {DATASET_PATH}")
    print(f"  Toplam kayıt: {len(df):,} (Reklam/İzleyici: {(df['label'] == 1).sum():,}, Temiz: {(df['label'] == 0).sum():,})")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="DNS Reklam/İzleyici veri seti oluşturucu")
    parser.add_argument("--max-per-class", type=int, default=40_000)
    args = parser.parse_args()
    build_dataset(max_per_class=args.max_per_class)


if __name__ == "__main__":
    main()