import numpy as np
from src.config import CHARS, MAX_DOMAIN_LEN, PAD_IDX, UNK_IDX

# Her karaktere 2'den başlayan bir numara ver (0=PAD, 1=UNK)
CHAR_TO_IDX = {ch: idx + 2 for idx, ch in enumerate(CHARS)}


def normalize_domain(domain: str) -> str:
    """Alan adını temizler: küçük harfe çevirir, URL verilmişse sadece domain'i alır."""
    if not isinstance(domain, str):
        return ""
    d = domain.strip().lower()
    if "://" in d:
        d = d.split("://", 1)[1]
    d = d.split("/", 1)[0].split("?", 1)[0].split(":", 1)[0]
    return d.strip(".")


def encode_domain(domain: str, max_len: int = MAX_DOMAIN_LEN) -> np.ndarray:
    """Tek bir alan adını 64 uzunluğunda sayı dizisine çevirir."""
    norm = normalize_domain(domain)
    arr = np.full(max_len, PAD_IDX, dtype=np.int32)
    for i, ch in enumerate(norm[:max_len]):
        arr[i] = CHAR_TO_IDX.get(ch, UNK_IDX)
    return arr


def encode_domains(domains: list[str], max_len: int = MAX_DOMAIN_LEN) -> np.ndarray:
    """Birden fazla alan adını topluca (N, 64) matrisine çevirir."""
    out = np.full((len(domains), max_len), PAD_IDX, dtype=np.int32)
    for row_idx, domain in enumerate(domains):
        norm = normalize_domain(domain)
        for col_idx, ch in enumerate(norm[:max_len]):
            out[row_idx, col_idx] = CHAR_TO_IDX.get(ch, UNK_IDX)
    return out