import random
import socket
import struct
import sys
import time

from src.config import DNS_LISTEN_HOST, DNS_LISTEN_PORT


def build_dns_query(domain: str, qtype: int = 1) -> bytes:
    """RFC 1035 uyumlu gerçek bir UDP DNS (A kaydı) sorgu paketi oluşturur."""
    txid = random.randint(0, 65535)
    header = struct.pack(">HHHHHH", txid, 0x0100, 1, 0, 0, 0)
    qname = b"".join(
        bytes([len(lbl)]) + lbl.encode("ascii") for lbl in domain.strip(".").split(".") if lbl
    ) + b"\x00"
    question = qname + struct.pack(">HH", qtype, 1)
    return header + question


def parse_ipv4_answers(response: bytes) -> list[str]:
    """DNS cevabındaki IPv4 (A) kayıtlarını okur."""
    if len(response) < 12:
        return []
    ancount = struct.unpack(">H", response[6:8])[0]
    offset = 12

    # Soru bölümünü atla
    while offset < len(response) and response[offset] != 0:
        offset += response[offset] + 1
    offset += 5  # 0x00 + QTYPE(2) + QCLASS(2)

    ips = []
    for _ in range(ancount):
        if offset >= len(response):
            break
        if (response[offset] & 0xC0) == 0xC0:
            offset += 2
        else:
            while offset < len(response) and response[offset] != 0:
                offset += response[offset] + 1
            offset += 1

        if offset + 10 > len(response):
            break
        rtype, _, _, rdlength = struct.unpack(">HHIH", response[offset : offset + 10])
        offset += 10
        if rtype == 1 and rdlength == 4 and offset + 4 <= len(response):
            ips.append(socket.inet_ntoa(response[offset : offset + 4]))
        offset += rdlength
    return ips


def query_dns(domain: str, host: str = DNS_LISTEN_HOST, port: int = DNS_LISTEN_PORT) -> tuple[list[str], float]:
    packet = build_dns_query(domain)
    t0 = time.perf_counter()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.settimeout(3.0)
        sock.sendto(packet, (host, port))
        resp, _ = sock.recvfrom(4096)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return parse_ipv4_answers(resp), elapsed_ms


def main() -> None:
    domains = sys.argv[1:] or [
        "google.com",
        "github.com",
        "wikipedia.org",
        "ads.doubleclick.net",
        "analytics.tiktok.com",
        "ads.popcash.net",
        "pixel-tracker-9942.adserve-net.com",
    ]
    print(f"Canlı DNS Testi -> {DNS_LISTEN_HOST}:{DNS_LISTEN_PORT}\n")
    for d in domains:
        try:
            ips, ms = query_dns(d)
            if "0.0.0.0" in ips:
                status = "ENGELLENDİ (0.0.0.0)"
            elif ips:
                status = f"İZİN VERİLDİ -> {ips[0]}"
            else:
                status = "YANIT BOŞ"
            print(f"{d:38s} | {status:30s} | {ms:6.2f} ms")
        except Exception as exc:
            print(f"{d:38s} | HATA: {exc}")


if __name__ == "__main__":
    main()