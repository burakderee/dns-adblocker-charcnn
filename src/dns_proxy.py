import argparse
import json
import socket
import struct
import threading
from datetime import datetime, timezone

from src.config import (
    DEFAULT_THRESHOLD,
    DNS_LISTEN_HOST,
    DNS_LISTEN_PORT,
    DNS_LOG_PATH,
    UPSTREAM_DNS_HOST,
    UPSTREAM_DNS_PORT,
)
from src.inference import DomainClassifier

QTYPE_NAMES = {1: "A", 28: "AAAA", 5: "CNAME", 15: "MX", 16: "TXT", 65: "HTTPS"}


def parse_dns_question(data: bytes) -> tuple[str, int, int, int]:
    """Ham RFC 1035 DNS sorgu paketinden (domain, qtype, qclass, question_end) çıkarır."""
    if len(data) < 12:
        raise ValueError("Geçersiz DNS paketi (12 bayttan kısa).")

    offset = 12
    labels = []
    while offset < len(data):
        length = data[offset]
        if length == 0:
            offset += 1
            break
        offset += 1
        labels.append(data[offset : offset + length].decode("ascii", errors="ignore"))
        offset += length

    if offset + 4 > len(data):
        raise ValueError("Eksik DNS soru bölümü.")

    qtype, qclass = struct.unpack(">HH", data[offset : offset + 4])
    return ".".join(labels).lower(), qtype, qclass, offset + 4


def build_sinkhole_response(request: bytes, qtype: int, question_end: int) -> bytes:
    """Engellenen alan adı için DNS Sinkhole cevabı (IPv4: 0.0.0.0, IPv6: ::) üretir."""
    txid = struct.unpack(">H", request[:2])[0]
    question = request[12:question_end]

    if qtype == 1:  # A (IPv4)
        header = struct.pack(">HHHHHH", txid, 0x8180, 1, 1, 0, 0)
        answer = b"\xc0\x0c" + struct.pack(">HHIH", 1, 1, 60, 4) + b"\x00\x00\x00\x00"
        return header + question + answer

    if qtype == 28:  # AAAA (IPv6)
        header = struct.pack(">HHHHHH", txid, 0x8180, 1, 1, 0, 0)
        answer = b"\xc0\x0c" + struct.pack(">HHIH", 28, 1, 60, 16) + (b"\x00" * 16)
        return header + question + answer

    # Diğer kayıt tipleri için NXDOMAIN
    header = struct.pack(">HHHHHH", txid, 0x8183, 1, 0, 0, 0)
    return header + question


def forward_to_upstream(request: bytes, upstream_host: str, upstream_port: int, timeout: float = 3.0) -> bytes:
    """Normal alan adlarının DNS sorgusunu gerçek DNS sunucusuna (1.1.1.1) iletir."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as up_sock:
        up_sock.settimeout(timeout)
        up_sock.sendto(request, (upstream_host, upstream_port))
        response, _ = up_sock.recvfrom(4096)
        return response


class CharCNNDNSProxy:
    def __init__(
        self,
        host: str = DNS_LISTEN_HOST,
        port: int = DNS_LISTEN_PORT,
        upstream_host: str = UPSTREAM_DNS_HOST,
        upstream_port: int = UPSTREAM_DNS_PORT,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self.host = host
        self.port = port
        self.upstream_host = upstream_host
        self.upstream_port = upstream_port
        self.classifier = DomainClassifier(threshold=threshold)
        self._log_lock = threading.Lock()
        self.stats = {"total": 0, "blocked": 0, "allowed": 0}

    def _log_event(self, event: dict) -> None:
        with self._log_lock:
            DNS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with DNS_LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _handle_packet(self, sock: socket.socket, data: bytes, client_addr: tuple[str, int]) -> None:
        try:
            domain, qtype, _, q_end = parse_dns_question(data)
            result = self.classifier.predict(domain)
            qtype_name = QTYPE_NAMES.get(qtype, str(qtype))

            if result["is_ad"]:
                response = build_sinkhole_response(data, qtype, q_end)
                action = "BLOCKED"
                self.stats["blocked"] += 1
            else:
                response = forward_to_upstream(data, self.upstream_host, self.upstream_port)
                action = "ALLOWED"
                self.stats["allowed"] += 1

            self.stats["total"] += 1
            sock.sendto(response, client_addr)

            event = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "client_ip": client_addr[0],
                "domain": domain,
                "qtype": qtype_name,
                "probability": result["probability"],
                "threshold": result["threshold"],
                "action": action,
                "latency_ms": result["latency_ms"],
                "cached": result["cached"],
            }
            self._log_event(event)

            tag = "[ENGEL -> 0.0.0.0]" if action == "BLOCKED" else "[İZİN  -> 1.1.1.1]"
            print(
                f"{tag} p={result['probability']:.4f} | {result['latency_ms']:.3f} ms | "
                f"{qtype_name:4s} | {domain}"
            )
        except Exception as exc:
            print(f"[HATA] {client_addr}: {exc}")

    def serve_forever(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind((self.host, self.port))
            sock.settimeout(1.0)
            print("=" * 66)
            print(f"Char-CNN Ağ Seviyesi DNS Engelleyici Çalışıyor!")
            print(f"  Dinlenen Adres : {self.host}:{self.port} (UDP)")
            print(f"  Upstream DNS   : {self.upstream_host}:{self.upstream_port}")
            print(f"  Eşik (Threshold): {self.classifier.threshold:.2f}")
            print(f"  Log Dosyası    : {DNS_LOG_PATH}")
            print("  Durdurmak için : Ctrl + C")
            print("=" * 66)

            try:
                while True:
                    try:
                        data, addr = sock.recvfrom(4096)
                    except socket.timeout:
                        continue
                    t = threading.Thread(
                        target=self._handle_packet, args=(sock, data, addr), daemon=True
                    )
                    t.start()
            except KeyboardInterrupt:
                print(
                    f"\nSunucu durduruldu. Toplam: {self.stats['total']} | "
                    f"Engellenen: {self.stats['blocked']} | İzin Verilen: {self.stats['allowed']}"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description="Char-CNN Canlı UDP DNS Engelleyici")
    parser.add_argument("--host", default=DNS_LISTEN_HOST)
    parser.add_argument("--port", type=int, default=DNS_LISTEN_PORT)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    CharCNNDNSProxy(host=args.host, port=args.port, threshold=args.threshold).serve_forever()


if __name__ == "__main__":
    main()