"""One worker session, one pinned certificate and one private invitation."""

import base64
import datetime as dt
import hashlib
import ipaddress
import json
import os
import re
import secrets
import socket
import socketserver
import ssl
import struct
import subprocess
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import psutil
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

MIB = 1024**2
MAX_DATA = 64 * MIB
MAX_REPLY = 72 * MIB
LOCAL = str(ipaddress.IPv4Address(socket.INADDR_LOOPBACK))
HOME = Path.home() / ".cable-compute"
VERSION = "CC1"
ALIAS = re.compile(r"[a-z][a-z0-9_-]{0,19}")


class PairingError(ValueError):
    """The worker identity or session does not match the saved invite."""


class WorkerBusy(ValueError):
    """The authenticated worker has no capacity for this task right now."""


def lan(address):
    ip = ipaddress.IPv4Address(address)
    a, b, *_ = ip.packed
    return (
        ip.is_loopback
        or ip.is_link_local
        or a == 10
        or (a == 172 and 16 <= b <= 31)
        or (a, b) == (192, 168)
    )


def select_adapter():
    choices = []
    for name, addrs in psutil.net_if_addrs().items():
        for a in addrs:
            if (
                a.family == socket.AF_INET
                and lan(a.address)
                and not ipaddress.ip_address(a.address).is_loopback
            ):
                choices.append(a.address)
                kind = (
                    "direct link"
                    if ipaddress.ip_address(a.address).is_link_local
                    else "private LAN"
                )
                print(f"  {len(choices)}   {name}   ({kind})")
    if not choices:
        raise ValueError("Connect to your private Ethernet or Wi-Fi network first.")
    pick = int(input("Choose the trusted local interface by number: "))
    if not 1 <= pick <= len(choices):
        raise ValueError("Invalid interface.")
    return choices[pick - 1]


def identity():
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, "Cable Compute")])
    now = dt.datetime.now(dt.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=7))
        .sign(key, hashes.SHA256())
    )
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    pem = serialization.Encoding.PEM
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "session.pem"
        with path.open("xb") as f:
            f.write(
                key.private_bytes(
                    pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
                )
            )
            f.write(cert.public_bytes(pem))
        ctx.load_cert_chain(path)
    return ctx, cert.fingerprint(hashes.SHA256())


def invite(host, port, pin, secret):
    data = socket.inet_aton(host) + struct.pack("!H", port) + pin + secret
    return VERSION + "-" + base64.urlsafe_b64encode(data).decode("ascii")


def decode(code):
    if (
        not isinstance(code, str)
        or not code.startswith(VERSION + "-")
        or len(code) != 76
    ):
        raise ValueError("Expected a Cable Compute invite.")
    raw = base64.b64decode(code[4:], altchars=b"-_", validate=True)
    host, port = socket.inet_ntoa(raw[:4]), int.from_bytes(raw[4:6], "big")
    if len(raw) != 54 or not lan(host) or port < 1024:
        raise ValueError("Invalid local invite.")
    return host, port, raw[6:38], raw[38:]


def store(path, data):
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    temp = path.with_name("." + secrets.token_hex(12) + ".tmp")
    try:
        with os.fdopen(
            os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
        ) as f:
            f.write(data)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def peers():
    f = HOME / "peers.json"
    entries = json.loads(f.read_bytes()) if f.exists() else {}
    if (
        not isinstance(entries, dict)
        or len(entries) > 16
        or any(not ALIAS.fullmatch(k) or k == "main" for k in entries)
    ):
        raise ValueError("Invalid peer list.")
    for code in entries.values():
        decode(code)
    return entries


def register(name, code=None):
    entries = peers()
    if not ALIAS.fullmatch(name) or name == "main":
        raise ValueError("Use a short lowercase alias other than main.")
    if code is None:
        if entries.pop(name, None) is None:
            raise ValueError("Unknown alias.")
    else:
        pin = decode(code)[2]
        if any(n != name and decode(v)[2] == pin for n, v in entries.items()):
            raise ValueError("Already paired under another alias.")
        entries[name] = code
        if len(entries) > 16:
            raise ValueError("At most 16 workers.")
    store(HOME / "peers.json", json.dumps(entries).encode())


def exact(sock, n, deadline):
    chunks = bytearray()
    while len(chunks) < n:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Transfer deadline reached.")
        sock.settimeout(remaining)
        part = sock.recv(min(256 * 1024, n - len(chunks)))
        if not part:
            raise ConnectionError("Connection closed early.")
        chunks.extend(part)
    return bytes(chunks)


def send(sock, body, data=b""):
    meta = json.dumps(
        {"body": body, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()},
        allow_nan=False,
        separators=(",", ":"),
    ).encode()
    if len(meta) > 64 * 1024 or len(data) > MAX_REPLY:
        raise ValueError("Packet exceeds limits.")
    sock.settimeout(90)
    sock.sendall(struct.pack("!I", len(meta)) + meta)
    sock.sendall(data)


def receive(sock, limit, timeout):
    end = time.monotonic() + timeout
    n = int.from_bytes(exact(sock, 4, end), "big")
    if not 1 <= n <= 64 * 1024:
        raise ValueError("Bad header size.")
    head = json.loads(exact(sock, n, end))
    size = head["size"]
    if (
        type(size) is not int
        or not 0 <= size <= limit
        or not isinstance(head["body"], dict)
    ):
        raise ValueError("Bad packet.")
    data = exact(sock, size, end)
    if hashlib.sha256(data).hexdigest() != head["sha256"]:
        raise ValueError("Transfer digest mismatch.")
    return head["body"], data


def request(code, body, data=b""):
    host, port, pin, secret = decode(code)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    # A fresh self-signed identity is pinned out of band, before any data is sent.
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    job = secrets.token_hex(12)
    with (
        socket.create_connection((host, port), timeout=5) as raw,
        ctx.wrap_socket(raw) as sock,
    ):
        if not secrets.compare_digest(
            hashlib.sha256(sock.getpeercert(True)).digest(), pin
        ):
            raise PairingError("Identity changed. Pair the intended worker again.")
        sock.sendall(secret)
        if exact(sock, 1, time.monotonic() + 5) != b"+":
            raise PairingError("Pairing refused.")
        send(sock, {"job": job, "task": body}, data)
        status = body["op"] == "status"
        reply, blob = receive(sock, 0 if status else MAX_REPLY, 8 if status else 420)
        if reply.get("job") == job and reply.get("error") == "busy":
            raise WorkerBusy("Worker already handling a conflicting task.")
        if (
            reply.get("job") != job
            or "error" in reply
            or not isinstance(reply.get("result"), dict)
        ):
            raise ValueError(
                "Worker declined or failed the task. Check its local terminal."
            )
        return reply["result"], blob


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        server = self.server
        try:
            self.request.settimeout(5)
            with server.ctx.wrap_socket(self.request, server_side=True) as sock:
                if not secrets.compare_digest(
                    exact(sock, 16, time.monotonic() + 5), server.secret
                ):
                    sock.sendall(b"-")
                    return
                sock.sendall(b"+")
                packet, data = receive(sock, MAX_DATA, 90)
                task, job = packet["task"], packet["job"]
                if (
                    not isinstance(task, dict)
                    or not isinstance(job, str)
                    or not re.fullmatch("[0-9a-f]{24}", job)
                ):
                    return
                try:
                    if task == {"op": "status"} and not data:
                        result, blob = server.worker.status(), b""
                    else:
                        result, blob = server.worker.run(task, data)
                        print("Completed", result["op"], flush=True)
                    send(sock, {"job": job, "result": result}, blob)
                except WorkerBusy:
                    send(sock, {"job": job, "error": "busy"})
                except (
                    OSError,
                    ValueError,
                    KeyError,
                    TypeError,
                    ArithmeticError,
                    RuntimeError,
                    struct.error,
                    subprocess.SubprocessError,
                ) as exc:
                    print("Task declined or failed:", type(exc).__name__, flush=True)
                    send(sock, {"job": job, "error": True})
        except (OSError, ValueError, KeyError, TypeError, RecursionError):
            return


class Server(socketserver.ThreadingTCPServer):
    daemon_threads = True

    def __init__(self, address, worker):
        if not lan(address[0]):
            raise ValueError("Choose a private interface.")
        self.ctx, pin = identity()
        self.secret = secrets.token_bytes(16)
        self.worker = worker
        self.slots = threading.BoundedSemaphore(4)
        super().__init__(address, Handler)
        self.code = invite(*self.server_address, pin, self.secret)

    def verify_request(self, request, client_address):
        return lan(client_address[0]) and self.slots.acquire(False)

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()
