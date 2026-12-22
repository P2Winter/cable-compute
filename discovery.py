"""Optional one-way IPv4 LAN announcements, independent of session authentication."""

import hashlib
import ipaddress
import re
import socket
import threading
import time
from contextlib import contextmanager

import psutil

import link

PORT = 49762
PREFIX = b"CableCompute/1 "
LABEL = re.compile(rb"[a-f0-9]{10}")


def networks():
    for entries in psutil.net_if_addrs().values():
        for addr in entries:
            if (
                addr.family != socket.AF_INET
                or not addr.netmask
                or not link.lan(addr.address)
            ):
                continue
            ip = ipaddress.ip_interface(f"{addr.address}/{addr.netmask}")
            if not ip.ip.is_loopback and ip.network.prefixlen <= 30:
                yield ip


def tag(code):
    return hashlib.sha256(link.decode(code)[2]).hexdigest()[:10]


def parse(packet, source, adapters):
    if not packet.startswith(PREFIX) or not LABEL.fullmatch(packet[len(PREFIX) :]):
        return None
    addr = ipaddress.IPv4Address(source)
    if link.lan(source) and any(addr in a.network for a in adapters):
        return packet[len(PREFIX) :].decode("ascii")
    return None


@contextmanager
def announce(code, enabled):
    if not enabled:
        yield
        return
    host = link.decode(code)[0]
    adapter = next((a for a in networks() if str(a.ip) == host), None)
    if adapter is None or not link.lan(str(adapter.network.broadcast_address)):
        raise ValueError("Use a private broadcast-capable adapter or omit --announce.")
    label = tag(code)
    message = PREFIX + label.encode("ascii")
    stop = threading.Event()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        sock.bind((host, 0))
        sock.settimeout(1)

        def send():
            try:
                while not stop.is_set():
                    sock.sendto(message, (str(adapter.network.broadcast_address), PORT))
                    stop.wait(2)
            except OSError:
                print("Announcements stopped. Manual pairing still works.", flush=True)

        print("Temporary discovery label", label, flush=True)
        thread = threading.Thread(target=send, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(2)


def discover(seconds=5):
    adapters = list(networks())
    if not adapters:
        raise ValueError("No active private broadcast network. Use manual pairing.")
    labels = set()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("", PORT))
        end = time.monotonic() + seconds
        while (remaining := end - time.monotonic()) > 0 and len(labels) < 64:
            sock.settimeout(remaining)
            try:
                packet, sender = sock.recvfrom(1024)
            except TimeoutError:
                break
            label = parse(packet, sender[0], adapters)
            if label:
                labels.add(label)
    return sorted(labels)
