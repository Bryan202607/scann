"""Appels de procédure distants : messages JSON préfixés par leur longueur, sur TLS mutuel, avec délais."""
from __future__ import annotations

import json
import socket
import ssl
import struct
import threading
from typing import Callable

from .pki import peer_role

MAX_MESSAGE = 8 * 2**20  # 8 Mio : borne la mémoire qu'un pair peut nous faire allouer


class NetError(Exception):
    """Machine injoignable, délai dépassé, certificat refusé ou message invalide."""


class RemoteError(NetError):
    """Le service distant a répondu par une erreur."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise NetError("connexion fermée par le pair")
        buf += chunk
    return bytes(buf)


def send_msg(sock: socket.socket, obj) -> None:
    data = json.dumps(obj, allow_nan=False).encode("utf-8")
    if len(data) > MAX_MESSAGE:
        raise NetError(f"message trop volumineux ({len(data)} octets)")
    sock.sendall(struct.pack(">I", len(data)) + data)


def recv_msg(sock: socket.socket):
    (length,) = struct.unpack(">I", _recv_exact(sock, 4))
    if length > MAX_MESSAGE:
        raise NetError(f"message annoncé trop volumineux ({length} octets)")
    return json.loads(_recv_exact(sock, length))


class Server:
    """Serveur d'une machine. `handlers` : {opération: f(args, rôle_du_pair)}. Seuls les certificats du cluster
    dont le rôle figure dans `allowed_roles` sont servis."""

    def __init__(self, host: str, port: int, context: ssl.SSLContext, handlers: dict[str, Callable],
                 allowed_roles: set[str], timeout: float = 5.0) -> None:
        self.handlers, self.allowed, self.timeout, self.context = handlers, allowed_roles, timeout, context
        self._sock = socket.create_server((host, port))
        self._sock.settimeout(0.2)  # permet à stop() d'interrompre la boucle d'acceptation
        self.port = self._sock.getsockname()[1]
        self._halt = threading.Event()
        self._thread = threading.Thread(target=self._accept, daemon=True, name=f"net-{self.port}")

    def start(self) -> "Server":
        self._thread.start()
        return self

    def stop(self) -> None:
        self._halt.set()
        self._thread.join(timeout=2.0)
        self._sock.close()

    def _accept(self) -> None:
        while not self._halt.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(self.timeout)
            with self.context.wrap_socket(conn, server_side=True) as tls:
                role = peer_role(tls)
                msg = recv_msg(tls)  # lu avant de répondre, pour que le refus parvienne proprement à l'appelant
                if role not in self.allowed:
                    send_msg(tls, {"ok": False, "kind": "PermissionError", "error": f"rôle non autorisé : {role}"})
                    return
                handler = self.handlers.get(msg.get("op"))
                if handler is None:
                    send_msg(tls, {"ok": False, "kind": "NetError", "error": f"opération inconnue : {msg.get('op')}"})
                    return
                try:
                    send_msg(tls, {"ok": True, "result": handler(msg.get("args", {}), role)})
                except Exception as exc:  # l'erreur est renvoyée à l'appelant, le serveur continue
                    send_msg(tls, {"ok": False, "kind": type(exc).__name__, "error": str(exc)})
        except (OSError, ssl.SSLError, NetError, ValueError):
            pass  # poignée de main refusée (certificat invalide), délai ou message illisible : on ferme


class Client:
    """Une connexion TLS par appel (pas d'état de connexion à gérer). Toute défaillance devient NetError."""

    def __init__(self, host: str, port: int, context: ssl.SSLContext, name: str = "",
                 connect_timeout: float = 2.0, call_timeout: float = 10.0) -> None:
        self.host, self.port, self.context, self.name = host, port, context, name or f"{host}:{port}"
        self.connect_timeout, self.call_timeout = connect_timeout, call_timeout

    def call(self, op: str, **args):
        try:
            with socket.create_connection((self.host, self.port), timeout=self.connect_timeout) as raw:
                raw.settimeout(self.call_timeout)
                with self.context.wrap_socket(raw, server_hostname=self.host) as tls:
                    send_msg(tls, {"op": op, "args": args})
                    reply = recv_msg(tls)
        except socket.timeout:
            raise NetError(f"{self.name} : délai dépassé") from None
        except (OSError, ssl.SSLError, ValueError) as exc:
            raise NetError(f"{self.name} injoignable ou refusé ({exc.__class__.__name__}: {exc})") from None
        if not reply.get("ok"):
            raise RemoteError(reply.get("kind", "Erreur"), reply.get("error", ""))
        return reply["result"]
