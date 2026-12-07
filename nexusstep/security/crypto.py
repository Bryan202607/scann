"""Primitives : Argon2id (mots de passe, clé de déverrouillage), AES-256-GCM (chiffrement), Ed25519 (signatures)."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

KDF_COST = {"iterations": 3, "lanes": 4, "memory_cost": 64 * 1024}  # mémoire en Kio : 64 Mio, ~0,2 s


class SecurityError(Exception):
    pass


class TamperError(SecurityError):
    """Falsification ou incohérence cryptographique détectée."""


class AuthError(SecurityError):
    pass


@dataclass
class Keys:
    signing: Ed25519PrivateKey
    dek: bytes  # clé AES-256 de chiffrement des données

    @classmethod
    def generate(cls) -> "Keys":
        return cls(Ed25519PrivateKey.generate(), os.urandom(32))

    def pack(self) -> bytes:
        raw = self.signing.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                         serialization.NoEncryption())
        return raw + self.dek

    @classmethod
    def unpack(cls, blob: bytes) -> "Keys":
        return cls(Ed25519PrivateKey.from_private_bytes(blob[:32]), blob[32:])

    def public(self) -> bytes:
        return public_raw(self.signing)


def public_raw(sk: Ed25519PrivateKey) -> bytes:
    return sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _kdf(password: str, salt: bytes, cost: dict) -> bytes:
    return Argon2id(salt=salt, length=32, **cost).derive(password.encode("utf-8"))


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    return json.dumps({"cost": KDF_COST, "salt": salt.hex(), "hash": _kdf(password, salt, KDF_COST).hex()})


def check_password(password: str, stored: str) -> bool:
    d = json.loads(stored)
    return hmac.compare_digest(_kdf(password, bytes.fromhex(d["salt"]), d["cost"]), bytes.fromhex(d["hash"]))


def wrap(secret: bytes, password: str) -> str:
    """Chiffre `secret` avec une clé dérivée du mot de passe (Argon2id + AES-GCM)."""
    salt, nonce = os.urandom(16), os.urandom(12)
    ct = AESGCM(_kdf(password, salt, KDF_COST)).encrypt(nonce, secret, b"nexusstep-keys")
    return json.dumps({"cost": KDF_COST, "salt": salt.hex(), "nonce": nonce.hex(), "ct": ct.hex()})


def unwrap(blob: str, password: str) -> bytes:
    d = json.loads(blob)
    try:
        return AESGCM(_kdf(password, bytes.fromhex(d["salt"]), d["cost"])).decrypt(
            bytes.fromhex(d["nonce"]), bytes.fromhex(d["ct"]), b"nexusstep-keys")
    except InvalidTag:
        raise AuthError("Mot de passe incorrect.") from None


def encrypt(dek: bytes, plaintext: bytes, aad: bytes) -> tuple[str, str]:
    nonce = os.urandom(12)
    return nonce.hex(), AESGCM(dek).encrypt(nonce, plaintext, aad).hex()


def decrypt(dek: bytes, nonce: str, ct: str, aad: bytes) -> bytes:
    try:
        return AESGCM(dek).decrypt(bytes.fromhex(nonce), bytes.fromhex(ct), aad)
    except (InvalidTag, ValueError):
        raise TamperError("Enregistrement chiffré altéré ou clé invalide.") from None


def sign(sk: Ed25519PrivateKey, data: bytes) -> str:
    return sk.sign(data).hex()


def verify(pub: bytes, sig: str, data: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(pub).verify(bytes.fromhex(sig), data)
        return True
    except (InvalidSignature, ValueError):
        return False
