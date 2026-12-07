"""PKI du cluster : une autorité (CA) créée par le Fondateur, un certificat par machine (rôle dans le CN).
Toutes les liaisons sont en TLS 1.3 avec authentification mutuelle."""
from __future__ import annotations

import datetime
import ipaddress
import os
import shutil
import ssl
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

ROLES = ("db", "fusion", "skeleton", "orchestrator")  # machines 1 à 4
CN_PREFIX = "nexusstep-"


def _name(cn: str) -> x509.Name:
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])


def _write_key(path: Path, key) -> None:
    path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                       serialization.NoEncryption()))
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _builder(subject: str, issuer: x509.Name, pub, days: int) -> x509.CertificateBuilder:
    now = datetime.datetime.now(datetime.timezone.utc)
    return (x509.CertificateBuilder().subject_name(_name(subject)).issuer_name(issuer).public_key(pub)
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(minutes=5)).not_valid_after(now + datetime.timedelta(days=days)))


def create_ca(directory: Path, days: int = 3650) -> None:
    """Crée ca.key (à garder sur la machine du Fondateur) et ca.crt (distribué aux machines)."""
    directory.mkdir(parents=True, exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    cert = (_builder("NexusStep CA", _name("NexusStep CA"), key.public_key(), days)
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .sign(key, hashes.SHA256()))
    _write_key(directory / "ca.key", key)
    (directory / "ca.crt").write_bytes(cert.public_bytes(serialization.Encoding.PEM))


def issue_node(ca_dir: Path, out_dir: Path, role: str, ip: str, days: int = 825) -> None:
    """Certificat d'une machine : CN = nexusstep-<rôle>, adresse IP en SAN."""
    if role not in ROLES:
        raise ValueError(f"Rôle inconnu : {role}")
    ca_key = serialization.load_pem_private_key((ca_dir / "ca.key").read_bytes(), None)
    ca_cert = x509.load_pem_x509_certificate((ca_dir / "ca.crt").read_bytes())
    out_dir.mkdir(parents=True, exist_ok=True)
    key = ec.generate_private_key(ec.SECP256R1())
    cert = (_builder(CN_PREFIX + role, ca_cert.subject, key.public_key(), days)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(True, False, False, False, False, False, False, False, False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH]), critical=False)
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(ip))]), critical=False)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256()))
    _write_key(out_dir / "node.key", key)
    (out_dir / "node.crt").write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    shutil.copy(ca_dir / "ca.crt", out_dir / "ca.crt")


def server_context(node_dir: Path) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(node_dir / "node.crt", node_dir / "node.key")
    ctx.load_verify_locations(node_dir / "ca.crt")
    ctx.verify_mode = ssl.CERT_REQUIRED  # le client doit présenter un certificat du cluster
    return ctx


def client_context(node_dir: Path) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.load_cert_chain(node_dir / "node.crt", node_dir / "node.key")
    ctx.load_verify_locations(node_dir / "ca.crt")
    ctx.check_hostname = True
    ctx.verify_mode = ssl.CERT_REQUIRED
    return ctx


def peer_role(sock: ssl.SSLSocket) -> str | None:
    cert = sock.getpeercert()
    for rdn in (cert or {}).get("subject", ()):
        for key, value in rdn:
            if key == "commonName" and value.startswith(CN_PREFIX):
                return value[len(CN_PREFIX):]
    return None
