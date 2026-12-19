"""ECDSA P-256 keys (the curve Sigstore uses) with stable key IDs."""

from __future__ import annotations

from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from .hashing import sha256

_ALG = ec.ECDSA(hashes.SHA256())


def _keyid(pub: ec.EllipticCurvePublicKey) -> str:
    der = pub.public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return sha256(der).hex()


@dataclass(frozen=True)
class PublicKey:
    key: ec.EllipticCurvePublicKey

    @property
    def keyid(self) -> str:
        return _keyid(self.key)

    def verify(self, sig: bytes, msg: bytes) -> bool:
        try:
            self.key.verify(sig, msg, _ALG)
            return True
        except InvalidSignature:
            return False

    def to_pem(self) -> bytes:
        return self.key.public_bytes(
            serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo
        )

    @classmethod
    def from_pem(cls, pem: bytes) -> "PublicKey":
        k = serialization.load_pem_public_key(pem)
        if not isinstance(k, ec.EllipticCurvePublicKey) or not isinstance(
            k.curve, ec.SECP256R1
        ):
            raise ValueError("only ECDSA P-256 public keys are accepted")
        return cls(k)


@dataclass(frozen=True)
class SigningKey:
    key: ec.EllipticCurvePrivateKey

    @classmethod
    def generate(cls) -> "SigningKey":
        return cls(ec.generate_private_key(ec.SECP256R1()))

    @property
    def public(self) -> PublicKey:
        return PublicKey(self.key.public_key())

    @property
    def keyid(self) -> str:
        return self.public.keyid

    def sign(self, msg: bytes) -> bytes:
        return self.key.sign(msg, _ALG)

    def to_pem(self, password: bytes | None = None) -> bytes:
        enc = (
            serialization.BestAvailableEncryption(password)
            if password
            else serialization.NoEncryption()
        )
        return self.key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, enc
        )

    @classmethod
    def from_pem(cls, pem: bytes, password: bytes | None = None) -> "SigningKey":
        k = serialization.load_pem_private_key(pem, password=password)
        if not isinstance(k, ec.EllipticCurvePrivateKey) or not isinstance(
            k.curve, ec.SECP256R1
        ):
            raise ValueError("only ECDSA P-256 private keys are accepted")
        return cls(k)

    def save(self, path: str, password: bytes | None = None) -> None:
        import os

        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(self.to_pem(password))

    @classmethod
    def load(cls, path: str, password: bytes | None = None) -> "SigningKey":
        with open(path, "rb") as f:
            return cls.from_pem(f.read(), password)
