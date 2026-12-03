"""The LAN listener's TLS certificate (#133): a local CA and a leaf it signs.

Other devices trust the leaf by pinning its public key (`pin()`, in curl's
`sha256//<base64>` form) or by installing the CA (`ca_pem()`, Settings ›
Model Server › Export Certificate…). Both keys are created once and kept, so
the pin and an installed CA survive the leaf being reissued when this Mac's
names or address change or it nears expiry.

The CA is name-constrained (#138) to `.local` names and private, link-local,
CGNAT and loopback addresses, so a device that installs it trusts it for
nothing else, even if its key leaks. A CA issued before that is reissued
with the same key and subject: pins and installed copies keep working, and
only a re-exported, re-installed CA carries the limit. An address outside
those ranges is left out of the leaf, which the CA couldn't vouch for.

Files live in data/server-tls/; keys are 0600.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import ipaddress
import logging
import os
import ssl
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

from snoozy_scribe import identity, paths

log = logging.getLogger(__name__)

TLS_DIR = paths.DATA_DIR / "server-tls"
CA_KEY = TLS_DIR / "ca.key"
CA_CERT = TLS_DIR / "ca.pem"
LEAF_KEY = TLS_DIR / "server.key"
LEAF_CERT = TLS_DIR / "server.pem"

CA_DAYS = 3650
# Apple rejects certificates valid for over 825 days, even from a CA the user installed.
LEAF_DAYS = 800
RENEW_DAYS = 30

# What the CA may vouch for: this Mac's .local name and the addresses a LAN
# or VPN (Tailscale uses CGNAT) hands out.
PERMITTED_DNS = ("local", "localhost")
PERMITTED_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in (
        "10.0.0.0/8",
        "172.16.0.0/12",
        "192.168.0.0/16",
        "169.254.0.0/16",
        "100.64.0.0/10",
        "127.0.0.0/8",
    )
)


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _write(path: Path, data: bytes, private: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600 if private else 0o644)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    tmp.replace(path)


def _key(path: Path) -> ec.EllipticCurvePrivateKey:
    """Load the key at `path`, or create and save one."""
    if path.exists():
        key = serialization.load_pem_private_key(path.read_bytes(), password=None)
        if isinstance(key, ec.EllipticCurvePrivateKey):
            return key
        log.warning("model server: replacing unexpected key type in %s", path)
    key = ec.generate_private_key(ec.SECP256R1())
    pem = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    _write(path, pem, private=True)
    return key


def permitted_ip(ip: str) -> bool:
    """Whether the CA may vouch for `ip` (inside PERMITTED_NETWORKS)."""
    address = ipaddress.ip_address(ip)
    return any(address in net for net in PERMITTED_NETWORKS)


def _name_constraints() -> x509.NameConstraints:
    return x509.NameConstraints(
        permitted_subtrees=[x509.DNSName(name) for name in PERMITTED_DNS]
        + [x509.IPAddress(net) for net in PERMITTED_NETWORKS],
        excluded_subtrees=None,
    )


def _constrained(cert: x509.Certificate) -> bool:
    try:
        cert.extensions.get_extension_for_class(x509.NameConstraints)
    except x509.ExtensionNotFound:
        return False
    return True


def _ca() -> tuple[ec.EllipticCurvePrivateKey, x509.Certificate, bool]:
    """The CA key and certificate, and whether the certificate was just
    (re)issued. One without NameConstraints is reissued with the same key
    and subject."""
    key = _key(CA_KEY)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"{identity.APP_NAME} Local CA")])
    if CA_CERT.exists():
        cert = x509.load_pem_x509_certificate(CA_CERT.read_bytes())
        if cert.public_key() == key.public_key() and cert.not_valid_after_utc > _now():
            if _constrained(cert):
                return key, cert, False
            log.info("model server: reissuing the local CA with name constraints")
            name = cert.subject
    now = _now()
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=CA_DAYS))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=False, content_commitment=False, key_encipherment=False,
                data_encipherment=False, key_agreement=False, key_cert_sign=True, crl_sign=True,
                encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .add_extension(_name_constraints(), critical=True)
        .sign(key, hashes.SHA256())
    )
    _write(CA_CERT, cert.public_bytes(serialization.Encoding.PEM), private=False)
    return key, cert, True


def _covers(cert: x509.Certificate, names: list[str], ips: list[str]) -> bool:
    try:
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    except x509.ExtensionNotFound:
        return False
    have_names = set(san.get_values_for_type(x509.DNSName))
    have_ips = {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}
    # A leaf from before the CA's constraints may list an address they forbid.
    permitted = all(permitted_ip(ip) for ip in have_ips)
    return permitted and set(names) <= have_names and set(ips) <= have_ips


def ensure(names: list[str], ips: list[str]) -> tuple[Path, Path]:
    """The leaf's (cert, key) paths, (re)issuing the leaf when it doesn't
    cover `names` and `ips` (plus localhost) or expires within RENEW_DAYS.
    An address outside PERMITTED_NETWORKS is left out: the CA's constraints
    would make CA-trusting clients reject the whole leaf. The .local name
    still covers this Mac, and pinning clients don't check names at all."""
    names = list(dict.fromkeys([*names, "localhost"]))  # the first is the subject name
    for ip in ips:
        if not permitted_ip(ip):
            log.warning("model server: leaving %s out of the LAN certificate: not a private address", ip)
    ips = list(dict.fromkeys([*(ip for ip in ips if permitted_ip(ip)), "127.0.0.1"]))
    ca_key, ca_cert, ca_reissued = _ca()
    key = _key(LEAF_KEY)
    if LEAF_CERT.exists():
        cert = x509.load_pem_x509_certificate(LEAF_CERT.read_bytes())
        fresh = cert.not_valid_after_utc > _now() + datetime.timedelta(days=RENEW_DAYS)
        if (
            fresh
            and not ca_reissued
            and cert.public_key() == key.public_key()
            and cert.issuer == ca_cert.subject
            and _covers(cert, names, ips)
        ):
            return LEAF_CERT, LEAF_KEY
    log.info("model server: issuing the LAN certificate for %s", ", ".join(names + ips))
    now = _now()
    cert = (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, names[0])]))
        .issuer_name(ca_cert.subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=LEAF_DAYS))
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.DNSName(n) for n in names] + [x509.IPAddress(ipaddress.ip_address(ip)) for ip in ips]
            ),
            critical=False,
        )
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, content_commitment=False, key_encipherment=False,
                data_encipherment=False, key_agreement=False, key_cert_sign=False, crl_sign=False,
                encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False
        )
        .sign(ca_key, hashes.SHA256())
    )
    _write(LEAF_CERT, cert.public_bytes(serialization.Encoding.PEM), private=False)
    return LEAF_CERT, LEAF_KEY


def server_context(cert: Path, key: Path) -> ssl.SSLContext:
    """A server-side TLS context for the leaf. Built from the stdlib class:
    truststore (snoozy_scribe/tls.py) replaces `ssl.SSLContext` process-wide
    with a client-side class that resets every server connection after the
    handshake. Its property setters look `SSLContext` up by name and recurse
    under truststore, so none are set: the defaults already require TLS 1.2."""
    stdlib = next(cls for cls in ssl.SSLContext.__mro__ if cls.__module__ == "ssl")
    context = stdlib(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    return context


def pin() -> str:
    """The leaf key's pin, `sha256//<base64>`, as `curl --pinnedpubkey` takes it."""
    spki = _key(LEAF_KEY).public_key().public_bytes(
        serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
    )
    return "sha256//" + base64.b64encode(hashlib.sha256(spki).digest()).decode()


def ca_pem() -> bytes:
    """The CA certificate in PEM, which curl's --cacert, Keychain Access and
    iOS profile installs all read (curl rejects DER)."""
    return _ca()[1].public_bytes(serialization.Encoding.PEM)
