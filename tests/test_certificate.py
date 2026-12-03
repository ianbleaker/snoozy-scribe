"""The local CA's name constraints and the leaf's SANs (#138)."""

import datetime
import ipaddress

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.x509.oid import NameOID

from snoozy_scribe.server import certificate


@pytest.fixture(autouse=True)
def tls_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(certificate, "TLS_DIR", tmp_path)
    monkeypatch.setattr(certificate, "CA_KEY", tmp_path / "ca.key")
    monkeypatch.setattr(certificate, "CA_CERT", tmp_path / "ca.pem")
    monkeypatch.setattr(certificate, "LEAF_KEY", tmp_path / "server.key")
    monkeypatch.setattr(certificate, "LEAF_CERT", tmp_path / "server.pem")
    return tmp_path


def load(path) -> x509.Certificate:
    return x509.load_pem_x509_certificate(path.read_bytes())


def leaf_ips(cert_path) -> set[str]:
    san = load(cert_path).extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    return {str(ip) for ip in san.get_values_for_type(x509.IPAddress)}


def test_new_ca_is_name_constrained():
    _key, cert, reissued = certificate._ca()
    assert reissued
    extension = cert.extensions.get_extension_for_class(x509.NameConstraints)
    assert extension.critical
    permitted = extension.value.permitted_subtrees
    assert x509.DNSName("local") in permitted
    assert x509.IPAddress(ipaddress.ip_network("192.168.0.0/16")) in permitted


def test_unconstrained_ca_is_reissued_with_same_key_and_subject():
    key = certificate._key(certificate.CA_KEY)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Old Local CA")])
    now = datetime.datetime.now(datetime.timezone.utc)
    old = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .sign(key, hashes.SHA256())
    )
    certificate.CA_CERT.write_bytes(old.public_bytes(serialization.Encoding.PEM))

    _key, cert, reissued = certificate._ca()
    assert reissued
    assert cert.public_key() == key.public_key()
    assert cert.subject == name
    cert.extensions.get_extension_for_class(x509.NameConstraints)
    # Current now: not reissued again.
    assert certificate._ca()[2] is False


def test_public_address_left_out_of_leaf():
    cert_path, _key = certificate.ensure(["mac.local"], ["8.8.8.8"])
    assert "8.8.8.8" not in leaf_ips(cert_path)


def test_private_address_in_leaf():
    cert_path, _key = certificate.ensure(["mac.local"], ["192.168.1.5"])
    assert "192.168.1.5" in leaf_ips(cert_path)
    leaf = load(cert_path)
    leaf.verify_directly_issued_by(load(certificate.CA_CERT))
