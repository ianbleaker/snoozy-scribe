"""Verify HTTPS against the macOS trust store, not certifi's bundle.

A TLS-inspecting proxy re-signs traffic with a CA that IT installs in the
keychain. certifi (httpx, so huggingface_hub, and requests) and the bundled
Python's OpenSSL never see it, so downloads fail behind one. truststore
makes every `ssl.SSLContext` in the process verify through the macOS
Security framework, which trusts both the public roots and any CA added to
the keychain. Each entry point that can reach the network calls
`use_system_trust_store()` before it does; calling it again is harmless.
"""

from __future__ import annotations


def use_system_trust_store() -> None:
    import truststore

    truststore.inject_into_ssl()
