"""Validation of live camera endpoints.

Only manually configured, authorised cameras on a local network are allowed.
No discovery scans, no public internet hosts, no cloud metadata addresses,
and credentials never appear in logs.
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

ALLOWED_SCHEMES = {"rtsp", "rtsps", "http", "https"}
BLOCKED_HOSTS = {"169.254.169.254", "metadata.google.internal", "100.100.100.200", "fd00:ec2::254"}


class EndpointError(ValueError):
    pass


@dataclass(frozen=True)
class CameraEndpoint:
    url: str  # may contain credentials; never log it
    host: str

    def redacted(self) -> str:
        return redact(self.url)


def redact(url: str) -> str:
    """Reduce a URL to scheme://host[:port] for logs.

    Credentials can sit in the userinfo, the path (``/user/pass/stream``) or
    the query (``?token=...``), depending on the camera vendor, so all three
    are dropped.
    """
    parts = urlsplit(url)
    try:
        host = parts.hostname or ""
        port = parts.port
    except ValueError:
        return f"{parts.scheme}://<invalid>"
    if ":" in host:
        host = f"[{host}]"
    netloc = host + (f":{port}" if port else "")
    return urlunsplit((parts.scheme, netloc, "", "", ""))


def validate_endpoint(url: str, allowed_hosts: frozenset[str] = frozenset()) -> CameraEndpoint:
    """Accept only rtsp/http(s) URLs whose host is a literal private/loopback IP,
    or a hostname explicitly listed in ``allowed_hosts``.

    Hostnames are not resolved here: resolution could be redirected (DNS
    rebinding), so a hostname must be trusted explicitly by the operator.
    """
    parts = urlsplit(url)
    if parts.scheme.lower() not in ALLOWED_SCHEMES:
        raise EndpointError(f"scheme {parts.scheme!r} is not allowed")
    host = (parts.hostname or "").lower()
    if not host:
        raise EndpointError("URL has no host")
    if host in BLOCKED_HOSTS:
        raise EndpointError("cloud metadata addresses are blocked")
    if parts.query and ("@" in parts.query or "//" in parts.query):
        raise EndpointError("URL query must not embed another URL")
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        if host in allowed_hosts:
            return CameraEndpoint(url, host)
        raise EndpointError(f"hostname {host!r} is not in the allowlist") from None
    if ip.is_link_local or ip.is_multicast or ip.is_unspecified or ip.is_reserved:
        raise EndpointError(f"address {ip} is not allowed")
    if not (ip.is_private or ip.is_loopback):
        raise EndpointError(f"address {ip} is public; only local-network cameras are allowed")
    return CameraEndpoint(url, host)
