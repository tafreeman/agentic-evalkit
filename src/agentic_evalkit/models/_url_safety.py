"""SSRF URL validation and DNS resolution helpers for ``llm-judge@1`` endpoints."""

from __future__ import annotations

import ipaddress
import socket
from typing import Final
from urllib.parse import urlsplit

__all__ = [
    "is_blocked_ip",
    "resolve_and_validate_host",
    "validate_judge_base_url",
]

_ALLOWED_SCHEMES: Final[frozenset[str]] = frozenset({"http", "https"})
_BLOCKED_HOSTNAMES: Final[frozenset[str]] = frozenset(
    {
        "localhost",
        "metadata.google.internal",
    }
)
_BLOCKED_HOSTNAME_SUFFIXES: Final[tuple[str, ...]] = (".localhost",)


def _unwrap_ip(
    address: ipaddress.IPv4Address | ipaddress.IPv6Address,
) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """Unwrap IPv4-mapped IPv6 addresses (e.g. ``::ffff:127.0.0.1``) before range checks."""
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def is_blocked_ip(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Return True if ``address`` falls in any non-public or SSRF-sensitive IP range."""
    effective = _unwrap_ip(address)
    return bool(
        effective.is_loopback
        or effective.is_private
        or effective.is_link_local
        or effective.is_multicast
        or effective.is_reserved
        or effective.is_unspecified
        or not effective.is_global
    )


def _parse_literal_ip(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """Parse standard IPv4/IPv6 literals and legacy numeric IPv4 forms (e.g. ``127.1``)."""
    bare = host.split("%", 1)[0]
    try:
        return ipaddress.ip_address(bare)
    except ValueError:
        pass
    try:
        packed = socket.inet_aton(bare)
    except OSError:
        return None
    return ipaddress.IPv4Address(packed)


def resolve_and_validate_host(
    host: str,
    port: int,
    *,
    allow_private: bool = False,
) -> tuple[str, ...]:
    """Resolve ``host`` via ``socket.getaddrinfo`` and block non-public IPs unless opted in.

    Returns a deduplicated tuple of resolved IP address strings suitable for
    DNS-pinned connections.
    """
    normalized = host.rstrip(".").lower()
    if not allow_private:
        if normalized in _BLOCKED_HOSTNAMES or normalized.endswith(_BLOCKED_HOSTNAME_SUFFIXES):
            raise ValueError(
                f"base_url host {host!r} targets a blocked local or metadata address; "
                "pass --allow-private-judge-url to allow local development endpoints"
            )
        literal_ip = _parse_literal_ip(normalized)
        if literal_ip is not None and is_blocked_ip(literal_ip):
            raise ValueError(
                f"base_url host {host!r} targets a blocked non-public IP address ({literal_ip}); "
                "pass --allow-private-judge-url to allow local development endpoints"
            )

    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    resolved_ips: list[str] = []
    seen: set[str] = set()
    for _family, _socktype, _proto, _canonname, sockaddr in infos:
        raw_ip = str(sockaddr[0])
        bare_ip = raw_ip.split("%", 1)[0]
        parsed_ip = ipaddress.ip_address(bare_ip)
        if not allow_private and is_blocked_ip(parsed_ip):
            raise ValueError(
                f"base_url host {host!r} resolved to blocked non-public IP address {parsed_ip}; "
                "pass --allow-private-judge-url to allow local development endpoints"
            )
        if raw_ip not in seen:
            seen.add(raw_ip)
            resolved_ips.append(raw_ip)

    if not resolved_ips:
        raise ValueError(f"base_url host {host!r} resolved to no IP addresses")
    return tuple(resolved_ips)


def validate_judge_base_url(
    value: str,
    *,
    allow_private: bool = False,
    resolve_dns: bool = False,
) -> str:
    """Validate an ``llm-judge@1`` ``base_url`` against SSRF and credential-in-URL rules."""
    if any(ch.isspace() for ch in value):
        raise ValueError("base_url must not contain whitespace")
    parsed = urlsplit(value)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"base_url must be a valid http(s) URL with a host, got {value!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("base_url must not contain embedded credentials (userinfo)")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"base_url has an invalid port: {exc}") from exc

    host = parsed.hostname
    normalized = host.rstrip(".").lower()

    if not allow_private:
        if normalized in _BLOCKED_HOSTNAMES or normalized.endswith(_BLOCKED_HOSTNAME_SUFFIXES):
            raise ValueError(
                f"base_url host {host!r} targets a blocked local or metadata address; "
                "pass --allow-private-judge-url to allow local development endpoints"
            )
        literal_ip = _parse_literal_ip(normalized)
        if literal_ip is not None and is_blocked_ip(literal_ip):
            raise ValueError(
                f"base_url host {host!r} targets a blocked non-public IP address ({literal_ip}); "
                "pass --allow-private-judge-url to allow local development endpoints"
            )

    if resolve_dns:
        effective_port = port if port is not None else (443 if scheme == "https" else 80)
        resolve_and_validate_host(host, effective_port, allow_private=allow_private)

    return value
