"""Shared outbound URL and ``credential_hook`` security validation helpers.

Lives in the ``kernel`` layer (``models/**``) so manifest models
(:mod:`agentic_evalkit.manifest`), HTTP target transports
(:mod:`agentic_evalkit.targets._http_common`), CLI target builders
(:mod:`agentic_evalkit.cli.runs`), and future LLM-judge clients/configs can
share the exact same SSRF and credential-allowlist boundary without violating
package layer rules (ADR-0030).
"""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable, Sequence
from typing import Final
from urllib.parse import urlsplit

__all__ = [
    "ALLOWED_CREDENTIAL_HOOK_NAMES",
    "ALLOWED_CREDENTIAL_HOOK_PREFIXES",
    "DEFAULT_ANTHROPIC_BASE_URL",
    "DEFAULT_OPENAI_BASE_URL",
    "HostResolver",
    "is_custom_base_url",
    "validate_credential_hook",
    "validate_outbound_url",
]

DEFAULT_OPENAI_BASE_URL: Final[str] = "https://api.openai.com"
DEFAULT_ANTHROPIC_BASE_URL: Final[str] = "https://api.anthropic.com"

ALLOWED_CREDENTIAL_HOOK_NAMES: Final[frozenset[str]] = frozenset(
    {"OPENAI_API_KEY", "ANTHROPIC_API_KEY"}
)
ALLOWED_CREDENTIAL_HOOK_PREFIXES: Final[tuple[str, ...]] = ("AGENTIC_EVALKIT_",)

_CREDENTIAL_HOOK_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_ALLOWED_SCHEMES: Final[frozenset[str]] = frozenset({"http", "https"})

# Matches socket.getaddrinfo's return shape: sequence of 5-tuples whose 5th
# element is a sockaddr tuple starting with the resolved IP string.
HostResolver = Callable[
    [str, int],
    Sequence[tuple[object, object, object, object, tuple[object, ...]]],
]


def _default_host_resolver(
    host: str, port: int
) -> Sequence[tuple[object, object, object, object, tuple[object, ...]]]:
    return socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)


def _describe_blocked_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> str | None:
    """Return a human-readable reason if ``ip`` is non-public/blocked, else ``None``."""
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return "IPv4-mapped IPv6 address"
    if ip.is_loopback:
        return "loopback address"
    if ip.is_link_local:
        return "link-local address"
    if ip.is_multicast:
        return "multicast address"
    if ip.is_unspecified:
        return "unspecified address"
    if ip.is_private:
        return "private address"
    if ip.is_reserved:
        return "reserved address"
    if not ip.is_global:
        return "non-global address"
    return None


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    candidate = host.split("%", 1)[0]
    try:
        return ipaddress.ip_address(candidate)
    except ValueError:
        return None


def validate_outbound_url(
    url: str,
    *,
    allow_private: bool = False,
    resolve_dns: bool = True,
    resolver: HostResolver | None = None,
) -> str:
    """Validate an outbound HTTP(S) target URL against SSRF and syntax pitfalls.

    Enforces ``http``/``https`` schemes, rejects whitespace, control characters,
    shell interpolation (``${...}``), and embedded userinfo (``user:pass@host``),
    and by default blocks loopback, RFC1918 private, link-local (including cloud
    metadata ``169.254.169.254`` and ``fe80::/10``), multicast, unspecified,
    reserved, non-global, and IPv4-mapped IPv6 addresses.
    """
    if not url or any(ch.isspace() for ch in url):
        raise ValueError("target URL must not be empty or contain whitespace")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in url):
        raise ValueError("target URL must not contain control characters")
    if "${" in url:
        raise ValueError("target URL must not contain shell variable interpolation ('${...}')")

    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES:
        raise ValueError(f"target URL must use http:// or https:// scheme, got {url!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("target URL must not contain embedded userinfo (user:pass@host)")

    hostname = parsed.hostname
    if not hostname:
        raise ValueError(f"target URL must include a valid host, got {url!r}")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"target URL contains an invalid port: {exc}") from exc

    if allow_private:
        return url

    normalized_host = hostname.lower().rstrip(".")
    if normalized_host == "localhost" or normalized_host.endswith(".localhost"):
        raise ValueError(
            f"target URL host {hostname!r} is a loopback address; "
            "pass --allow-private-targets to allow private or loopback targets"
        )

    literal_ip = _parse_ip_literal(hostname)
    if literal_ip is not None:
        reason = _describe_blocked_ip(literal_ip)
        if reason is not None:
            raise ValueError(
                f"target URL IP {literal_ip} is blocked ({reason}); "
                "pass --allow-private-targets to allow private or loopback targets"
            )
        return url

    if resolve_dns:
        effective_port = port if port is not None else (443 if scheme == "https" else 80)
        resolve_fn = resolver if resolver is not None else _default_host_resolver
        try:
            records = resolve_fn(hostname, effective_port)
        except socket.gaierror:
            return url
        for record in records:
            sockaddr = record[4]
            resolved_ip = _parse_ip_literal(str(sockaddr[0]))
            if resolved_ip is None:
                continue
            reason = _describe_blocked_ip(resolved_ip)
            if reason is not None:
                raise ValueError(
                    f"target URL host {hostname!r} resolved to blocked IP {resolved_ip} "
                    f"({reason}); pass --allow-private-targets to allow private or loopback targets"
                )

    return url


def validate_credential_hook(name: str) -> str:
    """Validate that ``credential_hook`` is an allowlisted environment variable name.

    Enforces valid identifier syntax (``^[A-Za-z_][A-Za-z0-9_]*$``) and restricts
    names to :data:`ALLOWED_CREDENTIAL_HOOK_NAMES` or a prefix in
    :data:`ALLOWED_CREDENTIAL_HOOK_PREFIXES` so untrusted manifests cannot read
    arbitrary host secrets such as ``AWS_SECRET_ACCESS_KEY`` or ``GITHUB_TOKEN``.
    """
    if not _CREDENTIAL_HOOK_RE.fullmatch(name):
        raise ValueError(
            "credential_hook must be a valid environment variable name "
            "(matching ^[A-Za-z_][A-Za-z0-9_]*$), never a literal secret or '${VAR}' expression"
        )
    if name in ALLOWED_CREDENTIAL_HOOK_NAMES or any(
        name.startswith(prefix) and len(name) > len(prefix)
        for prefix in ALLOWED_CREDENTIAL_HOOK_PREFIXES
    ):
        return name
    allowed_names = ", ".join(sorted(ALLOWED_CREDENTIAL_HOOK_NAMES))
    allowed_prefixes = ", ".join(f"{prefix}*" for prefix in ALLOWED_CREDENTIAL_HOOK_PREFIXES)
    raise ValueError(
        f"credential_hook {name!r} is not allowlisted; use one of {allowed_names} "
        f"or a variable matching {allowed_prefixes}"
    )


def _normalized_origin(url: str) -> tuple[str, str, int]:
    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower().rstrip(".")
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    return (scheme, host, port)


def is_custom_base_url(base_url: str | None, *, default_base_url: str) -> bool:
    """Return ``True`` when ``base_url`` points to a different origin than ``default_base_url``."""
    if base_url is None:
        return False
    return _normalized_origin(base_url) != _normalized_origin(default_base_url)
