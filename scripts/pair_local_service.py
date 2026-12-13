#!/usr/bin/env python3
"""P7.15: Local-service pairing prototype.

Implements the pairing flow from docs/planning/2026-12-09-p7-15-local-service-pairing.md:
- Pairing code generation (6-8 digit alphanumeric, time-limited, one-time use)
- Token issuance (bearer token, 24h expiration, revocation)
- Capability discovery (mock service with advertised capabilities)

This is a prototype: no real mDNS/TLS/networking. The pairing flow is
exercised in-process so the protocol logic is testable without a network.
"""

from __future__ import annotations

import argparse
import json
import secrets
import string
import time
from dataclasses import dataclass, field


@dataclass
class PairingCode:
    code: str
    expires_at: float
    used: bool = False


@dataclass
class Token:
    token: str
    issued_at: float
    expires_at: float
    revoked: bool = False


@dataclass
class PairingService:
    """In-process pairing service prototype."""

    code_ttl_seconds: float = 600.0  # 10 minutes
    token_ttl_seconds: float = 86400.0  # 24 hours
    _codes: dict[str, PairingCode] = field(default_factory=dict)
    _tokens: dict[str, Token] = field(default_factory=dict)
    capabilities: dict = field(
        default_factory=lambda: {
            "api_version": "1.0.0",
            "models": ["qwen3-0.6b-q8_0"],
            "backends": ["cpu"],
            "features": ["inference", "tokenize"],
        }
    )

    def generate_pairing_code(self, length: int = 6) -> str:
        """Generate a time-limited, one-time pairing code."""
        if not 4 <= length <= 12:
            raise ValueError("code length must be 4-12")
        alphabet = string.ascii_uppercase + string.digits
        # Exclude ambiguous characters for user-friendliness.
        alphabet = alphabet.replace("O", "").replace("I", "").replace("L", "")
        code = "".join(secrets.choice(alphabet) for _ in range(length))
        self._codes[code] = PairingCode(
            code=code,
            expires_at=time.time() + self.code_ttl_seconds,
        )
        return code

    def validate_pairing_code(self, code: str) -> bool:
        """Validate and consume a pairing code (one-time use)."""
        entry = self._codes.get(code)
        if entry is None:
            return False
        if entry.used:
            return False
        if time.time() > entry.expires_at:
            del self._codes[code]
            return False
        entry.used = True
        return True

    def issue_token(self) -> str:
        """Issue a bearer token after successful pairing."""
        token = secrets.token_urlsafe(32)
        now = time.time()
        self._tokens[token] = Token(
            token=token,
            issued_at=now,
            expires_at=now + self.token_ttl_seconds,
        )
        return token

    def validate_token(self, token: str) -> bool:
        """Validate a bearer token (checks expiration and revocation)."""
        entry = self._tokens.get(token)
        if entry is None:
            return False
        if entry.revoked:
            return False
        if time.time() > entry.expires_at:
            del self._tokens[token]
            return False
        return True

    def revoke_token(self, token: str) -> bool:
        """Revoke a token. Returns True if the token existed."""
        entry = self._tokens.get(token)
        if entry is None:
            return False
        entry.revoked = True
        return True

    def pair(self, code: str) -> str | None:
        """Full pairing flow: validate code, issue token. Returns token or None."""
        if not self.validate_pairing_code(code):
            return None
        return self.issue_token()

    def discover_capabilities(self, token: str) -> dict | None:
        """Capability discovery: requires a valid token."""
        if not self.validate_token(token):
            return None
        return self.capabilities


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P7.15 pairing prototype demo.")
    parser.add_argument("--demo", action="store_true", help="Run the pairing flow demo")
    args = parser.parse_args(argv)

    if not args.demo:
        parser.print_help()
        return 0

    service = PairingService()
    code = service.generate_pairing_code()
    print(f"Pairing code: {code}")

    token = service.pair(code)
    if token is None:
        print("Pairing failed (code invalid or expired)")
        return 1
    print(f"Token issued: {token[:16]}...")

    # One-time use: second attempt fails.
    assert service.pair(code) is None, "code must be one-time use"

    caps = service.discover_capabilities(token)
    print(f"Capabilities: {json.dumps(caps, indent=2)}")

    # Revocation.
    assert service.revoke_token(token)
    assert service.discover_capabilities(token) is None
    print("Token revoked; discovery now denied.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
