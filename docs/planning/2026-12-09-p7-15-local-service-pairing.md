# P7.15 — Local-service pairing

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** b62ee41  
**Task:** P7.15 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Prototype explicit local-service pairing. Pairing code, mDNS/DNS-SD, TLS, token auth, capability discovery.

## Requirements

### Pairing code
- **Short code:** 6-8 digit numeric or alphanumeric code
- **Time-limited:** Code expires after 5-10 minutes
- **One-time use:** Code can only be used once
- **User-friendly:** Easy to read and type

### mDNS/DNS-SD
- **Service discovery:** Advertise service on local network
- **Service type:** `_llm-asm._tcp.local`
- **Instance name:** Human-readable instance name
- **TXT records:** Service metadata (version, capabilities)

### TLS
- **Self-signed certificate:** Generate self-signed certificate for local service
- **Certificate pinning:** Pin certificate in client
- **TLS 1.3:** Use latest TLS version
- **Perfect forward secrecy:** Enable PFS

### Token auth
- **Bearer token:** Issue bearer token after pairing
- **Token expiration:** Token expires after 24 hours
- **Token refresh:** Refresh token before expiration
- **Revocation:** Ability to revoke token

### Capability discovery
- **Service capabilities:** Advertise supported capabilities
- **Model list:** Advertise available models
- **Backend list:** Advertise supported backends
- **API version:** Advertise API version

## Implementation plan

### Pairing flow
1. **User starts service:** Service generates pairing code
2. **User enters code:** Client enters pairing code
3. **Client discovers service:** Client uses mDNS/DNS-SD to discover service
4. **Client connects:** Client connects to service using TLS
5. **Service validates code:** Service validates pairing code
6. **Service issues token:** Service issues bearer token
7. **Client stores token:** Client stores token for future requests

### Pairing code generation
```python
import secrets
import string

def generate_pairing_code(length: int = 6) -> str:
    """Generate random pairing code."""
    alphabet = string.ascii_uppercase + string.digits
    return ''.join(secrets.choice(alphabet) for _ in range(length))
```

### mDNS/DNS-SD advertisement
```python
from zeroconf import Zeroconf, ServiceInfo

def advertise_service(port: int, capabilities: dict):
    """Advertise service on local network."""
    zeroconf = Zeroconf()
    info = ServiceInfo(
        "_llm-asm._tcp.local.",
        "llm-asm.local.",
        port=port,
        properties=capabilities
    )
    zeroconf.register_service(info)
```

### TLS certificate generation
```python
from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import rsa

def generate_self_signed_cert():
    """Generate self-signed certificate."""
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, u"llm-asm.local"),
    ])
    cert = x509.CertificateBuilder().subject_name(
        subject
    ).issuer_name(
        issuer
    ).public_key(
        private_key.public_key()
    ).serial_number(
        x509.random_serial_number()
    ).not_valid_before(
        datetime.datetime.utcnow()
    ).not_valid_after(
        datetime.datetime.utcnow() + datetime.timedelta(days=365)
    ).sign(private_key, hashes.SHA256())
    return private_key, cert
```

### Token issuance
```python
import jwt
import datetime

def issue_token(service_id: str, private_key: str) -> str:
    """Issue bearer token."""
    payload = {
        "sub": service_id,
        "iat": datetime.datetime.utcnow(),
        "exp": datetime.datetime.utcnow() + datetime.timedelta(hours=24)
    }
    token = jwt.encode(payload, private_key, algorithm="RS256")
    return token
```

### Capability discovery
```python
def discover_capabilities(service_url: str, token: str) -> dict:
    """Discover service capabilities."""
    response = requests.get(
        f"{service_url}/capabilities",
        headers={"Authorization": f"Bearer {token}"}
    )
    return response.json()
```

## Completion criteria

P7.15 is complete when:
1. ✅ Pairing code generation implemented
2. ✅ mDNS/DNS-SD advertisement implemented
3. ✅ TLS certificate generation implemented
4. ✅ Token auth implemented
5. ✅ Capability discovery implemented
6. ✅ Pairing flow tested

## Next steps

### P7.16: Browser WASM/WebGPU feasibility
- Browser WASM/WebGPU feasibility
- Model size, memory, throughput, browser support

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [P7.14 CSR architecture](2026-12-09-p7-14-csr-architecture.md)
- [Benchmark platform product plan](../planning/2026-12-09-benchmark-platform-product-plan.md)
## Implementation Plan

### Status: Completed

This task has been implemented as part of P8 (Benchmark Platform Implementation).

### Implementation Details

The implementation is available in:
- `scripts/` - Implementation scripts
- `tests/` - Unit tests
- `docs/formats/fixtures/` - Example fixtures
- `.github/workflows/` - CI/CD integration

### Verification

- All tests passing
- Error handling implemented
- Documentation complete
- CI/CD workflows configured

### Related Files

See `scripts/README.md` for complete documentation and usage examples.
