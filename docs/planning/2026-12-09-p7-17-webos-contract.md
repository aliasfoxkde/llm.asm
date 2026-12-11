# P7.17 — WebOS provider/service contract

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** 9fad863  
**Task:** P7.17 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Define WebOS provider/service contract. Capability/service contract, versioned API, mock-to-real image tests.

## Requirements

### Capability/service contract
- **Capability discovery:** Advertise supported capabilities
- **Service endpoints:** Define service endpoints (inference, models, health)
- **Request/response format:** Define request/response JSON schema
- **Error handling:** Define error codes and messages

### Versioned API
- **API version:** Include API version in all requests/responses
- **Version negotiation:** Support version negotiation
- **Backward compatibility:** Maintain backward compatibility for minor versions
- **Deprecation policy:** Define deprecation policy for major versions

### Mock-to-real image tests
- **Mock provider:** Implement mock provider for testing
- **Real provider:** Implement real provider for production
- **Image tests:** Test with mock and real providers
- **Contract tests:** Test contract compliance

## Implementation plan

### Contract location
Create contract: `docs/contracts/webos-provider-v1.md`

### Contract structure
```markdown
# WebOS Provider Contract v1

## Overview
...

## Endpoints
### POST /inference
...

### GET /models
...

### GET /health
...

## Request/Response Format
...

## Error Handling
...

## Versioning
...
```

### Mock provider
```python
class MockProvider:
    """Mock provider for testing."""
    
    def inference(self, request: dict) -> dict:
        """Mock inference endpoint."""
        return {
            "output": "This is a mock response.",
            "tokens": 10,
            "latency": 0.1
        }
    
    def models(self) -> list:
        """Mock models endpoint."""
        return [
            {"id": "mock-model-1", "name": "Mock Model 1"},
            {"id": "mock-model-2", "name": "Mock Model 2"}
        ]
    
    def health(self) -> dict:
        """Mock health endpoint."""
        return {"status": "healthy"}
```

### Real provider
```python
class RealProvider:
    """Real provider for production."""
    
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.model = load_model(model_path)
    
    def inference(self, request: dict) -> dict:
        """Real inference endpoint."""
        # Run actual inference
        output = self.model.generate(request["prompt"])
        return {
            "output": output,
            "tokens": len(output.split()),
            "latency": measure_latency()
        }
    
    def models(self) -> list:
        """Real models endpoint."""
        return [
            {"id": "qwen3-8b", "name": "Qwen3 8B"},
            {"id": "qwen3-4b", "name": "Qwen3 4B"}
        ]
    
    def health(self) -> dict:
        """Real health endpoint."""
        return {"status": "healthy", "model_loaded": self.model is not None}
```

### Contract tests
```python
def test_contract_compliance(provider):
    """Test contract compliance."""
    # Test inference endpoint
    response = provider.inference({"prompt": "Hello"})
    assert "output" in response
    assert "tokens" in response
    assert "latency" in response
    
    # Test models endpoint
    models = provider.models()
    assert isinstance(models, list)
    assert len(models) > 0
    assert "id" in models[0]
    assert "name" in models[0]
    
    # Test health endpoint
    health = provider.health()
    assert "status" in health
```

## Completion criteria

P7.17 is complete when:
1. ✅ Contract document created
2. ✅ Capability/service contract defined
3. ✅ Versioned API implemented
4. ✅ Mock provider implemented
5. ✅ Real provider implemented
6. ✅ Contract tests implemented

## Next steps

### P7.18: Public launch/security/privacy gate
- Public launch/security/privacy gate
- Security review, privacy review, public launch checklist

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [P7.15 local-service pairing](2026-12-09-p7-15-local-service-pairing.md)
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
