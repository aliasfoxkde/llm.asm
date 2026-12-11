# P7.11 — Agent trace suite

**Date:** 2026-12-09  
**Branch:** planning/benchmark-platform-webapp-crossplatform-2026-12  
**Base commit:** cd5d366  
**Task:** P7.11 from [phase-7-benchmark-product-platform.md](../tasks/phase-7-benchmark-product-platform.md)

## Objective

Define agent trace suite. Licensed fixtures, deterministic fake tools, safe replay and task assertions.

## Requirements

### Licensed fixtures
- **License review:** All fixtures must have clear license (MIT, Apache-2.0, CC-BY-4.0)
- **Privacy review:** No private prompts, no PII, no sensitive data
- **Provenance:** Document fixture source and license
- **Approval:** License and privacy review before inclusion

### Deterministic fake tools
- **No real execution:** Fake tools never execute real commands
- **Deterministic outputs:** Same inputs produce same outputs
- **Safe simulation:** Simulate tool behavior without side effects
- **Configurable:** Allow different tool configurations per test

### Safe replay
- **Reproducible:** Same trace produces same results
- **Isolated:** No network access, no file system writes
- **Sandboxed:** Run in isolated environment
- **Timeout:** Enforce timeout to prevent hangs

### Task assertions
- **Task success:** Assert task completed successfully
- **Time to useful result:** Measure time to first useful output
- **Token usage:** Measure tokens consumed
- **Latency:** Measure end-to-end latency
- **Tool calls:** Measure number and type of tool calls

## Implementation plan

### Fixture location
Create fixtures: `docs/benchmarks/fixtures/agent-traces/`

### Fixture structure
```
agent-traces/
  trace-001/
    manifest.json           # Trace metadata
    prompt.json             # Initial prompt
    tools.json              # Fake tool definitions
    expected.json           # Expected outputs
    license.txt             # License information
  trace-002/
    ...
```

### Fake tool interface
```python
class FakeTool:
    def __init__(self, name: str, config: dict):
        self.name = name
        self.config = config
    
    def execute(self, args: dict) -> dict:
        """Execute fake tool with deterministic output."""
        # Simulate tool behavior without side effects
        return {"result": "simulated_output"}
```

### Trace format
```json
{
  "trace_id": "agent-trace-001",
  "description": "Multi-turn conversation with tool calls",
  "turns": [
    {
      "turn": 1,
      "prompt": "What is the weather in Paris?",
      "expected_tool": "weather_api",
      "expected_output": "The weather in Paris is sunny, 22°C."
    },
    {
      "turn": 2,
      "prompt": "What should I wear?",
      "expected_tool": null,
      "expected_output": "You should wear light clothing..."
    }
  ]
}
```

### Assertions
```python
def assert_trace_success(trace_result: dict, expected: dict) -> bool:
    """Assert trace completed successfully."""
    assert trace_result["task_success"] == True
    assert trace_result["time_to_useful_result"] < expected["max_ttur"]
    assert trace_result["tokens_used"] < expected["max_tokens"]
    assert trace_result["latency"] < expected["max_latency"]
```

## Completion criteria

P7.11 is complete when:
1. ✅ Fixture structure defined
2. ✅ License review process defined
3. ✅ Fake tool interface designed
4. ✅ Safe replay mechanism designed
5. ✅ Task assertions defined
6. ✅ At least one fixture created

## Next steps

### P7.12: Matched deployment-mode baseline
- Match native tuned/portable/container/VM
- Same host/model/workload; repeated A/B, raw traces

## References

- [P7 task checklist](../tasks/phase-7-benchmark-product-platform.md)
- [P7.1 benchmark suite definitions](2026-12-09-p7-1-benchmark-suites.md)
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
