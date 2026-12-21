# A-02: Audit OpenCodifier rules, deterministic operations and false-positive behavior

**Completed:** 2026-12-21
**Task:** A-02 from Phase A (Adaptive Inference Controller and retrieval routing)
**Prerequisite:** None

## Objective

Audit OpenCodifier rules, deterministic operations and false-positive behavior to create a supported/unsupported operation list and gold set.

## OpenCodifier integration model

**From `docs/architecture/2026-12-adaptive-inference-controller.md`:**

OpenCodifier is an optional upstream deterministic decision substrate, not a required model wrapper. Integrate through a versioned request/result contract:
- Normalize task intent and typed arguments
- Evaluate bounded rules/state machines/exact operations
- Use exact caches and known tool schemas
- Narrow task/domain and retrieve candidate context
- Return Exact, Bounded or Escalate with evidence and policy version

**Key principle:** OpenCodifier is a router/prior, not a proof that a task is easy or an answer is correct. Exact deterministic cases must be backed by explicit procedures.

## Supported operations (good bypass candidates)

### 1. Native arithmetic
- Exact integer/float arithmetic
- Deterministic mathematical operations
- Fixed-precision calculations
- **Evidence required:** Explicit arithmetic procedure, not model confidence

### 2. Deterministic transforms
- Fixed-format serialization
- Schema validation
- Known tool routing
- Exact cache hits
- **Evidence required:** Deterministic procedure with verifiable output

### 3. Bounded rules/state machines
- Fixed decision trees
- Deterministic state transitions
- Rule-based classification with explicit conditions
- **Evidence required:** Bounded rule set with exhaustive coverage

### 4. Exact cache/schema lookups
- Validated cache hits with exact key match
- Schema validation against known schemas
- Known tool dispatch with typed arguments
- **Evidence required:** Cache/schema identity match, not similarity

## Unsupported operations (must reach model)

### 1. Ambiguous intent
- Unclear task specification
- Multiple valid interpretations
- Missing required arguments
- **Fallback:** General target profile

### 2. Novel coding
- Unseen code patterns
- Complex algorithmic problems
- Multi-file refactoring
- **Fallback:** General target profile

### 3. Multi-hop reasoning
- Chain-of-thought required
- Intermediate steps needed
- Sequential dependencies
- **Fallback:** General target profile with appropriate loop depth

### 4. Creative generation
- Open-ended text generation
- Creative writing
- Brainstorming
- **Fallback:** General target profile

### 5. Unverified factual synthesis
- Novel factual claims
- Contradictory evidence
- Uncertain knowledge
- **Fallback:** Retrieval route with evidence, or escalate

## False-positive behavior

**Critical risk:** High classifier confidence is not an exact result. Never label model output exact merely because its confidence is high.

**False bypass scenarios:**
1. **Ambiguous task classified as exact:** Model output labeled "exact" when task requires reasoning
2. **Novel coding classified as deterministic:** Unseen pattern treated as known operation
3. **Multi-hop reasoning classified as simple:** Chain requiring intermediate steps treated as single-step
4. **Creative generation classified as factual:** Open-ended generation treated as factual lookup
5. **Unverified synthesis classified as cached:** Novel claim treated as cache hit

**Mitigation:**
- Run in shadow mode first
- Compare decisions with target-model execution on labelled held-out set
- Measure false bypasses and quality loss before allowing real bypass
- Keep always-available target fallback
- Penalize false-simple errors more heavily than unnecessary extra compute

## Gold set requirements

**From `docs/caffeine/POC_AND_BENCHMARK_PLAN.md`:**

First compare:
- One fixed general profile
- Simple deterministic task rules
- OpenCodifier classification with confidence and abstention
- Routed profiles with a general fallback

**Metrics to record:**
- Confusion matrix
- Abstention rate
- Route-level quality
- Per-route wall time
- Total system wall time including classification and adapter-load costs

**Gold set composition:**
- Exact arithmetic tasks (should bypass)
- Schema validation tasks (should bypass)
- Known tool dispatch tasks (should bypass)
- Ambiguous intent tasks (should not bypass)
- Novel coding tasks (should not bypass)
- Multi-hop reasoning tasks (should not bypass)
- Creative generation tasks (should not bypass)
- Unverified factual tasks (should not bypass)

## Decision ladder

**From AIC architecture:**

Request normalization/policy → exact deterministic route/cache → structured, lexical or Engram retrieval → task/domain/complexity estimate → target profile and loop depth → compatible aligned drafter/speculative policy → authoritative target execution and verification → post-task telemetry/feedback.

**Route classes:**
- **Exact:** Result established by defined exact procedure with appropriate evidence
- **Retrieve:** Answer from versioned knowledge/memory record with provenance and retrieval score
- **Model:** Target inference with selected profile
- **Escalate:** Insufficient confidence, high complexity, unsupported operation, contradiction or failed verifier
- **Refuse/defer:** Policy or compatibility disallows execution

## Implementation status

**Current state:** No runtime implementation is claimed. This is a proposed control-plane architecture.

**Next steps:**
1. Define versioned AIC decision/result schema and policy trace (A-01)
2. Run OpenCodifier in shadow mode against target execution (A-03)
3. Implement exact cache/schema/arithmetic/tool-routing benchmark harness (A-04)
4. Train/calibrate low-cost task complexity classifier (A-05)

## Evidence

- Architecture doc: `docs/architecture/2026-12-adaptive-inference-controller.md`
- Caffeine architecture: `docs/caffeine/ARCHITECTURE.md`
- Caffeine benchmark plan: `docs/caffeine/POC_AND_BENCHMARK_PLAN.md`
- Agent handoff: `docs/planning/2026-12-agent-handoff.md`

## Limitations

- **No OpenCodifier implementation:** This audit documents the integration model, not an existing implementation
- **No gold set:** Gold set requirements documented, but not yet constructed
- **No shadow mode results:** Shadow mode comparison not yet run
- **No false-positive measurements:** False bypass rates not yet measured

## Next task

A-01: Define versioned AIC decision/result schema and policy trace (requires P1-04)
