# Artifact compatibility validator v1

**Status:** proposed contract (P1-07). This document defines how the runtime validates that a model artifact is compatible with the runtime's declared capabilities and the requested backend. It is a design artifact: no `llm.asm` runtime consumes it yet. It builds on the existing [model manifest schema](model-manifest-v1.md), [architecture capability schema](architecture-capability-v1.md), and [backend dispatch contract](backend-dispatch-fallback-v1.md).

## Validation steps

1. **Manifest schema check:** the model manifest is validated against the [model manifest schema](model-manifest-v1.schema.json). Invalid manifests fail closed.
2. **Capability descriptor check:** the manifest references an architecture capability descriptor. The descriptor is validated against the [architecture capability schema](architecture-capability-v1.schema.json). Invalid descriptors fail closed.
3. **Backend capability check:** the runtime checks the capability descriptor against its declared capabilities (see [backend dispatch contract](backend-dispatch-fallback-v1.md)). A partial match fails closed.
4. **Tensor descriptor check:** if the manifest includes tensor descriptors, each descriptor is validated for offset alignment, registry block size, and shape consistency (see [model manifest schema](model-manifest-v1.md#field-rules)). Invalid descriptors fail closed.
5. **Tokenizer/template check:** the manifest's tokenizer and chat-template hashes are checked against the runtime's pinned tokenizer/template. A mismatch fails closed.
6. **Quantization check:** the manifest's quantization type is checked against the runtime's supported quantization types. An unsupported type fails closed.

## Failure modes

- **Schema violation:** the manifest or capability descriptor does not match the schema. The validator reports the first schema error and fails.
- **Capability mismatch:** the capability descriptor requires an operator, tensor type, or layout that the backend does not support. The validator reports the first missing item and fails.
- **Tensor descriptor violation:** a tensor descriptor has a misaligned offset, a registry block size mismatch, or an invalid shape. The validator reports the first violation and fails.
- **Tokenizer/template mismatch:** the manifest's tokenizer or template hash does not match the runtime's pinned hash. The validator reports the mismatch and fails.
- **Quantization mismatch:** the manifest's quantization type is not supported by the runtime. The validator reports the unsupported type and fails.

## Validation

This contract is validated by design review against the existing schemas and the atomic task register. No runtime tests are required at this stage; the contract is a planning artifact. Runtime enforcement will be tested when the validator is implemented.
