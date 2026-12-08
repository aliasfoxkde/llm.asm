# Runtime profile bundle v1

`scripts/runtime_profile_bundle.py export` packages a selected P5 Automatic recommendation with the exact calibration JSON bytes, their SHA-256 digests, hardware and model fingerprints, model/runtime binary identities, config, source revision and bundle digest. This makes the evidence auditable and replayable; it does not make measurements portable across different hardware or artifacts.

`import` verifies the bundle and every embedded capture, compares the current hardware/model fingerprints and local model/runtime binary hashes, and reruns capability, visibility and physical-gate checks. A changed capability environment or a different selected profile returns `ineligible`. A moved model file is accepted only when its contents still match the config hash. Import only prints a suggested config; it never applies settings or launches inference.

Example:

```sh
python3 scripts/runtime_profile_bundle.py export \
  --config runtime-config.json --hardware hardware.json \
  --model-fingerprint model.json --calibration calibration.json \
  --cpu-binary build/asm-llm-safe --gpu-binary build/asm-llm-gpu-volta \
  --source-revision "$(git rev-parse HEAD)" > profile-bundle.json

python3 scripts/runtime_profile_bundle.py import \
  --bundle profile-bundle.json --hardware hardware.json \
  --model-fingerprint model.json --model-file /models/model.asmbin \
  --cpu-binary build/asm-llm-safe --gpu-binary build/asm-llm-gpu-volta
```

Supply a physical-gate JSON object and GPU UUID visibility arguments when validating a GPU profile. The bundle records only the gate attestations supplied at export; it does not independently establish physical safety. Schema files: [bundle](runtime-profile-bundle-v1.schema.json), [import result](runtime-profile-import-v1.schema.json).
