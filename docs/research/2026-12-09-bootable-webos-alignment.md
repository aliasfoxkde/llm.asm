# Bootable AI-native WebOS alignment

**Reviewed:** 2026-12-09. **Related project:** [ArtCraft-WebOS](https://github.com/aliasfoxkde/ArtCraft-WebOS). **Status:** future direction; not an llm.asm feature or current WebOS implementation.

## Product hierarchy

The long-term WebOS is an **installable, bootable operating system**. A user obtains signed ISO media, boots a live environment, installs WebOS onto local storage and boots directly on that hardware. WebOS owns host-level device and system-service lifecycle. This is the intended full-product deployment.

Browser/PWA is a parallel option for zero-install trial, secondary client, remote access and cross-device use. It is not the full-product deployment recommendation and cannot access the installed OS's privileged hardware/control plane.

The current ArtCraft-WebOS repo is an experimental browser desktop. Its immediate browser/PWA productivity MVP remains the near-term gate; the installed OS is long-range scope.

## Relationship to llm.asm

llm.asm is a local inference engine that can be one user-space provider managed by WebOS. It is not the OS kernel, bootloader, installer, driver model or system service manager.

- WebOS discovers hardware, manages OS services and system policy.
- llm.asm probes supported CPU/GPU capabilities, checks model/operator eligibility and executes inference.
- WebOS may orchestrate llm.asm and other CPU/GPU/NPU providers under user-visible policy.
- One installed machine should run models and agent workflows locally without a separately provisioned inference server.
- Remote/LAN providers are optional and explicit.
- Browser UI pairs only through explicit permission contracts.

## Hardware and performance

Maintain an inventory of CPU ISA/topology/NUMA, RAM, GPU/NPU identity/driver/API/features/memory/interconnect, storage, IOMMU and accessible power/thermal sensors. System policy may tune affinity/cpuset, memory placement, queues, device residency, background work and inference priority. Invasive CPU/IRQ isolation or accelerator power/clock controls are opt-in, reversible and safety-gated. Some hardware does not expose safe controls.

## OS architecture

Start from a proven Linux distro/kernel/driver stack and produce a reproducible signed image/ISO. Compare Fedora Atomic/OSTree-style updates with NixOS declarative configuration/generations. Do not start with a custom kernel or replacement drivers. Custom kernel/scheduler/device services need a demonstrated requirement and isolated prototype.

A full OS requires UEFI/Secure Boot strategy, bootloader, kernel/initramfs, drivers/firmware, init/services, graphics/input/audio/network, installer/partitioning/encryption, update signing, atomic update/rollback, recovery media, hardware matrix, data migration and security maintenance.

Keep LLM inference in least-privilege user-space services. OS manages resources through kernel interfaces and supported drivers; models do not execute in kernel space.

## Modes

1. Installed WebOS: recommended full-product use; ISO install to physical hardware.
2. Live ISO: evaluate hardware, try, recover/install; persistence explicit.
3. Browser/PWA: secondary zero-install UI/client; no privileged system ownership.
4. WASM apps/components: portable package with explicit WASI/host imports; not a replacement for native drivers.
5. Native llm.asm on another OS: current and transitional use.
6. Remote endpoint: optional, explicitly selected; never hidden.

## Benchmark implications

Separate general-host Native/Direct Host, installed WebOS, live ISO, browser WebGPU, browser WASM, container/VM and remote cohorts. Measure OS gains against a reference Linux distro on same hardware/model/runtime/build/workload/kernel-driver where possible, thermals and power limits.

WebOS owns its full boot/install/system roadmap. llm.asm defines only inference provider and benchmark contracts.
