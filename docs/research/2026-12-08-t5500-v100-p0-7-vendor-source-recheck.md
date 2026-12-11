# T5500 and V100 P0.7 vendor-source recheck

- **Date:** 2026-12-08
- **Status:** Research; P0.7 remains blocked pending identification and review of the installed power and cooling path.
- **Scope:** First-party Dell and NVIDIA documentation. No hardware changes or GPU tests were performed for this note.

## Confirmed from vendor sources

- Dell specifies two native Gen2 PCIe x16 graphics slots in the T5500, each supporting graphics cards up to **150 W**. Dell's T5500 platform PSU specification is **875 W**. These are platform design specifications; the PSU specification does not identify the actual PSU installed in this host or certify an aftermarket carrier and its wiring. ([Dell T5500/T7500 Technical Guide, graphics slots](https://i.dell.com/sites/doccontent/business/solutions/engineering-docs/en/Documents/Precision-T7500-T5500-Technical-Guide.pdf#page=7); [power supply](https://i.dell.com/sites/doccontent/business/solutions/engineering-docs/en/Documents/Precision-T7500-T5500-Technical-Guide.pdf#page=34))
- Dell's T5500 specification sheet independently states support for two PCIe x16 Gen2 graphics cards up to **150 W** and lists the period's supported card options, including Tesla C1060; it does not list V100. ([Dell Precision T5500 specification sheet, p. 2](https://i.dell.com/sites/csdocuments/Shared-Content_data-Sheets_Documents/en/aa/dell_precision_t5500_specsheet.pdf#page=2))
- NVIDIA distinguishes V100 PCIe from V100 SXM2: PCIe is a full-height/full-length card with a **250 W** maximum, while SXM2 is a different form factor with a **300 W** maximum. Both are listed with passive thermal solutions. ([NVIDIA Tesla V100 datasheet, p. 1](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet-letter-fnl-web.pdf#page=1))
- NVIDIA documents GPU instantaneous power as the last measured board draw, and distinguishes the current power ceiling enforced by the power-management algorithm from a power limit requested by software. This documents the meanings of those fields; it does not explain the particular 188 W sample or establish the behavior of this host's carrier and power path. ([NVIDIA `nvidia-smi` documentation, GPU power readings](https://docs.nvidia.com/deploy/nvidia-smi/index.html#gpu-power-readings))

## Facts about this system and unresolved points

The existing host evidence identifies the installed devices as V100 SXM2 modules behind PCIe root ports, while the exact carrier, installed PSU model, auxiliary-power cabling, and airflow arrangement remain unidentified. Dell's 875 W rating is therefore not evidence that this particular assembly has a validated 300 W-per-module power path. The user's statement that cooling is adequate is recorded separately in the existing safety note; it is not established by these vendor specifications.

The recorded software limit is 150 W, and one prior `nvidia-smi dmon` sample showed 188 W. That sample is above the reported limit and remains an unresolved telemetry/power-control discrepancy. The vendor definitions alone cannot tell whether it reflects sampling/field semantics, a transient, or a limit that was not enforced as expected. Do not treat the configured/requested value as independent proof of a hard electrical ceiling, and do not discard the 188 W reading.

## Implications for P0.7

The T5500's documented 150 W graphics-slot envelope and the V100 SXM2's 300 W module specification describe materially different configurations. The T5500 documentation covers PCIe graphics cards, not an unidentified SXM2 carrier assembly. Software limiting to 150 W does not resolve the missing physical integration evidence or the anomalous 188 W sample. Keep the existing cap unchanged; P0.7 cannot be closed from these vendor documents. The carrier and its manufacturer power/cooling specification, installed PSU label/model, power cabling/source, and passive-module airflow still require evidence and review before any claim of sustained-load or dual-GPU safety.

## Link check

All four linked first-party documents were opened directly on 2026-12-08. The Dell PDFs expose the cited 150 W slot and 875 W platform specifications; the NVIDIA datasheet exposes the PCIe/SXM2 form-factor, power, and thermal-solution comparison; NVIDIA's live documentation exposes the power-field definitions. The older Dell and NVIDIA PDFs are product-era specification sheets, so they define the documented platform envelope and should not be read as certification of the current modified system.
