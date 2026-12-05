"""Pinned Inkling model-derived KV and recurrent state geometry."""

from __future__ import annotations

from dataclasses import dataclass

UINT32_MAX = (1 << 32) - 1


@dataclass(frozen=True)
class StateSlot:
    visit_index: int
    physical_layer: int
    state_slot: int
    attention_mode: str
    key_elements_per_token: int
    value_elements_per_token: int


@dataclass(frozen=True)
class InklingStateLayout:
    physical_layers: int
    cache_slots: int
    swa_slots: int
    full_attention_slots: int
    shortconv_cache_length: int
    max_shortconv_channels: int
    recurrent_elements_per_slot: int
    recurrent_f32_bytes_per_slot: int
    recurrent_f32_bytes_per_sequence: int
    base_kv_elements_per_cell: int
    swa_kv_elements_per_cell: int
    slots: tuple[StateSlot, ...]


def _positive_int(metadata: dict, key: str) -> int:
    value = metadata.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"{key} must be a positive integer")
    return value


def _layer_values(metadata: dict, key: str, count: int) -> list[int]:
    values = metadata.get(key)
    if not isinstance(values, list) or len(values) != count:
        raise ValueError(f"{key} must contain one value per physical layer")
    if any(type(value) is not int or value <= 0 for value in values):
        raise ValueError(f"{key} values must be positive integers")
    return values


def build_state_layout(metadata: dict, visits) -> InklingStateLayout:
    """Derive per-visit state shapes without allocating model/runtime memory."""
    physical_layers = _positive_int(metadata, "inkling2_loop.block_count")
    embedding = _positive_int(metadata, "inkling2_loop.embedding_length")
    cache_length = _positive_int(metadata, "inkling2_loop.shortconv.l_cache")
    if not 2 <= cache_length <= 64:
        raise ValueError("short-convolution cache length is outside upstream limits")

    heads_kv = _layer_values(metadata, "inkling2_loop.attention.head_count_kv", physical_layers)
    pattern = metadata.get("inkling2_loop.attention.sliding_window_pattern")
    if (not isinstance(pattern, list) or len(pattern) != physical_layers
            or any(type(value) is not bool for value in pattern)):
        raise ValueError("sliding-window pattern must contain one boolean per physical layer")

    def dimensions(key: str) -> list[int]:
        values = metadata.get(f"inkling2_loop.attention.{key}")
        if type(values) is int:
            values = [values] * physical_layers
        if (not isinstance(values, list) or len(values) != physical_layers
                or any(type(value) is not int or value <= 0 for value in values)):
            raise ValueError(f"attention {key} must be positive and cover every layer")
        return values

    full_key = dimensions("key_length")
    full_value = dimensions("value_length")
    swa_key = dimensions("key_length_swa")
    swa_value = dimensions("value_length_swa")
    if full_key != full_value or swa_key != swa_value:
        raise ValueError("Inkling state layout requires matching key/value head dimensions")

    if len(visits) != 48 or len({visit.state_slot for visit in visits}) != len(visits):
        raise ValueError("state layout requires the validated 48-visit isolated-slot plan")
    if any(not 0 <= visit.physical_layer < physical_layers for visit in visits):
        raise ValueError("visit references a physical layer outside the model")

    slots = []
    channels_max = 0
    for visit in visits:
        layer = visit.physical_layer
        head_dim = swa_key[layer] if pattern[layer] else full_key[layer]
        key_dim = heads_kv[layer] * head_dim
        value_dim = heads_kv[layer] * head_dim
        if key_dim > UINT32_MAX or value_dim > UINT32_MAX:
            raise ValueError("per-layer attention dimensions exceed upstream integer limits")
        channels = 2 * key_dim + 2 * embedding
        channels_max = max(channels_max, channels)
        slots.append(StateSlot(
            visit_index=visit.visit_index,
            physical_layer=layer,
            state_slot=visit.state_slot,
            attention_mode="swa" if pattern[layer] else "full",
            key_elements_per_token=key_dim,
            value_elements_per_token=value_dim,
        ))

    recurrent_elements = channels_max * (cache_length - 1)
    if recurrent_elements > UINT32_MAX:
        raise ValueError("convolution recurrent state exceeds upstream integer limit")
    swa_slots = [slot for slot in slots if slot.attention_mode == "swa"]
    full_slots = [slot for slot in slots if slot.attention_mode == "full"]
    base_kv = sum(slot.key_elements_per_token + slot.value_elements_per_token
                  for slot in full_slots)
    swa_kv = sum(slot.key_elements_per_token + slot.value_elements_per_token
                 for slot in swa_slots)
    bytes_per_slot = recurrent_elements * 4  # upstream model.cpp selects F32 R state
    return InklingStateLayout(
        physical_layers=physical_layers,
        cache_slots=len(slots),
        swa_slots=len(swa_slots),
        full_attention_slots=len(full_slots),
        shortconv_cache_length=cache_length,
        max_shortconv_channels=channels_max,
        recurrent_elements_per_slot=recurrent_elements,
        recurrent_f32_bytes_per_slot=bytes_per_slot,
        recurrent_f32_bytes_per_sequence=bytes_per_slot * len(slots),
        base_kv_elements_per_cell=base_kv,
        swa_kv_elements_per_cell=swa_kv,
        slots=tuple(slots),
    )


def resolve_kv_cache_cells(layout: InklingStateLayout, *, kv_size: int,
                           n_swa: int, n_seq_max: int, n_ubatch: int,
                           unified: bool, swa_full: bool = False) -> tuple[int, int]:
    """Apply the pinned upstream ISWA capacity rule for a chosen context."""
    for name, value in (("kv_size", kv_size), ("n_swa", n_swa),
                        ("n_seq_max", n_seq_max), ("n_ubatch", n_ubatch)):
        if type(value) is not int or value <= 0 or value > UINT32_MAX:
            raise ValueError(f"{name} must be a positive uint32")
    if type(unified) is not bool or type(swa_full) is not bool:
        raise ValueError("unified and swa_full must be booleans")
    swa_sequences = n_seq_max if unified else 1
    if n_swa > (UINT32_MAX - n_ubatch) // swa_sequences:
        raise ValueError("sliding-window cache capacity overflows uint32")
    requested_swa = n_swa * swa_sequences + n_ubatch
    if swa_full:
        swa_cells = kv_size
    else:
        unpadded = min(kv_size, requested_swa)
        if unpadded > UINT32_MAX - 255:
            raise ValueError("padded sliding-window cache capacity overflows uint32")
        swa_cells = (unpadded + 255) // 256 * 256
    return kv_size, swa_cells
