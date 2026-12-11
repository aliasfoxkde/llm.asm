#include "inkling_moe_dispatch.h"

#include <stddef.h>
#include <string.h>

static int mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0 && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}

int inkling_moe_build_dispatch(const int32_t *expert_ids,
                                uint64_t expert_count,
                                uint64_t selection_count,
                                uint64_t token_count,
                                uint64_t output_width,
                                inkling_moe_route *routes,
                                uint64_t route_capacity,
                                uint64_t *group_offsets,
                                uint64_t group_offsets_capacity,
                                uint64_t *active_route_count,
                                uint64_t *inactive_route_count) {
    uint64_t slots, offsets_needed, active = 0, inactive = 0, pos = 0;
    if (!expert_ids || !group_offsets || !active_route_count ||
        !inactive_route_count ||
        !selection_count || !token_count || !output_width ||
        expert_count > INT32_MAX ||
        !mul_u64(selection_count, token_count, &slots) ||
        !mul_u64(1, expert_count + 1, &offsets_needed) ||
        group_offsets_capacity < offsets_needed) return 1;

    for (uint64_t s = 0; s < slots; ++s) {
        int32_t id = expert_ids[s];
        if (id < -1 || (id >= 0 && (uint64_t)id >= expert_count)) return 2;
        if (id < 0) inactive++;
        else active++;
    }
    if (active > route_capacity || (active && !routes)) return 3;

    for (uint64_t expert = 0; expert < expert_count; ++expert) {
        group_offsets[expert] = pos;
        for (uint64_t token = 0; token < token_count; ++token) {
            for (uint64_t selection = 0; selection < selection_count; ++selection) {
                uint64_t slot = token * selection_count + selection;
                if (expert_ids[slot] != (int32_t)expert) continue;
                uint64_t output_offset;
                if (!mul_u64(slot, output_width, &output_offset)) return 4;
                routes[pos++] = (inkling_moe_route){
                    (int32_t)expert, token, selection, slot, output_offset
                };
            }
        }
    }
    group_offsets[expert_count] = pos;
    *active_route_count = active;
    *inactive_route_count = inactive;
    return 0;
}

int inkling_moe_scatter_outputs(const inkling_moe_route *routes,
                                 uint64_t active_route_count,
                                 const float *route_outputs,
                                 uint64_t selection_count,
                                 uint64_t token_count,
                                 uint64_t output_width,
                                 float *output) {
    uint64_t slots, elements, bytes;
    if (!selection_count || !token_count || !output_width || !output ||
        (active_route_count && (!routes || !route_outputs)) ||
        !mul_u64(selection_count, token_count, &slots) ||
        !mul_u64(slots, output_width, &elements) ||
        !mul_u64(elements, sizeof(float), &bytes) || bytes > SIZE_MAX) return 1;
    for (uint64_t i = 0; i < active_route_count; ++i) {
        const inkling_moe_route *r = &routes[i];
        uint64_t expected;
        if (r->token_index >= token_count || r->selection_index >= selection_count ||
            r->output_slot != r->token_index * selection_count + r->selection_index ||
            r->output_slot >= slots ||
            !mul_u64(r->output_slot, output_width, &expected) ||
            r->output_element_offset != expected) return 2;
        for (uint64_t j = 0; j < i; ++j)
            if (routes[j].output_slot == r->output_slot) return 3;
    }
    memset(output, 0, (size_t)bytes);
    for (uint64_t i = 0; i < active_route_count; ++i)
        memcpy(output + routes[i].output_element_offset,
               route_outputs + i * output_width,
               (size_t)(output_width * sizeof(float)));
    return 0;
}
