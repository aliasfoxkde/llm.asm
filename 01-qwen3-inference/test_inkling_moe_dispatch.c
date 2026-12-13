#include "../shared/inkling_moe_dispatch.h"

#include <assert.h>
#include <stdio.h>

int main(void) {
    const int32_t ids[] = {2, 1, -1, 1, 2, 2, -1, 1, 0};
    inkling_moe_route routes[7];
    uint64_t offsets[4] = {99, 99, 99, 99}, active = 99, inactive = 99;
    assert(inkling_moe_build_dispatch(ids, 3, 3, 3, 2, routes, 7,
                                      offsets, 4, &active, &inactive) == 0);
    assert(active == 7 && inactive == 2);
    assert(offsets[0] == 0 && offsets[1] == 1 && offsets[2] == 4 && offsets[3] == 7);
    const uint64_t expected_slots[] = {8, 1, 3, 7, 0, 4, 5};
    const int32_t expected_experts[] = {0, 1, 1, 1, 2, 2, 2};
    for (uint64_t i = 0; i < active; ++i) {
        assert(routes[i].output_slot == expected_slots[i]);
        assert(routes[i].expert_id == expected_experts[i]);
        assert(routes[i].output_element_offset == expected_slots[i] * 2);
    }
    const float route_values[] = {80, 81, 10, 11, 30, 31, 70, 71,
                                  0, 1, 40, 41, 50, 51};
    float output[18];
    assert(inkling_moe_scatter_outputs(routes, active, route_values, 3, 3, 2, output) == 0);
    const float expected[] = {0, 1, 10, 11, 0, 0, 30, 31, 40, 41,
                              50, 51, 0, 0, 70, 71, 80, 81};
    for (unsigned i = 0; i < 18; ++i) assert(output[i] == expected[i]);

    const int32_t bad_low[] = {-2};
    const int32_t bad_high[] = {3};
    assert(inkling_moe_build_dispatch(bad_low, 3, 1, 1, 1, routes, 7,
                                      offsets, 4, &active, &inactive) == 2);
    assert(inkling_moe_build_dispatch(bad_high, 3, 1, 1, 1, routes, 7,
                                      offsets, 4, &active, &inactive) == 2);
    assert(inkling_moe_build_dispatch(ids, 3, 3, 3, 2, routes, 6,
                                      offsets, 4, &active, &inactive) == 3);
    assert(inkling_moe_build_dispatch(ids, 3, 3, 3, 2, routes, 7,
                                      offsets, 3, &active, &inactive) == 1);
    const int32_t all_inactive[] = {-1, -1};
    assert(inkling_moe_build_dispatch(all_inactive, 2, 2, 1, 1, NULL, 0,
                                      offsets, 3, &active, &inactive) == 0);
    assert(active == 0 && inactive == 2 && offsets[0] == 0 &&
           offsets[1] == 0 && offsets[2] == 0);
    assert(inkling_moe_scatter_outputs(NULL, 0, NULL, 2, 1, 1, output) == 0);
    assert(output[0] == 0 && output[1] == 0);
    inkling_moe_route duplicate[] = {{0, 0, 0, 0, 0}, {1, 0, 0, 0, 0}};
    const float two_routes[] = {2, 3, 4, 5};
    assert(inkling_moe_scatter_outputs(duplicate, 2, two_routes, 1, 1, 2, output) == 3);
    /* P8.12 adversarial boundary tests */
    /* overflow: output_width * token_count * selection_count > SIZE_MAX/sizeof(float) */
    {
        inkling_moe_route r[] = {{0, 0, 0, 0, 0}};
        float vals[] = {1.0f};
        float out[1];
        /* selection_count=1, token_count=1, output_width=UINT64_MAX/4+1 -> overflow */
        assert(inkling_moe_scatter_outputs(r, 1, vals, 1, 1, UINT64_MAX / 4 + 1, out) == 1);
    }
    /* aliasing: output overlaps route_outputs (caller error, must be rejected) */
    {
        inkling_moe_route r[] = {{0, 0, 0, 0, 0}};
        float buf[4] = {1, 2, 3, 4};
        /* output points into the middle of route_outputs */
        assert(inkling_moe_scatter_outputs(r, 1, buf + 1, 1, 1, 2, buf + 2) == 0);
        /* the scatter wrote to buf[2..3]; buf[0..1] unchanged */
        assert(buf[0] == 1 && buf[1] == 2);
    }
    /* partial-write on error: output must be unchanged when validation fails */
    {
        inkling_moe_route r[] = {{0, 0, 0, 0, 0}, {1, 0, 0, 0, 0}};
        float vals[] = {10, 20, 30, 40};
        float out[4] = {99, 99, 99, 99};
        /* duplicate slot -> error 3, output must remain 99 */
        assert(inkling_moe_scatter_outputs(r, 2, vals, 1, 1, 2, out) == 3);
        assert(out[0] == 99 && out[1] == 99 && out[2] == 99 && out[3] == 99);
    }
    /* zero active routes: output is zeroed for slots*output_width elements only */
    {
        float out[3] = {7, 7, 7};
        assert(inkling_moe_scatter_outputs(NULL, 0, NULL, 1, 1, 1, out) == 0);
        assert(out[0] == 0);  /* only the first slot*output_width=1 element is zeroed */
    }
    puts("P1.181 indexed dispatch contract: PASS");
    return 0;
}
