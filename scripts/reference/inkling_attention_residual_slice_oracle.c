#include <math.h>
#include <stdio.h>

static double clip(double x, double threshold) {
    double norm = fabs(x);
    return x * (norm > threshold ? threshold / norm : 1.0);
}

static void emit(const char *name, double value) {
    printf("%s %.17g\n", name, value);
}

static void run(int boundary, const char *prefix) {
    const double residual = 0.1;
    const double q_scaled = 3.0 * 0.5;
    const double q = clip(q_scaled, 1.0);
    const double keys[2] = {clip(2.0, 2.0), clip(4.0, 2.0)};
    const double values[2] = {1.0, -2.0};
    const double relative[2] = {0.5 * 1.0 - 0.2, 0.5 * -0.5 - 0.2};
    const double logits[2] = {q * keys[0] + relative[0], q * keys[1] + relative[1]};
    const double peak = fmax(0.0, fmax(logits[0], logits[1]));
    const double e0 = exp(logits[0] - peak), e1 = exp(logits[1] - peak), es = exp(-peak);
    const double denom = e0 + e1 + es;
    const double weights[2] = {e0 / denom, e1 / denom};
    const double attn = weights[0] * values[0] + weights[1] * values[1];
    const double gate = 1.0 / (1.0 + exp(-0.25));
    const double gated = attn * gate;
    const double projected = gated * 0.75;
    const double joined[3] = {0.1, -0.2, projected};
    const double conv = joined[0] * 0.5 + joined[1] * 0.25 + joined[2] * -0.75;
    const double post = (projected + conv) / sqrt(4.0);
    const double output = boundary ? post : residual + post;
    char name[80];
#define OUT(s, v) do { snprintf(name, sizeof(name), "%s.%s", prefix, s); emit(name, v); } while (0)
    OUT("q.scaled", q_scaled); OUT("q.norm", fabs(q_scaled)); OUT("q.clipped", q);
    OUT("k0.norm", 2.0); OUT("k0.clipped", keys[0]); OUT("k1.norm", 4.0); OUT("k1.clipped", keys[1]);
    OUT("attn.raw0", q * keys[0]); OUT("attn.raw1", q * keys[1]);
    OUT("attn.relative0", 0.5); OUT("attn.relative1", -0.25);
    OUT("attn.relative_sink0", relative[0]); OUT("attn.relative_sink1", relative[1]);
    OUT("attn.logit0", logits[0]); OUT("attn.logit1", logits[1]);
    OUT("attn.weight0", weights[0]); OUT("attn.weight1", weights[1]); OUT("attn.sink", es / denom);
    OUT("attn.output", attn); OUT("gate", gate); OUT("gated", gated); OUT("projected", projected);
    OUT("conv", conv); OUT("post", post); OUT("state0", -0.2); OUT("state1", projected); OUT("output", output);
    OUT("block_saved", boundary ? residual : 0.0);
#undef OUT
}

int main(void) {
    run(1, "boundary");
    run(0, "residual");
    return 0;
}
