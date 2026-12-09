/* Independent fixed-input double-precision transcription of pinned Inkling attention math. */
#include <math.h>
#include <stdio.h>

static void emit(const char *name, double value) {
    printf("%s %.17g\n", name, value);
}

int main(void) {
    const int n_keys = 3;
    const double inv_sqrt_dim = 1.0/sqrt(2.0);
    const double query[2] = {1.0, 2.0};
    const double keys[3][2] = {{2.0, 0.0}, {0.0, 1.0}, {1.0, -1.0}};
    const double values[3][2] = {{1.0, 0.0}, {0.0, 2.0}, {-1.0, 1.0}};
    const double relative_query[2] = {0.5, -0.25};
    const double relative_bias[3][2] = {{0.2, 0.4}, {-0.1, 0.3}, {0.5, -0.2}};
    const double sink = 0.2;
    double logits[3];
    double peak = 0.0; /* Inkling adds a zero sink after subtracting sink from key biases. */

    for (int i = 0; i < n_keys; ++i) {
        const double raw = query[0]*keys[i][0] + query[1]*keys[i][1];
        const double scaled = raw*inv_sqrt_dim;
        const double relative = relative_query[0]*relative_bias[i][0] + relative_query[1]*relative_bias[i][1];
        const double relative_after_sink = relative - sink;
        logits[i] = scaled + relative_after_sink;
        if (logits[i] > peak) peak = logits[i];
        char name[80];
        snprintf(name, sizeof(name), "raw_qk.%d", i); emit(name, raw);
        snprintf(name, sizeof(name), "scaled_qk.%d", i); emit(name, scaled);
        snprintf(name, sizeof(name), "relative_scores.%d", i); emit(name, relative);
        snprintf(name, sizeof(name), "relative_scores_after_sink.%d", i); emit(name, relative_after_sink);
        snprintf(name, sizeof(name), "logits.%d", i); emit(name, logits[i]);
    }

    double denominator = exp(-peak);
    for (int i = 0; i < n_keys; ++i) denominator += exp(logits[i] - peak);
    double weights[3];
    for (int i = 0; i < n_keys; ++i) {
        weights[i] = exp(logits[i] - peak)/denominator;
        char name[80]; snprintf(name, sizeof(name), "key_weights.%d", i); emit(name, weights[i]);
    }
    const double sink_weight = exp(-peak)/denominator;
    emit("sink_weight", sink_weight);
    emit("output.0", weights[0]*values[0][0] + weights[1]*values[1][0] + weights[2]*values[2][0]);
    emit("output.1", weights[0]*values[0][1] + weights[1]*values[1][1] + weights[2]*values[2][1]);
    return 0;
}
