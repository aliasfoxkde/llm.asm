/* Independent fixed-input double-precision transcription of pinned Inkling convolution. */
#include <math.h>
#include <stdio.h>

static void emit(const char *name, double value) {
    printf("%s %.17g\n", name, value);
}

static void run(const char *prefix, int with_dynamic) {
    const int n_conv = 3;
    const int n_tokens = 2;
    const double joined[4] = {1.0, 2.0, 3.0, 4.0};
    const double current[2] = {3.0, 4.0};
    const double kernel[3] = {0.5, -1.0, 2.0};
    const double taps[3] = {0.1, 0.2, -0.3};
    const double divisor = sqrt((with_dynamic ? 2 : 1)*n_conv + 1);

    for (int i = 0; i < n_conv - 1 + n_tokens; ++i) {
        char name[80];
        snprintf(name, sizeof(name), "%s.joined.%d", prefix, i);
        emit(name, joined[i]);
    }

    for (int token = 0; token < n_tokens; ++token) {
        double static_sum = 0.0;
        double dynamic_sum = 0.0;
        for (int lag = 0; lag < n_conv; ++lag) {
            static_sum += joined[token + lag] * kernel[lag];
            if (with_dynamic) {
                dynamic_sum += joined[token + n_conv - 1 - lag] * taps[lag];
            }
        }
        char name[80];
        snprintf(name, sizeof(name), "%s.static.%d", prefix, token);
        emit(name, static_sum);
        snprintf(name, sizeof(name), "%s.dynamic.%d", prefix, token);
        emit(name, dynamic_sum);
        snprintf(name, sizeof(name), "%s.output.%d", prefix, token);
        emit(name, (current[token] + static_sum + dynamic_sum)/divisor);
    }
    char name[80];
    /* State store copies the final n_conv-1 values of joined history/current. */
    snprintf(name, sizeof(name), "%s.next_history.0", prefix);
    emit(name, joined[n_tokens]);
    snprintf(name, sizeof(name), "%s.next_history.1", prefix);
    emit(name, joined[n_tokens + 1]);
}

int main(void) {
    run("static", 0);
    run("dynamic", 1);
    return 0;
}
