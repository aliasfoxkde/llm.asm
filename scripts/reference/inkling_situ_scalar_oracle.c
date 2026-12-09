/* Independent fixed-input double-precision transcription of pinned Inkling SITU activation. */
#include <math.h>
#include <stdio.h>

static void emit(const char *name, double value) {
    printf("%s %.17g\n", name, value);
}

static void run(const char *prefix, double linear_beta) {
    const int width = 3;
    const double gate[3] = {-1.0, 0.5, 2.0};
    const double up[3] = {1.5, -2.0, 0.25};
    const double beta = 1.5;
    for (int i = 0; i < width; ++i) {
        const double bounded_gate = beta*tanh(gate[i]/beta);
        const double sigmoid_gate = 1.0/(1.0 + exp(-gate[i]));
        const double gate_activation = bounded_gate*sigmoid_gate;
        const double bounded_up = linear_beta > 0.0 ? linear_beta*tanh(up[i]/linear_beta) : up[i];
        char name[80];
        snprintf(name, sizeof(name), "%s.bounded_gate.%d", prefix, i); emit(name, bounded_gate);
        snprintf(name, sizeof(name), "%s.sigmoid_gate.%d", prefix, i); emit(name, sigmoid_gate);
        snprintf(name, sizeof(name), "%s.gate_activation.%d", prefix, i); emit(name, gate_activation);
        snprintf(name, sizeof(name), "%s.bounded_up.%d", prefix, i); emit(name, bounded_up);
        snprintf(name, sizeof(name), "%s.output.%d", prefix, i); emit(name, gate_activation*bounded_up);
    }
}

int main(void) {
    run("bounded", 2.0);
    run("linear", 0.0);
    return 0;
}
