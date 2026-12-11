/* Independent fixed-input double-precision transcription of Inkling attention output wiring. */
#include <math.h>
#include <stdio.h>

static void emit(const char *name, double value) { printf("%s %.17g\n", name, value); }

static void run(const char *prefix, int block_boundary) {
    const double residual[2] = {0.2, -0.1};
    const double attention[2] = {0.5, -2.0};
    const double gate_projection[2] = {0.0, 1.0};
    const double output_scale = 0.5;
    const double history[2] = {0.1, -0.2};
    const double kernel[3] = {0.5, 0.25, -0.75};
    double projected[2], post_conv[2];
    for (int token = 0; token < 2; ++token) {
        const double sigmoid = 1.0/(1.0 + exp(-gate_projection[token]));
        const double gated = attention[token]*sigmoid;
        projected[token] = gated*output_scale;
        char name[80];
        snprintf(name, sizeof(name), "%s.gate.%d", prefix, token); emit(name, sigmoid);
        snprintf(name, sizeof(name), "%s.gated.%d", prefix, token); emit(name, gated);
        snprintf(name, sizeof(name), "%s.projected.%d", prefix, token); emit(name, projected[token]);
    }
    const double x[4] = {history[0], history[1], projected[0], projected[1]};
    for (int token = 0; token < 2; ++token) {
        double conv = 0.0;
        for (int lag = 0; lag < 3; ++lag) conv += x[token+lag]*kernel[lag];
        post_conv[token] = (projected[token]+conv)/2.0;
        char name[80];
        snprintf(name, sizeof(name), "%s.conv.%d", prefix, token); emit(name, conv);
        snprintf(name, sizeof(name), "%s.post_conv.%d", prefix, token); emit(name, post_conv[token]);
        snprintf(name, sizeof(name), "%s.state.%d", prefix, token); emit(name, x[token+2]);
        snprintf(name, sizeof(name), "%s.residual_output.%d", prefix, token);
        emit(name, block_boundary ? post_conv[token] : residual[token]+post_conv[token]);
        snprintf(name, sizeof(name), "%s.block_saved.%d", prefix, token);
        emit(name, block_boundary ? residual[token] : 0.0);
    }
    return;
}

int main(void) {
    run("boundary", 1);
    run("residual", 0);
    return 0;
}
