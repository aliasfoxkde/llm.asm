/* Independent fixed-input double-precision transcription of Inkling clipping and QKV gate. */
#include <math.h>
#include <stdio.h>

static void emit(const char *name, double value) { printf("%s %.17g\n", name, value); }

static void clip_row(const char *prefix, const double *input, const double *scale,
                     int width, double threshold) {
    double scaled[4];
    double norm_sq = 0.0;
    for (int i = 0; i < width; ++i) {
        scaled[i] = scale == NULL ? input[i] : input[i]*scale[i];
        norm_sq += scaled[i]*scaled[i];
    }
    const double norm = sqrt(norm_sq);
    const double multiplier = norm > 0.0 && norm > threshold ? threshold/norm : 1.0;
    emit(prefix, norm);
    for (int i = 0; i < width; ++i) {
        char name[80];
        snprintf(name, sizeof(name), "%s.scaled.%d", prefix, i); emit(name, scaled[i]);
        snprintf(name, sizeof(name), "%s.output.%d", prefix, i); emit(name, scaled[i]*multiplier);
    }
}

int main(void) {
    const double q0[2] = {3.0, 4.0}, qs0[2] = {0.5, 2.0};
    const double q1[2] = {1.0, -2.0}, qs1[2] = {1.0, 1.0};
    const double k0[2] = {3.0, 4.0}, k1[2] = {0.0, -3.0};
    clip_row("q0.norm", q0, qs0, 2, 2.0);
    clip_row("q1.norm", q1, qs1, 2, 2.0);
    clip_row("k0.norm", k0, NULL, 2, 2.0);
    clip_row("k1.norm", k1, NULL, 2, 2.0);

    const double attention[3] = {0.5, -2.0, 1.0};
    const double projected_gate[3] = {0.0, 1.0, -1.0};
    for (int i = 0; i < 3; ++i) {
        const double sigmoid = 1.0/(1.0 + exp(-projected_gate[i]));
        char name[80];
        snprintf(name, sizeof(name), "gate.sigmoid.%d", i); emit(name, sigmoid);
        snprintf(name, sizeof(name), "gate.output.%d", i); emit(name, attention[i]*sigmoid);
    }
    return 0;
}
