/* Independent fixed-input double-precision transcription of pinned Inkling MoE routing. */
#include <math.h>
#include <stdio.h>

static void emit(const char *name, double value) {
    printf("%s %.17g\n", name, value);
}

int main(void) {
    const int n_expert = 4;
    const int top_k = 2;
    const double logits[4] = {-1.0, 0.0, 1.5, 0.5};
    const double selection_bias[4] = {0.0, 0.5, 0.0, 0.0};
    const double outputs[4][2] = {{1.0, 0.0}, {0.0, 1.0}, {2.0, -1.0}, {-1.0, 3.0}};
    const double epsilon = 1e-20;
    const double configured_scale = 2.0;
    const double scale = (configured_scale != 0.0 && configured_scale != 1.0) ? configured_scale : 1.0;
    double probs[4];
    double selection_scores[4];
    int indices[4] = {0, 1, 2, 3};
    for (int i = 0; i < n_expert; ++i) {
        probs[i] = 1.0/(1.0 + exp(-logits[i]));
        selection_scores[i] = probs[i] + selection_bias[i];
        char name[80]; snprintf(name, sizeof(name), "probabilities.%d", i); emit(name, probs[i]);
        snprintf(name, sizeof(name), "selection_scores.%d", i); emit(name, selection_scores[i]);
    }
    for (int i = 0; i < n_expert; ++i) {
        for (int j = i + 1; j < n_expert; ++j) {
            if (selection_scores[indices[j]] > selection_scores[indices[i]]) {
                const int swap = indices[i]; indices[i] = indices[j]; indices[j] = swap;
            }
        }
    }
    double denominator = epsilon;
    for (int i = 0; i < top_k; ++i) denominator += probs[indices[i]];
    emit("denominator", denominator);
    double weighted_output[2] = {0.0, 0.0};
    for (int rank = 0; rank < top_k; ++rank) {
        const int expert = indices[rank];
        const double selected = probs[expert];
        const double normalized = selected/denominator;
        const double scaled = normalized*scale;
        char name[80];
        snprintf(name, sizeof(name), "selected_experts.%d", rank); emit(name, expert);
        snprintf(name, sizeof(name), "selected_weights.%d", rank); emit(name, selected);
        snprintf(name, sizeof(name), "normalized_weights.%d", rank); emit(name, normalized);
        snprintf(name, sizeof(name), "scaled_weights.%d", rank); emit(name, scaled);
        for (int channel = 0; channel < 2; ++channel) weighted_output[channel] += scaled*outputs[expert][channel];
    }
    emit("output.0", weighted_output[0]);
    emit("output.1", weighted_output[1]);
    return 0;
}
