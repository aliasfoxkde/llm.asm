/* Independent fixed-input double-precision composition of pinned Inkling scalar operators. */
#include <math.h>
#include <stdio.h>

static void emit(const char *name, double value) { printf("%s %.17g\n", name, value); }
static void rms2(const double x[2], double y[2]) {
    const double scale = sqrt((x[0]*x[0] + x[1]*x[1])/2.0 + 1e-6);
    y[0] = x[0]/scale; y[1] = x[1]/scale;
}
static double dot2(const double a[2], const double b[2]) { return a[0]*b[0] + a[1]*b[1]; }

int main(void) {
    /* Residual-mix primitive. */
    const double states[2][2] = {{1.0, 0.0}, {0.0, 1.0}};
    const double query[2] = {1.0, 0.0};
    double normalized_states[2][2];
    rms2(states[0], normalized_states[0]); rms2(states[1], normalized_states[1]);
    const double scores[2] = {dot2(query, normalized_states[0])/sqrt(2.0), dot2(query, normalized_states[1])/sqrt(2.0)};
    const double e0 = exp(scores[0] - fmax(scores[0], scores[1]));
    const double e1 = exp(scores[1] - fmax(scores[0], scores[1]));
    const double mix_w[2] = {e0/(e0+e1), e1/(e0+e1)};
    const double mixed[2] = {
        mix_w[0]*normalized_states[0][0] + mix_w[1]*normalized_states[1][0],
        mix_w[0]*normalized_states[0][1] + mix_w[1]*normalized_states[1][1],
    };
    emit("mix.output.0", mixed[0]); emit("mix.output.1", mixed[1]);

    /* Cross-pass controller primitive. */
    const double message[2] = {0.25, -0.5};
    const double down[4] = {0.1, 0.2, -0.3, 0.4};
    const double gain_projection[2] = {0.3, -0.2};
    const double forget_projection[2] = {-0.1, 0.15};
    double norm_cur[2], norm_msg[2]; rms2(mixed, norm_cur); rms2(message, norm_msg);
    const double hidden = down[0]*norm_cur[0] + down[1]*norm_cur[1] + down[2]*norm_msg[0] + down[3]*norm_msg[1];
    const double gain[2] = {tanh(gain_projection[0]*hidden), tanh(gain_projection[1]*hidden)};
    const double forget[2] = {tanh(forget_projection[0]*hidden), tanh(forget_projection[1]*hidden)};
    const double controlled[2] = {
        mixed[0]*(1.0-forget[0]) + message[0]*gain[0],
        mixed[1]*(1.0-forget[1]) + message[1]*gain[1],
    };
    emit("controller.output.0", controlled[0]); emit("controller.output.1", controlled[1]);

    /* Static/dynamic causal convolution and recurrent state tail. */
    const double joined[4] = {0.1, -0.2, controlled[0], controlled[1]};
    const double kernel[3] = {0.5, 0.25, -0.75};
    const double taps[3] = {0.1, -0.2, 0.3};
    double conv_out[2];
    for (int token = 0; token < 2; ++token) {
        double stat = 0.0, dyn = 0.0;
        for (int lag = 0; lag < 3; ++lag) {
            stat += joined[token+lag]*kernel[lag];
            dyn += joined[token+2-lag]*taps[lag];
        }
        conv_out[token] = (controlled[token]+stat+dyn)/sqrt(7.0);
        char name[80];
        snprintf(name, sizeof(name), "conv.output.%d", token); emit(name, conv_out[token]);
        snprintf(name, sizeof(name), "conv.static.%d", token); emit(name, stat);
        snprintf(name, sizeof(name), "conv.dynamic.%d", token); emit(name, dyn);
    }
    emit("conv.next_history.0", controlled[0]); emit("conv.next_history.1", controlled[1]);

    /* Relative-bias attention with a zero sink after learned sink subtraction. */
    const double keys[2][2] = {{1.0, 0.5}, {-0.5, 1.0}};
    const double values[2][2] = {{1.0, 0.0}, {0.0, 2.0}};
    const double rel_bias[2][2] = {{0.2, -0.1}, {0.3, 0.4}};
    const double sink = 0.1;
    double logits[2];
    const double attn_scale = 1.0/sqrt(2.0);
    double peak = 0.0;
    for (int i = 0; i < 2; ++i) {
        const double raw = dot2(conv_out, keys[i]);
        const double rel = dot2(mixed, rel_bias[i]);
        logits[i] = raw*attn_scale + rel - sink;
        if (logits[i] > peak) peak = logits[i];
        char name[80];
        snprintf(name, sizeof(name), "attention.logit.%d", i); emit(name, logits[i]);
        snprintf(name, sizeof(name), "attention.relative.%d", i); emit(name, rel);
    }
    const double denom = exp(-peak) + exp(logits[0]-peak) + exp(logits[1]-peak);
    const double attn_weights[2] = {exp(logits[0]-peak)/denom, exp(logits[1]-peak)/denom};
    const double sink_weight = exp(-peak)/denom;
    const double attn_out[2] = {
        attn_weights[0]*values[0][0] + attn_weights[1]*values[1][0],
        attn_weights[0]*values[0][1] + attn_weights[1]*values[1][1],
    };
    emit("attention.weight.0", attn_weights[0]); emit("attention.weight.1", attn_weights[1]);
    emit("attention.sink_weight", sink_weight); emit("attention.output.0", attn_out[0]); emit("attention.output.1", attn_out[1]);

    /* Sigmoid router, selection-only bias, then selected SITU experts and weighted sum. */
    const double router_projection[4][2] = {{0.2,-0.1},{0.1,0.3},{-0.2,0.4},{0.3,0.1}};
    const double selection_bias[4] = {0.0, 0.05, 0.0, -0.02};
    const double situ_gate[4][2] = {{0.3,-0.2},{1.0,-0.5},{-0.3,0.8},{0.5,0.1}};
    const double situ_up[4][2] = {{1.0,-1.0},{0.5,0.25},{-0.5,1.0},{1.5,-0.5}};
    double probabilities[4], selection_scores[4];
    int indices[4] = {0,1,2,3};
    for (int i = 0; i < 4; ++i) {
        const double router_logit = router_projection[i][0]*attn_out[0] + router_projection[i][1]*attn_out[1];
        probabilities[i] = 1.0/(1.0 + exp(-router_logit));
        selection_scores[i] = probabilities[i] + selection_bias[i];
        char name[80]; snprintf(name, sizeof(name), "router.logit.%d", i); emit(name, router_logit);
        snprintf(name, sizeof(name), "router.probability.%d", i); emit(name, probabilities[i]);
        snprintf(name, sizeof(name), "router.selection_score.%d", i); emit(name, selection_scores[i]);
    }
    for (int i = 0; i < 4; ++i) for (int j = i+1; j < 4; ++j) {
        if (selection_scores[indices[j]] > selection_scores[indices[i]]) {
            const int swap = indices[i]; indices[i] = indices[j]; indices[j] = swap;
        }
    }
    const int selected[2] = {indices[0], indices[1]};
    const double selected_sum = probabilities[selected[0]] + probabilities[selected[1]] + 1e-20;
    double selected_weights[2], scaled_weights[2], situ_outputs[2][2];
    const double beta = 1.2, linear_beta = 2.0, weight_scale = 1.5;
    for (int rank = 0; rank < 2; ++rank) {
        const int expert = selected[rank];
        selected_weights[rank] = probabilities[expert]/selected_sum;
        scaled_weights[rank] = selected_weights[rank]*weight_scale;
        char name[80]; snprintf(name, sizeof(name), "router.selected.%d", rank); emit(name, expert);
        snprintf(name, sizeof(name), "router.weight.%d", rank); emit(name, scaled_weights[rank]);
        for (int i = 0; i < 2; ++i) {
            const double gate_act = beta*tanh(situ_gate[expert][i]/beta)/(1.0 + exp(-situ_gate[expert][i]));
            const double up_act = linear_beta*tanh(situ_up[expert][i]/linear_beta);
            situ_outputs[rank][i] = gate_act*up_act;
            snprintf(name, sizeof(name), "situ.selected%d.output.%d", rank, i); emit(name, situ_outputs[rank][i]);
        }
    }
    emit("aggregate.0", scaled_weights[0]*situ_outputs[0][0] + scaled_weights[1]*situ_outputs[1][0]);
    emit("aggregate.1", scaled_weights[0]*situ_outputs[0][1] + scaled_weights[1]*situ_outputs[1][1]);
    return 0;
}
