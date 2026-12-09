/* Independent fixed-input double-precision transcription of pinned Inkling equations. */
#include <math.h>
#include <stdio.h>

static void emit(const char *name, double value) {
    printf("%s %.17g\n", name, value);
}

static void rms2(const double x[2], double out[2]) {
    const double scale = sqrt((x[0]*x[0] + x[1]*x[1])/2.0 + 1e-6);
    out[0] = x[0]/scale;
    out[1] = x[1]/scale;
}

int main(void) {
    const double cur[2] = {1.0, -1.0};
    const double message[2] = {0.5, 2.0};
    double cur_norm[2], msg_norm[2];
    rms2(cur, cur_norm);
    rms2(message, msg_norm);
    const double gate[4] = {cur_norm[0], cur_norm[1], msg_norm[0], msg_norm[1]};
    const double hidden = 0.2*gate[0] - 0.1*gate[1] + 0.3*gate[2] + 0.4*gate[3];
    const double gain_pre[2] = {0.5*hidden, -0.25*hidden};
    const double forget_pre[2] = {0.1*hidden, 0.2*hidden};
    const double gain[2] = {tanh(gain_pre[0]), tanh(gain_pre[1])};
    const double forget[2] = {tanh(forget_pre[0]), tanh(forget_pre[1])};
    const double controlled[2] = {
        cur[0] - forget[0]*cur[0] + gain[0]*message[0],
        cur[1] - forget[1]*cur[1] + gain[1]*message[1],
    };
    emit("controller.normalized_cur.0", cur_norm[0]);
    emit("controller.normalized_cur.1", cur_norm[1]);
    emit("controller.normalized_message.0", msg_norm[0]);
    emit("controller.normalized_message.1", msg_norm[1]);
    emit("controller.gate_input.0", gate[0]);
    emit("controller.gate_input.1", gate[1]);
    emit("controller.gate_input.2", gate[2]);
    emit("controller.gate_input.3", gate[3]);
    emit("controller.hidden", hidden);
    emit("controller.gain_pre_tanh.0", gain_pre[0]);
    emit("controller.gain_pre_tanh.1", gain_pre[1]);
    emit("controller.forget_pre_tanh.0", forget_pre[0]);
    emit("controller.forget_pre_tanh.1", forget_pre[1]);
    emit("controller.gain.0", gain[0]);
    emit("controller.gain.1", gain[1]);
    emit("controller.forget.0", forget[0]);
    emit("controller.forget.1", forget[1]);
    emit("controller.output.0", controlled[0]);
    emit("controller.output.1", controlled[1]);

    const double s0[2] = {1.0, 0.0};
    const double s1[2] = {0.0, 1.0};
    double n0[2], n1[2];
    rms2(s0, n0);
    rms2(s1, n1);
    const double score0 = n0[0]/sqrt(2.0);
    const double score1 = n1[0]/sqrt(2.0);
    const double e0 = exp(score0 - fmax(score0, score1));
    const double e1 = exp(score1 - fmax(score0, score1));
    const double weight0 = e0/(e0 + e1);
    const double weight1 = e1/(e0 + e1);
    emit("mix.normalized_state0.0", n0[0]);
    emit("mix.normalized_state0.1", n0[1]);
    emit("mix.normalized_state1.0", n1[0]);
    emit("mix.normalized_state1.1", n1[1]);
    emit("mix.score.0", score0);
    emit("mix.score.1", score1);
    emit("mix.weight.0", weight0);
    emit("mix.weight.1", weight1);
    emit("mix.output.0", weight0*n0[0] + weight1*n1[0]);
    emit("mix.output.1", weight0*n0[1] + weight1*n1[1]);
    return 0;
}
