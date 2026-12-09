; Baseline x86-64 scalar math routines. This file uses legacy SSE and x87 only.
bits 64
default rel

section .text
global fast_expf_scalar_safe
global fast_sincos_f64_safe
global fast_sincosf_safe
global log_f64_safe
global exp_f64_safe
global init_rope_freqs_safe
global yarn_adjust_safe
global compute_rope_cs_safe
global rope_apply_scalar_safe
global rmsnorm_scalar_safe
global softmax_scalar_safe
global silu_mul_scalar_safe
global vec_add_scalar_safe
global dot_f32_scalar_safe
global saxpy_f32_scalar_safe
global argmax_f32_scalar_safe
global sample_top_p_scalar_safe
global fp16_to_f32_safe
global matmul_set_fp16_safe
global dequant_row_q8_0_scalar_safe
global dequant_row_q4_0_scalar_safe
global matmul_q8_0_range_scalar_safe
global matmul_q4_0_range_scalar_safe
global rope_mscale_safe

; float fast_expf_scalar_safe(float x), x in/out in xmm0.
; Clamp and underflow behavior match fast_expf_avx2. The x87 implementation
; computes 2^(x*log2(e)) without depending on AVX, FMA, F16C, or libm.
fast_expf_scalar_safe:
    ucomiss xmm0, [rel expf_lo]
    jp      .nan
    jb      .underflow
    ucomiss xmm0, [rel expf_hi]
    jbe     .compute
    movss   xmm0, [rel expf_hi]
.compute:
    sub     rsp, 16
    movss   [rsp], xmm0
    fld     dword [rsp]                ; x
    fldl2e                              ; log2(e), x
    fmulp   st1, st0                    ; y = x * log2(e)
    fld     st0                         ; y, y
    frndint                             ; k, y (rounding mode is nearest-even)
    fxch    st1                         ; y, k
    fsub    st0, st1                    ; y-k, k
    f2xm1                               ; 2^(y-k)-1, k
    fld1                                ; 1, 2^(y-k)-1, k
    faddp   st1, st0                    ; 2^(y-k), k
    fscale                              ; 2^y, k
    fstp    st1                         ; discard k
    fstp    dword [rsp + 4]
    movss   xmm0, [rsp + 4]
    add     rsp, 16
    ret
.underflow:
    xorps   xmm0, xmm0
    ret
.nan:
    ret

; (xmm0=sin, xmm1=cos) = fast_sincos_f64_safe(xmm0=angle).
; x87 argument reduction is suitable for the finite RoPE angle range.
fast_sincos_f64_safe:
    sub     rsp, 24
    movsd   [rsp], xmm0
    fld     qword [rsp]
    fsin
    fstp    qword [rsp + 8]
    fld     qword [rsp]
    fcos
    fstp    qword [rsp + 16]
    movsd   xmm0, [rsp + 8]
    movsd   xmm1, [rsp + 16]
    add     rsp, 24
    ret

; (xmm0=sin, xmm1=cos) = fast_sincosf_safe(xmm0=angle_f32).
fast_sincosf_safe:
    sub     rsp, 8
    cvtss2sd xmm0, xmm0
    call    fast_sincos_f64_safe
    cvtsd2ss xmm0, xmm0
    cvtsd2ss xmm1, xmm1
    add     rsp, 8
    ret

; log_f64_safe(xmm0=x), using x87 ln2 * log2(x).
log_f64_safe:
    sub     rsp, 16
    movsd   [rsp], xmm0
    fldln2
    fld     qword [rsp]
    fyl2x
    fstp    qword [rsp + 8]
    movsd   xmm0, [rsp + 8]
    add     rsp, 16
    ret

; exp_f64_safe(xmm0=x), x87 exp via 2^(x*log2(e)).
exp_f64_safe:
    sub     rsp, 16
    movsd   [rsp], xmm0
    fld     qword [rsp]
    fldl2e
    fmulp   st1, st0
    fld     st0
    frndint
    fxch    st1
    fsub    st0, st1
    f2xm1
    fld1
    faddp   st1, st0
    fscale
    fstp    st1
    fstp    qword [rsp + 8]
    movsd   xmm0, [rsp + 8]
    add     rsp, 16
    ret

; init_rope_freqs_safe(out, head_dim, theta_f32).
init_rope_freqs_safe:
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16
    mov     r12, rdi
    mov     r13, rsi
    cvtss2sd xmm0, xmm0
    call    log_f64_safe
    cvtsi2sd xmm1, r13
    divsd   xmm0, xmm1
    xorpd   xmm0, [rel safe_sign_mask]
    movsd   [rsp], xmm0                 ; -ln(theta)/head_dim
    shr     r13, 1
    xor     ebx, ebx
.rope_freq_loop:
    cmp     rbx, r13
    jae     .rope_freq_done
    lea     rax, [rbx + rbx]
    cvtsi2sd xmm0, rax
    mulsd   xmm0, [rsp]
    call    exp_f64_safe
    movsd   [r12 + rbx*8], xmm0
    inc     rbx
    jmp     .rope_freq_loop
.rope_freq_done:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
    ret

; YaRN frequency correction, preserving the same interface and formula as the
; AVX2 implementation. Inputs: rdi=freqs, rsi=head_dim, xmm0=theta,
; xmm1=factor, edx=original context.
yarn_adjust_safe:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 56
    mov     r12, rdi
    mov     r13, rsi
    cvtss2sd xmm1, xmm1
    movsd   [rsp + 8], xmm1             ; factor
    mov     edx, edx
    cvtsi2sd xmm2, rdx
    movsd   [rsp + 16], xmm2            ; original context
    cvtss2sd xmm0, xmm0
    call    log_f64_safe
    addsd   xmm0, xmm0
    movsd   [rsp + 24], xmm0            ; 2*ln(theta)

    movsd   xmm0, [rsp + 16]
    divsd   xmm0, [rel safe_yarn_2pi32]
    call    log_f64_safe
    cvtsi2sd xmm1, r13
    mulsd   xmm0, xmm1
    divsd   xmm0, [rsp + 24]
    roundsd xmm0, xmm0, 1               ; floor(corr(beta_fast))
    xorpd   xmm1, xmm1
    maxsd   xmm0, xmm1
    movsd   [rsp + 32], xmm0            ; low

    movsd   xmm0, [rsp + 16]
    divsd   xmm0, [rel safe_yarn_2pi]
    call    log_f64_safe
    cvtsi2sd xmm1, r13
    mulsd   xmm0, xmm1
    divsd   xmm0, [rsp + 24]
    roundsd xmm0, xmm0, 2               ; ceil(corr(beta_slow))
    lea     rax, [r13 - 1]
    cvtsi2sd xmm1, rax
    minsd   xmm0, xmm1
    ucomisd xmm0, [rsp + 32]
    jne     .yarn_range
    addsd   xmm0, [rel safe_yarn_eps]
.yarn_range:
    subsd   xmm0, [rsp + 32]
    movsd   [rsp + 40], xmm0            ; high - low

    movsd   xmm0, [rsp + 8]
    call    log_f64_safe
    mulsd   xmm0, [rel safe_yarn_0p1]
    addsd   xmm0, [rel safe_one]
    movsd   [rel rope_mscale_safe], xmm0

    movsd   xmm2, [rel safe_one]
    divsd   xmm2, [rsp + 8]
    subsd   xmm2, [rel safe_one]         ; 1/factor - 1
    shr     r13, 1
    xor     ebx, ebx
.yarn_loop:
    cmp     rbx, r13
    jae     .yarn_done
    cvtsi2sd xmm0, rbx
    subsd   xmm0, [rsp + 32]
    divsd   xmm0, [rsp + 40]
    xorpd   xmm1, xmm1
    maxsd   xmm0, xmm1
    minsd   xmm0, [rel safe_one]
    mulsd   xmm0, xmm2
    addsd   xmm0, [rel safe_one]
    mulsd   xmm0, [r12 + rbx*8]
    movsd   [r12 + rbx*8], xmm0
    inc     rbx
    jmp     .yarn_loop
.yarn_done:
    add     rsp, 56
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; compute_rope_cs_safe(cos_out, sin_out, inv_freq, half_dim, position).
compute_rope_cs_safe:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    cvtsi2sd xmm0, r8
    movsd   [rsp], xmm0
    xor     ebx, ebx
.rope_cs_loop:
    cmp     rbx, r15
    jae     .rope_cs_done
    movsd   xmm0, [rsp]
    mulsd   xmm0, [r14 + rbx*8]
    call    fast_sincos_f64_safe
    mulsd   xmm0, [rel rope_mscale_safe]
    mulsd   xmm1, [rel rope_mscale_safe]
    cvtsd2ss xmm0, xmm0
    cvtsd2ss xmm1, xmm1
    movss   [r13 + rbx*4], xmm0
    movss   [r12 + rbx*4], xmm1
    inc     rbx
    jmp     .rope_cs_loop
.rope_cs_done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Split-half RoPE, scalar SSE2. rdi=vector, rsi=cos, rdx=sin,
; rcx=head count, r8=head_dim.
rope_apply_scalar_safe:
    mov     r9, r8
    shr     r9, 1                       ; half_dim elements
    lea     r10, [r9*4]
    add     r10, r10                    ; head_dim * sizeof(float)
.head:
    test    rcx, rcx
    jz      .rope_done
    lea     r11, [rdi + r9*4]
    xor     eax, eax
.rope_dim:
    cmp     rax, r9
    jae     .rope_next
    movss   xmm0, [rdi + rax*4]          ; x1
    movss   xmm1, [r11 + rax*4]          ; x2
    movss   xmm2, [rsi + rax*4]          ; cos
    movss   xmm3, [rdx + rax*4]          ; sin
    movaps  xmm4, xmm0
    mulss   xmm4, xmm2
    movaps  xmm5, xmm1
    mulss   xmm5, xmm3
    subss   xmm4, xmm5                  ; x1*cos - x2*sin
    mulss   xmm1, xmm2
    mulss   xmm0, xmm3
    addss   xmm1, xmm0                  ; x2*cos + x1*sin
    movss   [rdi + rax*4], xmm4
    movss   [r11 + rax*4], xmm1
    inc     rax
    jmp     .rope_dim
.rope_next:
    add     rdi, r10
    dec     rcx
    jmp     .head
.rope_done:
    ret

; RMSNorm, scalar SSE2. Same SysV interface as rmsnorm_avx2.
rmsnorm_scalar_safe:
    push    rbx
    push    r12
    sub     rsp, 8                      ; keep call-site alignment
    mov     rbx, rcx
    mov     r12, rsi
    xorps   xmm1, xmm1
    xor     eax, eax
.rms_sum:
    cmp     rax, rbx
    jae     .rms_scale
    movss   xmm2, [r12 + rax*4]
    mulss   xmm2, xmm2
    addss   xmm1, xmm2
    inc     rax
    jmp     .rms_sum
.rms_scale:
    cvtsi2ss xmm2, rbx
    divss   xmm1, xmm2
    addss   xmm1, xmm0
    sqrtss  xmm1, xmm1
    movss   xmm2, [rel scalar_one]
    divss   xmm2, xmm1                  ; inverse RMS
    xor     eax, eax
.rms_apply:
    cmp     rax, rbx
    jae     .rms_done
    movss   xmm0, [r12 + rax*4]
    mulss   xmm0, xmm2
    mulss   xmm0, [rdx + rax*4]
    movss   [rdi + rax*4], xmm0
    inc     rax
    jmp     .rms_apply
.rms_done:
    add     rsp, 8
    pop     r12
    pop     rbx
    ret

; Stable scalar softmax. rdi=x, rsi=n.
softmax_scalar_safe:
    test    rsi, rsi
    jz      .softmax_ret
    push    rbx
    push    r12
    push    r13
    sub     rsp, 16
    mov     r12, rdi
    mov     rbx, rsi
    movss   xmm1, [r12]
    mov     r13, 1
.softmax_max:
    cmp     r13, rbx
    jae     .softmax_exp_init
    movss   xmm0, [r12 + r13*4]
    ucomiss xmm0, xmm1
    jbe     .softmax_max_next
    movaps  xmm1, xmm0
.softmax_max_next:
    inc     r13
    jmp     .softmax_max
.softmax_exp_init:
    movss   [rsp], xmm1
    xorps   xmm0, xmm0
    movss   [rsp + 4], xmm0            ; sum
    xor     r13d, r13d
.softmax_exp:
    cmp     r13, rbx
    jae     .softmax_norm_init
    movss   xmm0, [r12 + r13*4]
    subss   xmm0, [rsp]
    call    fast_expf_scalar_safe
    movss   [r12 + r13*4], xmm0
    movss   xmm1, [rsp + 4]
    addss   xmm1, xmm0
    movss   [rsp + 4], xmm1
    inc     r13
    jmp     .softmax_exp
.softmax_norm_init:
    movss   xmm0, [rel scalar_one]
    divss   xmm0, [rsp + 4]
    movss   [rsp + 8], xmm0
    xor     r13d, r13d
.softmax_norm:
    cmp     r13, rbx
    jae     .softmax_done
    movss   xmm0, [r12 + r13*4]
    mulss   xmm0, [rsp + 8]
    movss   [r12 + r13*4], xmm0
    inc     r13
    jmp     .softmax_norm
.softmax_done:
    add     rsp, 16
    pop     r13
    pop     r12
    pop     rbx
.softmax_ret:
    ret

; Stable scalar SiLU(gate) * up. rdi=gate/inout, rsi=up, rdx=n.
silu_mul_scalar_safe:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 24                     ; keep call-site alignment
    mov     r12, rdi
    mov     r13, rsi
    mov     rbx, rdx
    xor     r14d, r14d
.silu_loop:
    cmp     r14, rbx
    jae     .silu_done
    movss   xmm0, [r12 + r14*4]
    movss   [rsp], xmm0
    movss   xmm1, [r13 + r14*4]
    movss   [rsp + 4], xmm1
    ucomiss xmm0, [rel scalar_zero]
    jb      .silu_negative
    xorps   xmm1, xmm1
    subss   xmm1, xmm0
    movaps  xmm0, xmm1
    call    fast_expf_scalar_safe
    movss   xmm1, [rel scalar_one]
    addss   xmm1, xmm0
    movss   xmm0, [rsp]
    divss   xmm0, xmm1
    jmp     .silu_store
.silu_negative:
    call    fast_expf_scalar_safe      ; xmm0 = exp(gate)
    movss   xmm1, [rel scalar_one]
    addss   xmm1, xmm0
    mulss   xmm0, [rsp]
    divss   xmm0, xmm1
.silu_store:
    mulss   xmm0, [rsp + 4]
    movss   [r12 + r14*4], xmm0
    inc     r14
    jmp     .silu_loop
.silu_done:
    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; dst[i] += src[i], scalar SSE2. rdi=dst, rsi=src, rdx=n.
vec_add_scalar_safe:
    xor     eax, eax
.add_loop:
    cmp     rax, rdx
    jae     .add_done
    movss   xmm0, [rdi + rax*4]
    addss   xmm0, [rsi + rax*4]
    movss   [rdi + rax*4], xmm0
    inc     rax
    jmp     .add_loop
.add_done:
    ret

; float dot_f32_scalar_safe(const float *a, const float *b, uint64 n).
; Ordered scalar accumulation avoids AVX/FMA requirements; rdi=a, rsi=b, rdx=n.
dot_f32_scalar_safe:
    xorps   xmm0, xmm0
    xor     eax, eax
.dot_loop:
    cmp     rax, rdx
    jae     .dot_done
    movss   xmm1, [rdi + rax*4]
    mulss   xmm1, [rsi + rax*4]
    addss   xmm0, xmm1
    inc     rax
    jmp     .dot_loop
.dot_done:
    ret

; void saxpy_f32_scalar_safe(float *dst, const float *src, uint64 n, float alpha).
; dst[i] += alpha * src[i]; rdi=dst, rsi=src, rdx=n, xmm0=alpha.
saxpy_f32_scalar_safe:
    xor     eax, eax
.saxpy_loop:
    cmp     rax, rdx
    jae     .saxpy_done
    movss   xmm1, [rsi + rax*4]
    mulss   xmm1, xmm0
    addss   xmm1, [rdi + rax*4]
    movss   [rdi + rax*4], xmm1
    inc     rax
    jmp     .saxpy_loop
.saxpy_done:
    ret

; uint64 argmax_f32_scalar_safe(const float *x, uint64 n).
; Strict comparison preserves the earliest index for equal values.
argmax_f32_scalar_safe:
    xor     eax, eax
    movss   xmm0, [rdi]
    mov     rcx, 1
.argmax_loop:
    cmp     rcx, rsi
    jae     .argmax_done
    movss   xmm1, [rdi + rcx*4]
    ucomiss xmm1, xmm0
    jbe     .argmax_next
    movaps  xmm0, xmm1
    mov     rax, rcx
.argmax_next:
    inc     rcx
    jmp     .argmax_loop
.argmax_done:
    ret

; uint64 sample_top_p_scalar_safe(logits, probs, vocab, temp, topp, rng_state).
; Keeps the same xorshift64* and max-probability threshold as sample_top_p.
sample_top_p_scalar_safe:
    push    rbx
    push    r12
    push    r13
    push    r14
    sub     rsp, 24                     ; preserve 16-byte call alignment
    mov     r12, rdi                    ; logits
    mov     r13, rsi                    ; probabilities
    mov     r14, rdx                    ; vocab
    mov     rbx, rcx                    ; RNG state
    movss   [rsp], xmm1                 ; top-p
    movss   xmm2, [rel scalar_one]
    divss   xmm2, xmm0                  ; inverse temperature
    movss   [rsp + 4], xmm2
    xor     eax, eax
.sample_scale:
    cmp     rax, r14
    jae     .sample_softmax
    movss   xmm0, [r12 + rax*4]
    mulss   xmm0, [rsp + 4]
    movss   [r13 + rax*4], xmm0
    inc     rax
    jmp     .sample_scale
.sample_softmax:
    mov     rdi, r13
    mov     rsi, r14
    call    softmax_scalar_safe

    ; xorshift64*: top 24 product bits produce u in [0,1).
    mov     rax, [rbx]
    mov     rdx, rax
    shr     rdx, 12
    xor     rax, rdx
    mov     rdx, rax
    shl     rdx, 25
    xor     rax, rdx
    mov     rdx, rax
    shr     rdx, 27
    xor     rax, rdx
    mov     [rbx], rax
    mov     rdx, 0x2545F4914F6CDD1D
    imul    rax, rdx
    shr     rax, 40
    cvtsi2ss xmm0, eax
    mulss   xmm0, [rel scalar_inv_2p24]
    movss   [rsp + 12], xmm0            ; u/target

    movss   xmm5, [rel scalar_one]
    subss   xmm5, [rsp]                 ; 1 - topp
    ucomiss xmm5, [rel scalar_tiny]
    jbe     .sample_full_cdf

    movss   xmm3, [r13]
    mov     rcx, 1
.sample_max:
    cmp     rcx, r14
    jae     .sample_threshold
    movss   xmm4, [r13 + rcx*4]
    ucomiss xmm4, xmm3
    jbe     .sample_max_next
    movaps  xmm3, xmm4
.sample_max_next:
    inc     rcx
    jmp     .sample_max
.sample_threshold:
    mulss   xmm3, xmm5                 ; threshold=max_prob*(1-top_p)
    movss   [rsp + 8], xmm3
    xorps   xmm6, xmm6
    xor     ecx, ecx
.sample_kept_sum:
    cmp     rcx, r14
    jae     .sample_kept_target
    movss   xmm7, [r13 + rcx*4]
    ucomiss xmm7, xmm3
    jb      .sample_kept_next
    addss   xmm6, xmm7
.sample_kept_next:
    inc     rcx
    jmp     .sample_kept_sum
.sample_kept_target:
    mulss   xmm0, xmm6
    movss   [rsp + 12], xmm0
    xorps   xmm6, xmm6
    xor     eax, eax
    xor     edx, edx                    ; last kept index
.sample_filtered_cdf:
    cmp     rax, r14
    jae     .sample_return_last
    movss   xmm7, [r13 + rax*4]
    ucomiss xmm7, [rsp + 8]
    jb      .sample_filtered_next
    mov     rdx, rax
    addss   xmm6, xmm7
    ucomiss xmm6, [rsp + 12]
    jae     .sample_return_current
.sample_filtered_next:
    inc     rax
    jmp     .sample_filtered_cdf
.sample_return_last:
    mov     rax, rdx
    jmp     .sample_return
.sample_return_current:
    jmp     .sample_return

.sample_full_cdf:
    xorps   xmm6, xmm6
    xor     eax, eax
.sample_full_loop:
    cmp     rax, r14
    jae     .sample_full_last
    addss   xmm6, [r13 + rax*4]
    ucomiss xmm6, [rsp + 12]
    jae     .sample_return
    inc     rax
    jmp     .sample_full_loop
.sample_full_last:
    lea     rax, [r14 - 1]
.sample_return:
    add     rsp, 24
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; float fp16_to_f32_safe(uint16_t half_bits), return bits in xmm0.
fp16_to_f32_safe:
    movzx   eax, di
    mov     edx, eax
    and     edx, 0x8000
    shl     edx, 16                     ; sign bit
    and     eax, 0x7fff
    mov     ecx, eax
    shr     ecx, 10                     ; exponent
    and     ecx, 31
    and     eax, 0x3ff                  ; fraction
    test    ecx, ecx
    jz      .half_subnormal
    cmp     ecx, 31
    je      .half_special
    add     ecx, 112                     ; rebias 15 -> 127
    shl     ecx, 23
    shl     eax, 13
    or      eax, ecx
    or      eax, edx
    jmp     .half_return
.half_subnormal:
    test    eax, eax
    jz      .half_zero
    mov     ecx, -14
.half_normalize:
    test    eax, 0x400
    jnz     .half_subnormal_ready
    shl     eax, 1
    dec     ecx
    jmp     .half_normalize
.half_subnormal_ready:
    and     eax, 0x3ff
    add     ecx, 127
    shl     ecx, 23
    shl     eax, 13
    or      eax, ecx
    or      eax, edx
    jmp     .half_return
.half_special:
    mov     ecx, 255
    shl     ecx, 23
    shl     eax, 13
    or      eax, ecx
    or      eax, edx
    jmp     .half_return
.half_zero:
    mov     eax, edx
.half_return:
    movd    xmm0, eax
    ret

; matmul_set_fp16_safe(uint64 is_fp16).
matmul_set_fp16_safe:
    xor     eax, eax
    test    rdi, rdi
    setnz   al
    mov     [rel scalar_q8_fp16], eax
    ret

; dequant_row_q8_0_scalar_safe(row_ptr, out, K), K a multiple of 32.
dequant_row_q8_0_scalar_safe:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; row
    mov     r13, rsi                    ; output
    mov     r14, rdx                    ; K
    lea     r15, [r12 + r14]            ; scales
    mov     rbx, r14
    shr     rbx, 5                      ; number of blocks
    xor     r10d, r10d                  ; block index
.dequant_block:
    cmp     r10, rbx
    jae     .dequant_done
    cmp     dword [rel scalar_q8_fp16], 0
    je      .dequant_scale_f32
    movzx   edi, word [r15 + r10*2]
    call    fp16_to_f32_safe
    movaps  xmm3, xmm0
    jmp     .dequant_scale_ready
.dequant_scale_f32:
    movss   xmm3, [r15 + r10*4]
.dequant_scale_ready:
    mov     rax, r10
    shl     rax, 5                      ; block offset
    lea     r8, [r12 + rax]
    lea     r9, [r13 + rax*4]
    xor     ecx, ecx
.dequant_value:
    cmp     ecx, 32
    jae     .dequant_next
    movsx   edx, byte [r8 + rcx]
    cvtsi2ss xmm1, edx
    mulss   xmm1, xmm3
    movss   [r9 + rcx*4], xmm1
    inc     ecx
    jmp     .dequant_value
.dequant_next:
    inc     r10
    jmp     .dequant_block
.dequant_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; dequant_row_q4_0_scalar_safe(row_ptr, out, K), K a multiple of 32.
; Each block stores an fp16 scale followed by 16 bytes of low/high nibbles.
dequant_row_q4_0_scalar_safe:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, r14
    shr     r15, 5
    xor     ebx, ebx
.q4_dequant_block:
    cmp     rbx, r15
    jae     .q4_dequant_done
    mov     rax, rbx
    imul    rax, 18
    movzx   edi, word [r12 + rax]
    call    fp16_to_f32_safe
    movaps  xmm3, xmm0
    mov     rax, rbx
    imul    rax, 18
    lea     r8, [r12 + rax + 2]
    mov     r9, rbx
    shl     r9, 5
    lea     r10, [r13 + r9*4]
    xor     ecx, ecx
.q4_dequant_pair:
    cmp     ecx, 16
    jae     .q4_dequant_next
    movzx   edx, byte [r8 + rcx]
    mov     eax, edx
    and     eax, 15
    sub     eax, 8
    cvtsi2ss xmm1, eax
    mulss   xmm1, xmm3
    movss   [r10 + rcx*4], xmm1
    shr     edx, 4
    sub     edx, 8
    cvtsi2ss xmm1, edx
    mulss   xmm1, xmm3
    mov     eax, ecx
    add     eax, 16
    movss   [r10 + rax*4], xmm1
    inc     ecx
    jmp     .q4_dequant_pair
.q4_dequant_next:
    inc     rbx
    jmp     .q4_dequant_block
.q4_dequant_done:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; matmul_q8_0_range_scalar_safe(W, x, out, K, row0, row1).
; Accumulates Q8 weights against FP32 activations for the scalar fallback.
matmul_q8_0_range_scalar_safe:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 48                     ; row ptr, block, count, stride, row end
    mov     r12, rdi                    ; W
    mov     r13, rsi                    ; x
    mov     r14, rdx                    ; output
    mov     r15, rcx                    ; K
    mov     rbx, r8                     ; row index
    mov     [rsp + 32], r9              ; row end
    mov     rax, r15
    shr     rax, 5
    mov     [rsp + 16], rax             ; block count
    mov     rax, r15                    ; row stride begins with K bytes
    cmp     dword [rel scalar_q8_fp16], 0
    je      .matmul_stride_f32
    mov     rdx, r15
    shr     rdx, 4
    add     rax, rdx
    jmp     .matmul_stride_ready
.matmul_stride_f32:
    mov     rdx, r15
    shr     rdx, 3
    add     rax, rdx
.matmul_stride_ready:
    mov     [rsp + 24], rax
.matmul_row:
    cmp     rbx, [rsp + 32]
    jae     .matmul_done
    mov     rax, rbx
    imul    rax, [rsp + 24]
    lea     rax, [r12 + rax]
    mov     [rsp], rax                 ; row pointer
    mov     qword [rsp + 8], 0         ; block index
    xorps   xmm5, xmm5                 ; row accumulator
.matmul_block:
    mov     rax, [rsp + 8]
    cmp     rax, [rsp + 16]
    jae     .matmul_store
    cmp     dword [rel scalar_q8_fp16], 0
    je      .matmul_scale_f32
    mov     rdi, [rsp]
    add     rdi, r15
    mov     rax, [rsp + 8]
    movzx   edi, word [rdi + rax*2]
    call    fp16_to_f32_safe
    movaps  xmm3, xmm0
    jmp     .matmul_scale_ready
.matmul_scale_f32:
    mov     rdi, [rsp]
    add     rdi, r15
    mov     rax, [rsp + 8]
    movss   xmm3, [rdi + rax*4]
.matmul_scale_ready:
    mov     rax, [rsp + 8]
    shl     rax, 5
    mov     rdi, [rsp]
    add     rdi, rax                    ; quantized-weight block
    mov     rdx, [rsp + 8]
    shl     rdx, 7
    lea     rsi, [r13 + rdx]            ; activation block
    xor     ecx, ecx
    xorps   xmm4, xmm4
.matmul_dot:
    cmp     ecx, 32
    jae     .matmul_dot_done
    movsx   eax, byte [rdi + rcx]
    cvtsi2ss xmm0, eax
    mulss   xmm0, [rsi + rcx*4]
    addss   xmm4, xmm0
    inc     ecx
    jmp     .matmul_dot
.matmul_dot_done:
    mulss   xmm4, xmm3
    addss   xmm5, xmm4
    inc     qword [rsp + 8]
    jmp     .matmul_block
.matmul_store:
    movss   [r14 + rbx*4], xmm5
    inc     rbx
    jmp     .matmul_row
.matmul_done:
    add     rsp, 48
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; Baseline-safe Q4_0 x FP32 row-range matvec. Each packed block is half scale
; plus 16 bytes; low/high nibbles decode the first/second 16 values.
matmul_q4_0_range_scalar_safe:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; align calls; blocks/stride/index/row ptr
    mov     r12, rdi                    ; W
    mov     r13, rsi                    ; x
    mov     r14, rdx                    ; output
    mov     r15, rcx                    ; K
    mov     rbx, r8                     ; row index
    mov     rbp, r9                     ; row end
    mov     rax, r15
    shr     rax, 5
    mov     [rsp], rax                  ; blocks per row
    imul    rax, 18
    mov     [rsp + 8], rax              ; row stride
.q4_row:
    cmp     rbx, rbp
    jae     .q4_done
    mov     rax, rbx
    imul    rax, [rsp + 8]
    lea     rax, [r12 + rax]
    mov     [rsp + 32], rax             ; row pointer
    mov     qword [rsp + 16], 0         ; block index
    xorps   xmm5, xmm5                  ; row accumulator
.q4_block:
    mov     rax, [rsp + 16]
    cmp     rax, [rsp]
    jae     .q4_store
    mov     rdx, rax
    imul    rdx, 18
    mov     rdi, [rsp + 32]
    movzx   edi, word [rdi + rdx]
    call    fp16_to_f32_safe
    movaps  xmm3, xmm0                  ; block scale
    mov     rax, [rsp + 16]
    imul    rax, 18
    mov     rdi, [rsp + 32]
    lea     rdi, [rdi + rax + 2]        ; packed nibble bytes
    mov     rax, [rsp + 16]
    shl     rax, 7
    lea     rsi, [r13 + rax]            ; activation block
    xor     ecx, ecx
    xorps   xmm4, xmm4                  ; block dot
.q4_pair:
    cmp     ecx, 16
    jae     .q4_pair_done
    movzx   edx, byte [rdi + rcx]
    mov     eax, edx
    and     eax, 15
    sub     eax, 8
    cvtsi2ss xmm0, eax
    mulss   xmm0, [rsi + rcx*4]
    addss   xmm4, xmm0
    shr     edx, 4
    sub     edx, 8
    cvtsi2ss xmm0, edx
    mov     eax, ecx
    add     eax, 16
    mulss   xmm0, [rsi + rax*4]
    addss   xmm4, xmm0
    inc     ecx
    jmp     .q4_pair
.q4_pair_done:
    mulss   xmm4, xmm3
    addss   xmm5, xmm4
    inc     qword [rsp + 16]
    jmp     .q4_block
.q4_store:
    movss   [r14 + rbx*4], xmm5
    inc     rbx
    jmp     .q4_row
.q4_done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

section .rodata
align 4
expf_lo: dd -87.33654
expf_hi: dd 88.37626
scalar_one: dd 1.0
scalar_zero: dd 0.0
scalar_inv_2p24: dd 5.960464477539063e-8
scalar_tiny: dd 1.0e-5

section .data
align 8
rope_mscale_safe: dq 1.0
scalar_q8_fp16: dd 0

section .rodata
align 16
safe_sign_mask: dq 0x8000000000000000
safe_one: dq 1.0
safe_yarn_2pi32: dq 201.06192982974676
safe_yarn_2pi: dq 6.283185307179586
safe_yarn_eps: dq 0.001
safe_yarn_0p1: dq 0.1

section .note.GNU-stack noalloc noexec nowrite progbits
