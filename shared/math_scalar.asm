; Baseline x86-64 scalar math routines. This file uses legacy SSE and x87 only.
bits 64
default rel

section .text
global fast_expf_scalar_safe
global rope_apply_scalar_safe
global rmsnorm_scalar_safe
global softmax_scalar_safe
global silu_mul_scalar_safe
global vec_add_scalar_safe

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

section .rodata
align 4
expf_lo: dd -87.33654
expf_hi: dd 88.37626
scalar_one: dd 1.0
scalar_zero: dd 0.0
