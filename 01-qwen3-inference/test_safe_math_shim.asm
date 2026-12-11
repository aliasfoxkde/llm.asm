bits 64
default rel

section .text
global test_fast_sincosf
extern fast_sincosf_safe

; C-callable adapter for the assembly convention that returns sin in xmm0 and
; cos in xmm1. The C ABI does not expose a scalar function's second XMM result.
; rdi=sin_out, rsi=cos_out, xmm0=angle.
test_fast_sincosf:
    push    r12
    push    r13
    sub     rsp, 8
    mov     r12, rdi
    mov     r13, rsi
    call    fast_sincosf_safe
    movss   [r12], xmm0
    movss   [r13], xmm1
    add     rsp, 8
    pop     r13
    pop     r12
    ret
