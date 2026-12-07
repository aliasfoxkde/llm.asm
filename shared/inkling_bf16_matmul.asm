; Baseline-safe scalar BF16 x BF16 dot product and bounded matrix-vector projection.
; GGML BF16 vec_dot rounds F32 activations to BF16 using round-to-nearest-even.

bits 64
default rel

global bf16_f32_dot_scalar_safe
global bf16_f32_matvec_scalar_safe
global bf16_f32_dot_sse2_safe
global bf16_f32_matvec_sse2_safe
global bf16_f32_matvec_batch4_sse2_safe
global bf16_f32_matvec_batch8_sse2_safe

section .text

; int bf16_f32_dot_scalar_safe(const uint16_t *weights, const float *activation,
;                              uint64_t input_width, float *output)
bf16_f32_dot_scalar_safe:
    push    rbx
    test    rdi, rdi
    jz      .dot_invalid
    test    rsi, rsi
    jz      .dot_invalid
    test    rdx, rdx
    jz      .dot_invalid
    test    rcx, rcx
    jz      .dot_invalid
    cmp     edx, 0xffffffff              ; bound indexed loads to 32-bit widths
    ja      .dot_invalid

    mov     r8, rdi                     ; BF16 row
    mov     r9, rsi                     ; F32 activation
    mov     r10, rdx                    ; input width
    mov     r11, rcx                    ; output pointer
    xor     ebx, ebx
    xorps   xmm7, xmm7                  ; ordered FP32 accumulation

.dot_loop:
    movzx   eax, word [r8 + rbx*2]
    shl     eax, 16
    movd    xmm0, eax                   ; widened BF16 weight

    movd    xmm1, dword [r9 + rbx*4]
    movd    eax, xmm1
    mov     edx, eax
    shr     edx, 16
    and     edx, 1                      ; tie-to-even bit
    add     eax, 0x7fff
    add     eax, edx
    and     eax, 0xffff0000
    movd    xmm1, eax                   ; rounded BF16 activation

    mulss   xmm0, xmm1
    addss   xmm7, xmm0
    inc     rbx
    cmp     rbx, r10
    jb      .dot_loop

    movss   [r11], xmm7
    xor     eax, eax
    jmp     .dot_return

.dot_invalid:
    mov     eax, 1
.dot_return:
    pop     rbx
    ret

; int bf16_f32_matvec_scalar_safe(const uint16_t *matrix, const float *activation,
;                                 uint64_t input_width, uint64_t total_rows,
;                                 uint64_t first_row, uint64_t row_count,
;                                 float *output)
; matrix is row-major BF16 and output starts at output[0] for the selected range.

; SSE2 candidate: four independent FP32 accumulators, round-to-nearest-even
; BF16 activation conversion, no over-read, and an ordered scalar tail.
; int bf16_f32_dot_sse2_safe(const uint16_t *weights, const float *activation,
;                            uint64_t input_width, float *output)
bf16_f32_dot_sse2_safe:
    push    rbx
    sub     rsp, 16
    test    rdi, rdi
    jz      .sse2_dot_invalid
    test    rsi, rsi
    jz      .sse2_dot_invalid
    test    rdx, rdx
    jz      .sse2_dot_invalid
    cmp     edx, 0xffffffff              ; bound indexed loads to 32-bit widths
    ja      .sse2_dot_invalid
    test    rcx, rcx
    jz      .sse2_dot_invalid

    mov     r8, rdi
    mov     r9, rsi
    mov     r10, rdx
    mov     r11, rcx
    xor     ebx, ebx
    pxor    xmm7, xmm7

.sse2_dot_vector_loop:
    lea     rax, [rbx + 4]
    cmp     rax, r10
    ja      .sse2_dot_tail
    movq    xmm0, [r8 + rbx*2]          ; exactly four BF16 values, no over-read
    pxor    xmm3, xmm3
    punpcklwd xmm0, xmm3
    pslld   xmm0, 16

    movups  xmm1, [r9 + rbx*4]
    movdqa  xmm2, xmm1
    psrld   xmm2, 16
    pand    xmm2, [rel bf16_lsb_mask]
    paddd   xmm1, [rel bf16_rne_bias]
    paddd   xmm1, xmm2
    pand    xmm1, [rel bf16_high_mask]
    mulps   xmm0, xmm1
    addps   xmm7, xmm0
    add     rbx, 4
    jmp     .sse2_dot_vector_loop

.sse2_dot_tail:
    movups  [rsp], xmm7
.sse2_dot_tail_loop:
    cmp     rbx, r10
    jae     .sse2_dot_reduce
    movzx   eax, word [r8 + rbx*2]
    shl     eax, 16
    movd    xmm0, eax
    movd    xmm1, dword [r9 + rbx*4]
    movd    eax, xmm1
    mov     edx, eax
    shr     edx, 16
    and     edx, 1
    add     eax, 0x7fff
    add     eax, edx
    and     eax, 0xffff0000
    movd    xmm1, eax
    mulss   xmm0, xmm1
    mov     eax, ebx
    and     eax, 3
    movss   xmm2, [rsp + rax*4]
    addss   xmm2, xmm0
    movss   [rsp + rax*4], xmm2
    inc     rbx
    jmp     .sse2_dot_tail_loop

.sse2_dot_reduce:
    movss   xmm0, [rsp]
    movss   xmm1, [rsp + 8]
    addss   xmm0, xmm1                  ; lane 0 + lane 2
    movss   xmm1, [rsp + 4]
    movss   xmm2, [rsp + 12]
    addss   xmm1, xmm2                  ; lane 1 + lane 3
    addss   xmm0, xmm1
    movss   [r11], xmm0
    xor     eax, eax
    jmp     .sse2_dot_return

.sse2_dot_invalid:
    mov     eax, 1
.sse2_dot_return:
    add     rsp, 16
    pop     rbx
    ret

section .rodata align=16
bf16_lsb_mask: times 4 dd 1
bf16_rne_bias: times 4 dd 0x7fff
bf16_high_mask: times 4 dd 0xffff0000
section .text

bf16_f32_matvec_scalar_safe:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    test    rdi, rdi
    jz      .matvec_invalid
    test    rsi, rsi
    jz      .matvec_invalid
    test    rdx, rdx
    jz      .matvec_invalid
    mov     rax, 0xffffffff
    cmp     rdx, rax                    ; retain practical indexed loop bound
    ja      .matvec_invalid
    test    rcx, rcx
    jz      .matvec_invalid
    cmp     r8, rcx
    jae     .matvec_invalid
    test    r9, r9
    jz      .matvec_invalid
    mov     rax, rcx
    sub     rax, r8
    cmp     r9, rax
    ja      .matvec_invalid
    mov     rax, [rsp + 96]             ; seventh SysV argument: output
    test    rax, rax
    jz      .matvec_invalid

    mov     r12, rdi                    ; matrix
    mov     r13, rsi                    ; shared activation
    mov     r14, rdx                    ; input width
    mov     rbp, r8                     ; first row
    mov     [rsp + 16], r9              ; rows remaining
    mov     r15, rax                    ; output

    mov     r10, rdx
    shl     r10, 1                      ; row bytes = input_width * sizeof(BF16)
    jc      .matvec_invalid
    mov     rax, rcx
    mul     r10                         ; validate matrix byte extent
    test    rdx, rdx
    jnz     .matvec_invalid
    mov     [rsp + 24], r10             ; row stride
    mov     rax, rbp
    mul     r10
    test    rdx, rdx
    jnz     .matvec_invalid
    add     r12, rax

.matvec_row_loop:
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     rcx, r15
    call    bf16_f32_dot_scalar_safe
    test    eax, eax
    jnz     .matvec_invalid
    add     r12, [rsp + 24]
    add     r15, 4
    dec     qword [rsp + 16]
    jnz     .matvec_row_loop

    xor     eax, eax
    jmp     .matvec_return

.matvec_invalid:
    mov     eax, 1
.matvec_return:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

bf16_f32_matvec_sse2_safe:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40

    test    rdi, rdi
    jz      .sse2_matvec_invalid
    test    rsi, rsi
    jz      .sse2_matvec_invalid
    test    rdx, rdx
    jz      .sse2_matvec_invalid
    mov     rax, 0xffffffff
    cmp     rdx, rax                    ; retain practical indexed loop bound
    ja      .sse2_matvec_invalid
    test    rcx, rcx
    jz      .sse2_matvec_invalid
    cmp     r8, rcx
    jae     .sse2_matvec_invalid
    test    r9, r9
    jz      .sse2_matvec_invalid
    mov     rax, rcx
    sub     rax, r8
    cmp     r9, rax
    ja      .sse2_matvec_invalid
    mov     rax, [rsp + 96]             ; seventh SysV argument: output
    test    rax, rax
    jz      .sse2_matvec_invalid

    mov     r12, rdi                    ; matrix
    mov     r13, rsi                    ; shared activation
    mov     r14, rdx                    ; input width
    mov     rbp, r8                     ; first row
    mov     [rsp + 16], r9              ; rows remaining
    mov     r15, rax                    ; output

    mov     r10, rdx
    shl     r10, 1                      ; row bytes = input_width * sizeof(BF16)
    jc      .sse2_matvec_invalid
    mov     rax, rcx
    mul     r10                         ; validate matrix byte extent
    test    rdx, rdx
    jnz     .sse2_matvec_invalid
    mov     [rsp + 24], r10             ; row stride
    mov     rax, rbp
    mul     r10
    test    rdx, rdx
    jnz     .sse2_matvec_invalid
    add     r12, rax

.sse2_matvec_row_loop:
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     rcx, r15
    call    bf16_f32_dot_sse2_safe
    test    eax, eax
    jnz     .sse2_matvec_invalid
    add     r12, [rsp + 24]
    add     r15, 4
    dec     qword [rsp + 16]
    jnz     .sse2_matvec_row_loop

    xor     eax, eax
    jmp     .sse2_matvec_return

.sse2_matvec_invalid:
    mov     eax, 1
.sse2_matvec_return:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; Process four token-major activation rows while each group of four weights stays
; in registers. Output is token-major [4, row_count].
%macro BATCH4_ACCUMULATE_TAIL 2
    movss   xmm1, [%1 + rbx*4]
    movd    eax, xmm1
    mov     edx, eax
    shr     edx, 16
    and     edx, 1
    add     eax, 0x7fff
    add     eax, edx
    and     eax, 0xffff0000
    movd    xmm1, eax
    mulss   xmm1, xmm8
    mov     eax, ebx
    and     eax, 3
    movss   xmm2, [rsp + %2 + rax*4]
    addss   xmm2, xmm1
    movss   [rsp + %2 + rax*4], xmm2
%endmacro

%macro BATCH4_REDUCE_STORE 2
    movss   xmm0, [rsp + %1]
    movss   xmm1, [rsp + %1 + 8]
    addss   xmm0, xmm1
    movss   xmm1, [rsp + %1 + 4]
    movss   xmm2, [rsp + %1 + 12]
    addss   xmm1, xmm2
    addss   xmm0, xmm1
    movss   [%2], xmm0
%endmacro

%macro BATCH4_ROUND_ACTIVATION 0
    movdqa  xmm2, xmm1
    psrld   xmm2, 16
    pand    xmm2, [rel bf16_lsb_mask]
    paddd   xmm1, [rel bf16_rne_bias]
    paddd   xmm1, xmm2
    pand    xmm1, [rel bf16_high_mask]
%endmacro

%macro BATCH8_ACCUMULATE_TAIL 2
    movss   xmm0, [%1 + rbx*4]
    movd    eax, xmm0
    mov     edx, eax
    shr     edx, 16
    and     edx, 1
    add     eax, 0x7fff
    add     eax, edx
    and     eax, 0xffff0000
    movd    xmm0, eax
    mulss   xmm0, xmm12
    mov     eax, ebx
    and     eax, 3
    movss   xmm1, [rsp + %2 + rax*4]
    addss   xmm1, xmm0
    movss   [rsp + %2 + rax*4], xmm1
%endmacro

%macro BATCH8_REDUCE_STORE 2
    movss   xmm0, [rsp + %1]
    movss   xmm1, [rsp + %1 + 8]
    addss   xmm0, xmm1
    movss   xmm1, [rsp + %1 + 4]
    movss   xmm2, [rsp + %1 + 12]
    addss   xmm1, xmm2
    addss   xmm0, xmm1
    movss   [%2], xmm0
%endmacro

%macro BATCH8_ROUND_ACTIVATION 0
    movdqa  xmm1, xmm0
    psrld   xmm1, 16
    pand    xmm1, [rel bf16_lsb_mask]
    paddd   xmm0, [rel bf16_rne_bias]
    paddd   xmm0, xmm1
    pand    xmm0, [rel bf16_high_mask]
%endmacro

; int bf16_f32_matvec_batch4_sse2_safe(const uint16_t *matrix,
;                                      const float *activations,
;                                      uint64_t input_width, uint64_t row_count,
;                                      float *outputs)
; Activations and outputs are token-major arrays with exactly four tokens.
bf16_f32_matvec_batch4_sse2_safe:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72

    test    rdi, rdi
    jz      .batch4_invalid
    test    rsi, rsi
    jz      .batch4_invalid
    test    rdx, rdx
    jz      .batch4_invalid
    mov     rax, 0xffffffff
    cmp     rdx, rax
    ja      .batch4_invalid
    test    rcx, rcx
    jz      .batch4_invalid
    cmp     rcx, rax
    ja      .batch4_invalid
    test    r8, r8
    jz      .batch4_invalid

    mov     r12, rdi                    ; current matrix row
    mov     r13, rsi                    ; token 0 activations
    mov     r14, rdx                    ; input width
    mov     r15, rcx                    ; rows remaining
    mov     rbp, r8                     ; token 0 output base

    mov     rax, r14
    shl     rax, 1
    jc      .batch4_invalid
    mov     [rsp + 64], rax             ; matrix row stride
    mul     r15                         ; validate matrix extent
    test    rdx, rdx
    jnz     .batch4_invalid

    mov     r10, r14
    shl     r10, 2                      ; activation stride
    mov     r8, r13
    add     r8, r10                     ; token 1
    lea     rdi, [r13 + r10*2]          ; token 2
    lea     rsi, [rdi + r10]            ; token 3
    mov     r9, r15
    shl     r9, 2                      ; output token stride
    mov     r10, r9
    shl     r10, 1                     ; output token 2 stride
    xor     r11d, r11d                  ; output row index

.batch4_row_loop:
    pxor    xmm4, xmm4
    pxor    xmm5, xmm5
    pxor    xmm6, xmm6
    pxor    xmm7, xmm7
    xor     ebx, ebx

.batch4_vector_loop:
    lea     rax, [rbx + 4]
    cmp     rax, r14
    ja      .batch4_vector_done
    movq    xmm0, [r12 + rbx*2]         ; load each BF16 weight once
    pxor    xmm3, xmm3
    punpcklwd xmm0, xmm3
    pslld   xmm0, 16
    movaps  xmm8, xmm0

    movups  xmm1, [r13 + rbx*4]
    BATCH4_ROUND_ACTIVATION
    movaps  xmm2, xmm8
    mulps   xmm2, xmm1
    addps   xmm4, xmm2

    movups  xmm1, [r8 + rbx*4]
    BATCH4_ROUND_ACTIVATION
    movaps  xmm2, xmm8
    mulps   xmm2, xmm1
    addps   xmm5, xmm2

    movups  xmm1, [rdi + rbx*4]
    BATCH4_ROUND_ACTIVATION
    movaps  xmm2, xmm8
    mulps   xmm2, xmm1
    addps   xmm6, xmm2

    movups  xmm1, [rsi + rbx*4]
    BATCH4_ROUND_ACTIVATION
    movaps  xmm2, xmm8
    mulps   xmm2, xmm1
    addps   xmm7, xmm2

    add     rbx, 4
    jmp     .batch4_vector_loop

.batch4_vector_done:
    movups  [rsp], xmm4
    movups  [rsp + 16], xmm5
    movups  [rsp + 32], xmm6
    movups  [rsp + 48], xmm7

.batch4_tail_loop:
    cmp     rbx, r14
    jae     .batch4_reduce
    movzx   eax, word [r12 + rbx*2]
    shl     eax, 16
    movd    xmm8, eax
    BATCH4_ACCUMULATE_TAIL r13, 0
    BATCH4_ACCUMULATE_TAIL r8, 16
    BATCH4_ACCUMULATE_TAIL rdi, 32
    BATCH4_ACCUMULATE_TAIL rsi, 48
    inc     rbx
    jmp     .batch4_tail_loop

.batch4_reduce:
    lea     rax, [rbp + r11*4]
    BATCH4_REDUCE_STORE 0, rax
    lea     rdx, [rax + r9]
    BATCH4_REDUCE_STORE 16, rdx
    lea     rdx, [rax + r10]
    BATCH4_REDUCE_STORE 32, rdx
    add     rdx, r9
    BATCH4_REDUCE_STORE 48, rdx

    add     r12, [rsp + 64]
    inc     r11
    dec     r15
    jnz     .batch4_row_loop
    xor     eax, eax
    jmp     .batch4_return

.batch4_invalid:
    mov     eax, 1
.batch4_return:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; int bf16_f32_matvec_batch8_sse2_safe(const uint16_t *matrix,
;                                      const float *activations,
;                                      uint64_t input_width, uint64_t row_count,
;                                      float *outputs)
; Process eight token-major rows in one matrix pass, reusing each weight vector.
bf16_f32_matvec_batch8_sse2_safe:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 200

    test    rdi, rdi
    jz      .batch8_invalid
    test    rsi, rsi
    jz      .batch8_invalid
    test    rdx, rdx
    jz      .batch8_invalid
    mov     rax, 0xffffffff
    cmp     rdx, rax
    ja      .batch8_invalid
    test    rcx, rcx
    jz      .batch8_invalid
    cmp     rcx, rax
    ja      .batch8_invalid
    test    r8, r8
    jz      .batch8_invalid

    mov     r12, rdi                    ; current matrix row
    mov     r13, rsi                    ; token 0 activations
    mov     r14, rdx                    ; input width
    mov     r15, rcx                    ; rows remaining
    mov     rbp, r8                     ; token 0 output base

    mov     rax, r14
    shl     rax, 1
    jc      .batch8_invalid
    mov     [rsp + 192], rax            ; matrix row stride
    mul     r15                         ; validate matrix extent
    test    rdx, rdx
    jnz     .batch8_invalid

    mov     r10, r14
    shl     r10, 2                      ; activation stride
    lea     r8, [r13 + r10]             ; token 1
    lea     rdi, [r13 + r10*2]          ; token 2
    lea     rsi, [rdi + r10]            ; token 3
    lea     rdx, [rdi + r10*2]          ; token 4
    lea     rcx, [rdx + r10]            ; token 5
    lea     r9, [rdx + r10*2]           ; token 6
    lea     r10, [r9 + r10]             ; token 7

    mov     r11, r15
    shl     r11, 2                      ; output token stride
    mov     rax, rbp
    mov     [rsp + 128], rax
    add     rax, r11
    mov     [rsp + 136], rax
    add     rax, r11
    mov     [rsp + 144], rax
    add     rax, r11
    mov     [rsp + 152], rax
    add     rax, r11
    mov     [rsp + 160], rax
    add     rax, r11
    mov     [rsp + 168], rax
    add     rax, r11
    mov     [rsp + 176], rax
    add     rax, r11
    mov     [rsp + 184], rax
    mov     r11, rdx                    ; token 4; output addresses are already saved
    xor     ebx, ebx

.batch8_row_loop:
    pxor    xmm4, xmm4
    pxor    xmm5, xmm5
    pxor    xmm6, xmm6
    pxor    xmm7, xmm7
    pxor    xmm8, xmm8
    pxor    xmm9, xmm9
    pxor    xmm10, xmm10
    pxor    xmm11, xmm11
    xor     ebx, ebx

.batch8_vector_loop:
    lea     rax, [rbx + 4]
    cmp     rax, r14
    ja      .batch8_vector_done
    movq    xmm0, [r12 + rbx*2]         ; each weight vector loaded once
    pxor    xmm3, xmm3
    punpcklwd xmm0, xmm3
    pslld   xmm0, 16
    movaps  xmm12, xmm0

    movups  xmm0, [r13 + rbx*4]
    BATCH8_ROUND_ACTIVATION
    movaps  xmm2, xmm12
    mulps   xmm2, xmm0
    addps   xmm4, xmm2
    movups  xmm0, [r8 + rbx*4]
    BATCH8_ROUND_ACTIVATION
    movaps  xmm2, xmm12
    mulps   xmm2, xmm0
    addps   xmm5, xmm2
    movups  xmm0, [rdi + rbx*4]
    BATCH8_ROUND_ACTIVATION
    movaps  xmm2, xmm12
    mulps   xmm2, xmm0
    addps   xmm6, xmm2
    movups  xmm0, [rsi + rbx*4]
    BATCH8_ROUND_ACTIVATION
    movaps  xmm2, xmm12
    mulps   xmm2, xmm0
    addps   xmm7, xmm2
    movups  xmm0, [r11 + rbx*4]
    BATCH8_ROUND_ACTIVATION
    movaps  xmm2, xmm12
    mulps   xmm2, xmm0
    addps   xmm8, xmm2
    movups  xmm0, [rcx + rbx*4]
    BATCH8_ROUND_ACTIVATION
    movaps  xmm2, xmm12
    mulps   xmm2, xmm0
    addps   xmm9, xmm2
    movups  xmm0, [r9 + rbx*4]
    BATCH8_ROUND_ACTIVATION
    movaps  xmm2, xmm12
    mulps   xmm2, xmm0
    addps   xmm10, xmm2
    movups  xmm0, [r10 + rbx*4]
    BATCH8_ROUND_ACTIVATION
    movaps  xmm2, xmm12
    mulps   xmm2, xmm0
    addps   xmm11, xmm2
    add     rbx, 4
    jmp     .batch8_vector_loop

.batch8_vector_done:
    movups  [rsp], xmm4
    movups  [rsp + 16], xmm5
    movups  [rsp + 32], xmm6
    movups  [rsp + 48], xmm7
    movups  [rsp + 64], xmm8
    movups  [rsp + 80], xmm9
    movups  [rsp + 96], xmm10
    movups  [rsp + 112], xmm11

.batch8_tail_loop:
    cmp     rbx, r14
    jae     .batch8_reduce
    movzx   eax, word [r12 + rbx*2]
    shl     eax, 16
    movd    xmm12, eax
    BATCH8_ACCUMULATE_TAIL r13, 0
    BATCH8_ACCUMULATE_TAIL r8, 16
    BATCH8_ACCUMULATE_TAIL rdi, 32
    BATCH8_ACCUMULATE_TAIL rsi, 48
    BATCH8_ACCUMULATE_TAIL r11, 64
    BATCH8_ACCUMULATE_TAIL rcx, 80
    BATCH8_ACCUMULATE_TAIL r9, 96
    BATCH8_ACCUMULATE_TAIL r10, 112
    inc     rbx
    jmp     .batch8_tail_loop

.batch8_reduce:
    mov     rax, [rsp + 128]
    BATCH8_REDUCE_STORE 0, rax
    mov     rax, [rsp + 136]
    BATCH8_REDUCE_STORE 16, rax
    mov     rax, [rsp + 144]
    BATCH8_REDUCE_STORE 32, rax
    mov     rax, [rsp + 152]
    BATCH8_REDUCE_STORE 48, rax
    mov     rax, [rsp + 160]
    BATCH8_REDUCE_STORE 64, rax
    mov     rax, [rsp + 168]
    BATCH8_REDUCE_STORE 80, rax
    mov     rax, [rsp + 176]
    BATCH8_REDUCE_STORE 96, rax
    mov     rax, [rsp + 184]
    BATCH8_REDUCE_STORE 112, rax

    add     r12, [rsp + 192]
    add     qword [rsp + 128], 4
    add     qword [rsp + 136], 4
    add     qword [rsp + 144], 4
    add     qword [rsp + 152], 4
    add     qword [rsp + 160], 4
    add     qword [rsp + 168], 4
    add     qword [rsp + 176], 4
    add     qword [rsp + 184], 4
    dec     r15
    jnz     .batch8_row_loop
    xor     eax, eax
    jmp     .batch8_return

.batch8_invalid:
    mov     eax, 1
.batch8_return:
    add     rsp, 200
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
