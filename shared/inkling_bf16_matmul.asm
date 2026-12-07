; Baseline-safe scalar BF16 x BF16 dot product and bounded matrix-vector projection.
; GGML BF16 vec_dot rounds F32 activations to BF16 using round-to-nearest-even.

bits 64
default rel

global bf16_f32_dot_scalar_safe
global bf16_f32_matvec_scalar_safe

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
    mov     rax, 0x7fffffffffffffff
    cmp     rdx, rax                    ; bound element byte offsets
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

section .note.GNU-stack noalloc noexec nowrite progbits
