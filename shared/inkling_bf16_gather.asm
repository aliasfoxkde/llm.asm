bits 64
default rel

section .text
global inkling_bf16_gather_rows

; int gather(const uint16_t *tensor, uint64_t vocab, uint64_t width,
;            const uint32_t *ids, uint64_t rows, float *output)
; SysV: rdi, rsi, rdx, rcx, r8, r9. Returns 0 on success.
inkling_bf16_gather_rows:
    test    rdi, rdi
    jz      .invalid
    test    rsi, rsi
    jz      .invalid
    test    rdx, rdx
    jz      .invalid
    test    rcx, rcx
    jz      .invalid
    test    r8, r8
    jz      .invalid
    test    r9, r9
    jz      .invalid

    ; Validate tensor and output address arithmetic before writing anything.
    mov     r10, -1
    shr     r10, 1
    cmp     rdx, r10
    ja      .overflow
    mov     r10, rdx                ; width
    mov     rax, rsi
    mul     r10
    test    rdx, rdx
    jnz     .overflow
    mov     r11, -1
    shr     r11, 1
    cmp     rax, r11
    ja      .overflow
    mov     r11, rax
    shl     r11, 1
    add     r11, rdi
    jc      .overflow

    mov     rax, r8
    mul     r10
    test    rdx, rdx
    jnz     .overflow
    mov     r11, -1
    shr     r11, 2
    cmp     rax, r11
    ja      .overflow
    mov     r11, rax
    shl     r11, 2
    add     r11, r9
    jc      .overflow
    mov     r11, r8
    shl     r11, 2
    add     r11, rcx
    jc      .overflow

    ; Reject an invalid ID before producing any output.
    xor     r11d, r11d
.validate_ids:
    cmp     r11, r8
    jae     .validated
    mov     eax, [rcx + r11*4]
    cmp     rax, rsi
    jae     .bad_id
    inc     r11
    jmp     .validate_ids

.validated:
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, r10                ; width
    mov     r13, r8                 ; row count
    mov     r14, r9                 ; output base
    mov     r15, rdi                ; tensor base
    xor     r11d, r11d              ; row index
.row_loop:
    cmp     r11, r13
    jae     .success
    mov     eax, [rcx + r11*4]
    imul    rax, r12
    lea     rsi, [r15 + rax*2]
    mov     rax, r11
    imul    rax, r12
    lea     r9, [r14 + rax*4]
    mov     r10, r12
.vector_loop:
    cmp     r10, 8
    jb      .scalar_loop
    movdqu  xmm0, [rsi]
    movdqa  xmm1, xmm0
    pxor    xmm2, xmm2
    punpcklwd xmm0, xmm2
    punpckhwd xmm1, xmm2
    pslld   xmm0, 16
    pslld   xmm1, 16
    movdqu  [r9], xmm0
    movdqu  [r9 + 16], xmm1
    add     rsi, 16
    add     r9, 32
    sub     r10, 8
    jmp     .vector_loop
.scalar_loop:
    test    r10, r10
    jz      .next_row
    movzx   eax, word [rsi]
    shl     eax, 16
    mov     [r9], eax
    add     rsi, 2
    add     r9, 4
    dec     r10
    jmp     .scalar_loop
.next_row:
    inc     r11
    jmp     .row_loop
.success:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    xor     eax, eax
    ret
.invalid:
    mov     eax, 1
    ret
.overflow:
    mov     eax, 2
    ret
.bad_id:
    mov     eax, 3
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
