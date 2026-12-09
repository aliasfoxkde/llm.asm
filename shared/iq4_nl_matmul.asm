; Baseline-safe scalar IQ4_NL x Q8_0 dot product for one row.
; Both formats cover 32 values per block; Q8_0 blocks are 34 bytes.

bits 64
default rel

global iq4_nl_dot_q8_0_scalar_safe
global iq4_nl_dot_q8_0_ssse3
extern fp16_to_f32_safe

section .rodata
align 16
iq4_nl_values: db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
align 16
iq4_nl_nibble_mask: times 16 db 0x0f
align 16
iq4_nl_madd_ones: times 8 dw 1
align 16
iq4_nl_sign_one: times 16 db 1

section .text

iq4_nl_dot_q8_0_scalar_safe:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    test    rdi, rdi
    jz      .invalid
    test    rsi, rsi
    jz      .invalid
    test    rdx, rdx
    jz      .invalid
    test    rcx, rcx
    jz      .invalid
    mov     eax, 0xffffffff
    cmp     rdx, rax
    ja      .invalid

    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    xorps   xmm7, xmm7
.block_loop:
    movzx   edi, word [r12]
    call    fp16_to_f32_safe wrt ..plt
    movss   [rsp], xmm0
    movzx   edi, word [r13]
    call    fp16_to_f32_safe wrt ..plt
    mulss   xmm0, [rsp]                 ; upstream d = d_q8 * d_iq4
    movss   [rsp + 4], xmm0
    mov     dword [rsp + 8], 0          ; packed byte index
    mov     dword [rsp + 12], 0         ; low-nibble integer sum
    mov     dword [rsp + 16], 0         ; high-nibble integer sum
.pair_loop:
    mov     ecx, [rsp + 8]
    movzx   eax, byte [r12 + rcx + 2]
    mov     ebx, eax
    and     eax, 15
    shr     ebx, 4
    lea     rdx, [rel iq4_nl_values]
    movsx   eax, byte [rdx + rax]
    movsx   ebx, byte [rdx + rbx]
    mov     ecx, [rsp + 8]
    movsx   r8d, byte [r13 + rcx + 2]
    movsx   r9d, byte [r13 + rcx + 18]
    imul    r8d, eax
    imul    r9d, ebx
    add     [rsp + 12], r8d
    add     [rsp + 16], r9d
    inc     dword [rsp + 8]
    cmp     dword [rsp + 8], 16
    jb      .pair_loop

    mov     eax, [rsp + 12]
    add     eax, [rsp + 16]
    cvtsi2ss xmm1, eax
    mulss   xmm1, [rsp + 4]
    addss   xmm7, xmm1
    add     r12, 18
    add     r13, 34
    dec     r14
    jnz     .block_loop
    movss   [r15], xmm7
    xor     eax, eax
    jmp     .return
.invalid:
    mov     eax, 1
.return:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; SSSE3 IQ4_NL x Q8_0 dot. Q4 lookup values become unsigned magnitudes and
; PSIGNB applies each code's sign to the corresponding Q8 value before the
; exact integer reduction. The checked C dispatcher falls back for Q8 -128.
iq4_nl_dot_q8_0_ssse3:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40
    test    rdi, rdi
    jz      .invalid_ssse3
    test    rsi, rsi
    jz      .invalid_ssse3
    test    rdx, rdx
    jz      .invalid_ssse3
    test    rcx, rcx
    jz      .invalid_ssse3
    mov     eax, 0xffffffff
    cmp     rdx, rax
    ja      .invalid_ssse3

    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     dword [rsp], 0             ; ordered F32 block accumulator
.block_loop_ssse3:
    movzx   edi, word [r12]
    call    fp16_to_f32_safe wrt ..plt
    movss   [rsp + 8], xmm0            ; IQ4_NL block scale
    movzx   edi, word [r13]
    call    fp16_to_f32_safe wrt ..plt
    mulss   xmm0, [rsp + 8]            ; upstream d = d_q8 * d_iq4
    movss   [rsp + 4], xmm0

    movdqu  xmm0, [r12 + 2]           ; sixteen packed low/high nibbles
    movdqa  xmm1, xmm0
    pand    xmm1, [rel iq4_nl_nibble_mask]
    movdqa  xmm2, xmm0
    psrlw   xmm2, 4
    pand    xmm2, [rel iq4_nl_nibble_mask]
    movdqa  xmm3, xmm1                ; low-nibble lookup indices
    movdqa  xmm4, xmm2                ; high-nibble lookup indices
    movdqa  xmm1, [rel iq4_nl_values]
    movdqa  xmm2, [rel iq4_nl_values]
    pshufb  xmm1, xmm3
    pshufb  xmm2, xmm4

    pxor    xmm7, xmm7
    movdqa  xmm3, xmm7
    pcmpgtb xmm3, xmm1                ; low code sign mask
    movdqa  xmm4, xmm7
    pcmpgtb xmm4, xmm2                ; high code sign mask
    por     xmm3, [rel iq4_nl_sign_one] ; PSIGNB uses zero to clear its value
    por     xmm4, [rel iq4_nl_sign_one]
    pabsb  xmm1, xmm1                 ; unsigned magnitudes, at most 127
    pabsb  xmm2, xmm2

    movdqu  xmm5, [r13 + 2]           ; Q8 values 0..15
    movdqu  xmm6, [r13 + 18]          ; Q8 values 16..31
    psignb  xmm5, xmm3
    psignb  xmm6, xmm4
    pmaddubsw xmm1, xmm5
    pmaddubsw xmm2, xmm6
    pmaddwd xmm1, [rel iq4_nl_madd_ones]
    pmaddwd xmm2, [rel iq4_nl_madd_ones]
    paddd   xmm1, xmm2
    movdqa  xmm2, xmm1
    pshufd  xmm2, xmm2, 0x4e
    paddd   xmm1, xmm2
    movdqa  xmm2, xmm1
    pshufd  xmm2, xmm2, 0xb1
    paddd   xmm1, xmm2
    movd    eax, xmm1
    cvtsi2ss xmm0, eax
    mulss   xmm0, [rsp + 4]
    addss   xmm0, [rsp]
    movss   [rsp], xmm0

    add     r12, 18
    add     r13, 34
    dec     r14
    jnz     .block_loop_ssse3
    movss   xmm0, [rsp]
    movss   [r15], xmm0
    xor     eax, eax
    jmp     .return_ssse3
.invalid_ssse3:
    mov     eax, 1
.return_ssse3:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret
