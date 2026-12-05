; Baseline-safe scalar IQ4_NL x Q8_0 dot product for one row.
; Both formats cover 32 values per block; Q8_0 blocks are 34 bytes.

bits 64
default rel

global iq4_nl_dot_q8_0_scalar_safe
extern fp16_to_f32_safe

section .rodata
align 16
iq4_nl_values: db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113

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
