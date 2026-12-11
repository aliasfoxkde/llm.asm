; Baseline-safe scalar IQ4_XS x Q8_K dot product for one row.
; Each IQ4_XS/Q8_K block covers 256 values in 136/292 bytes.

bits 64
default rel

global iq4_xs_dot_q8_k_scalar_safe
global iq4_xs_dot_q8_k_sse41_safe
extern fp16_to_f32_safe

section .rodata
align 16
iq4_xs_values: db -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
align 16
iq4_xs_nibble_mask: times 16 db 15
align 16
iq4_xs_ones: times 8 dw 1

section .text

iq4_xs_dot_q8_k_scalar_safe:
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
    mov     dword [rsp + 16], 0
.block_loop:
    movzx   edi, word [r12]
    call    fp16_to_f32_safe wrt ..plt
    movss   xmm1, [r13]
    mulss   xmm1, xmm0
    movss   [rsp + 4], xmm1
    xor     ebx, ebx
.subblock_loop:
    mov     ecx, ebx
    shr     ecx, 1
    movzx   eax, byte [r12 + rcx + 4]
    test    bl, 1
    jz      .scale_low
    shr     eax, 4
.scale_low:
    and     eax, 15
    mov     ecx, ebx
    shl     ecx, 1
    movzx   edx, word [r12 + 2]
    shr     edx, cl
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    cvtsi2ss xmm1, eax
    mulss   xmm1, [rsp + 4]
    movss   [rsp + 8], xmm1
    mov     dword [rsp + 12], 0
    xor     r9d, r9d
.value_loop:
    mov     ecx, ebx
    shl     ecx, 4
    add     ecx, r9d
    movzx   eax, byte [r12 + rcx + 8]
    mov     edx, eax
    and     eax, 15
    shr     edx, 4
    lea     rcx, [rel iq4_xs_values]
    movsx   eax, byte [rcx + rax]
    movsx   edx, byte [rcx + rdx]
    mov     ecx, ebx
    shl     ecx, 5
    add     ecx, r9d
    movsx   r8d, byte [r13 + rcx + 4]
    movsx   r10d, byte [r13 + rcx + 20]
    imul    r8d, eax
    imul    r10d, edx
    add     [rsp + 12], r8d
    add     [rsp + 12], r10d
    inc     r9d
    cmp     r9d, 16
    jb      .value_loop

    cvtsi2ss xmm2, dword [rsp + 12]
    mulss   xmm2, [rsp + 8]
    addss   xmm2, [rsp + 16]
    movss   [rsp + 16], xmm2
    inc     ebx
    cmp     ebx, 8
    jb      .subblock_loop

    add     r12, 136
    add     r13, 292
    dec     r14
    jnz     .block_loop
    movss   xmm7, [rsp + 16]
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

%macro IQ4XS_DOT_CHUNK 3
    movdqa  xmm1, [rsp + %1]
%if %3 != 0
    psrldq  xmm1, %3
%endif
    pmovsxbw xmm1, xmm1
    movdqu  xmm2, [r13 + r9 + %2 + 4]
%if %3 != 0
    psrldq  xmm2, %3
%endif
    pmovsxbw xmm2, xmm2
    pmullw  xmm1, xmm2
    pmaddwd xmm1, [rel iq4_xs_ones]
    paddd   xmm6, xmm1
%endmacro

; SSE4.1 path: decode nibbles with PSHUFB, multiply signed byte lanes,
; and reduce each eight-pair chunk without overflowing 16-bit products.
iq4_xs_dot_q8_k_sse41_safe:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 72
    test    rdi, rdi
    jz      .sse_invalid
    test    rsi, rsi
    jz      .sse_invalid
    test    rdx, rdx
    jz      .sse_invalid
    test    rcx, rcx
    jz      .sse_invalid
    mov     eax, 0xffffffff
    cmp     rdx, rax
    ja      .sse_invalid

    mov     r12, rdi
    mov     r13, rsi
    mov     r14, rdx
    mov     r15, rcx
    mov     dword [rsp + 16], 0
.sse_block_loop:
    movzx   edi, word [r12]
    call    fp16_to_f32_safe wrt ..plt
    movss   xmm1, [r13]
    mulss   xmm1, xmm0
    movss   [rsp + 4], xmm1
    xor     ebx, ebx
.sse_subblock_loop:
    mov     ecx, ebx
    shr     ecx, 1
    movzx   eax, byte [r12 + rcx + 4]
    test    bl, 1
    jz      .sse_scale_low
    shr     eax, 4
.sse_scale_low:
    and     eax, 15
    mov     ecx, ebx
    shl     ecx, 1
    movzx   edx, word [r12 + 2]
    shr     edx, cl
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    cvtsi2ss xmm1, eax
    mulss   xmm1, [rsp + 4]
    movss   [rsp + 8], xmm1

    mov     ecx, ebx
    shl     ecx, 4
    movdqu  xmm0, [r12 + rcx + 8]
    movdqa  xmm1, xmm0
    pand    xmm0, [rel iq4_xs_nibble_mask]
    psrlw   xmm1, 4
    pand    xmm1, [rel iq4_xs_nibble_mask]
    movdqa  xmm2, [rel iq4_xs_values]
    pshufb  xmm2, xmm0
    movdqa  xmm3, [rel iq4_xs_values]
    pshufb  xmm3, xmm1
    movdqa  [rsp + 32], xmm2
    movdqa  [rsp + 48], xmm3

    mov     r9d, ebx
    shl     r9d, 5
    pxor    xmm6, xmm6
    IQ4XS_DOT_CHUNK 32, 0, 0
    IQ4XS_DOT_CHUNK 32, 0, 8
    IQ4XS_DOT_CHUNK 48, 16, 0
    IQ4XS_DOT_CHUNK 48, 16, 8
    phaddd  xmm6, xmm6
    phaddd  xmm6, xmm6
    movd    eax, xmm6
    cvtsi2ss xmm2, eax
    mulss   xmm2, [rsp + 8]
    addss   xmm2, [rsp + 16]
    movss   [rsp + 16], xmm2

    inc     ebx
    cmp     ebx, 8
    jb      .sse_subblock_loop
    add     r12, 136
    add     r13, 292
    dec     r14
    jnz     .sse_block_loop
    movss   xmm7, [rsp + 16]
    movss   [r15], xmm7
    xor     eax, eax
    jmp     .sse_return
.sse_invalid:
    mov     eax, 1
.sse_return:
    add     rsp, 72
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
