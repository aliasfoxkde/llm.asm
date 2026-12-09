; Baseline-safe scalar IQ2_XXS x Q8_K dot product for one row.
; IQ2_XXS has eight 32-value groups per 256-value block.

bits 64
default rel

global iq2_xxs_dot_q8_k_scalar_safe
global iq2_xxs_dot_q8_k_ssse3
extern fp16_to_f32_safe

section .text

iq2_xxs_dot_q8_k_scalar_safe:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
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
    mov     dword [rsp + 40], 0        ; ordered F32 block accumulator
.block_loop:
    movzx   edi, word [r12]
    call    fp16_to_f32_safe wrt ..plt
    movss   [rsp], xmm0
    movss   xmm0, [r13]
    movss   [rsp + 4], xmm0
    mulss   xmm0, [rsp]
    movss   [rsp + 44], xmm0          ; upstream d = weight_d * activation_d
    mov     dword [rsp + 8], 0         ; block integer sum
    mov     dword [rsp + 16], 0        ; group index
.group_loop:
    mov     eax, [rsp + 16]
    lea     rdx, [r12 + rax*8 + 2]
    mov     eax, [rdx]
    mov     [rsp + 32], eax            ; packed grid indices
    mov     eax, [rdx + 4]
    mov     [rsp + 36], eax            ; packed signs and scale
    mov     ecx, eax
    shr     ecx, 28
    lea     ecx, [rcx*2 + 1]
    mov     [rsp + 28], ecx            ; odd scale 1..31
    mov     dword [rsp + 12], 0        ; group integer sum
    mov     dword [rsp + 20], 0        ; lane index
.lane_loop:
    mov     ecx, [rsp + 20]
    mov     eax, [rsp + 32]
    shl     ecx, 3
    mov     edx, eax
    shr     edx, cl
    and     edx, 255
    lea     r11, [rel iq2xxs_grid_u8]
    lea     r11, [r11 + rdx*8]
    mov     ecx, [rsp + 20]
    imul    ecx, ecx, 7
    mov     eax, [rsp + 36]
    shr     eax, cl
    and     eax, 127
    lea     rdx, [rel iq2xxs_signs]
    movzx   ebx, byte [rdx + rax]
    mov     eax, [rsp + 16]
    shl     eax, 5
    mov     ecx, [rsp + 20]
    lea     eax, [eax + ecx*8 + 4]
    lea     r10, [r13 + rax]
    mov     dword [rsp + 24], 0        ; element index
.element_loop:
    mov     ecx, [rsp + 24]
    movsx   eax, byte [r11 + rcx]
    movsx   edx, byte [r10 + rcx]
    imul    edx, eax
    bt      ebx, ecx
    jnc     .positive
    neg     edx
.positive:
    add     [rsp + 12], edx
    inc     dword [rsp + 24]
    cmp     dword [rsp + 24], 8
    jb      .element_loop
    inc     dword [rsp + 20]
    cmp     dword [rsp + 20], 4
    jb      .lane_loop
    mov     eax, [rsp + 12]
    imul    eax, [rsp + 28]
    add     [rsp + 8], eax
    inc     dword [rsp + 16]
    cmp     dword [rsp + 16], 8
    jb      .group_loop

    cvtsi2ss xmm0, dword [rsp + 8]
    mulss   xmm0, [rsp + 44]
    addss   xmm0, [rsp + 40]
    movss   [rsp + 40], xmm0
    add     r12, 66
    add     r13, 292
    dec     r14
    jnz     .block_loop
    mov     eax, 0x3e000000             ; 0.125f, IQ2_XXS scale factor
    movd    xmm0, eax
    movss   xmm1, [rsp + 40]
    mulss   xmm1, xmm0
    movss   [r15], xmm1
    xor     eax, eax
    jmp     .return
.invalid:
    mov     eax, 1
.return:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

; SSSE3 implementation. It keeps the scalar path's per-block integer reduction
; and F32 accumulation order while replacing each eight-value dot with maddubs.
iq2_xxs_dot_q8_k_ssse3:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56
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
    movss   [rsp + 4], xmm0
    movss   xmm0, [r13]
    mulss   xmm0, [rsp + 4]
    movss   [rsp + 8], xmm0            ; Q8_K scale * IQ2_XXS scale
    mov     dword [rsp + 12], 0        ; ordered integer block accumulator
    mov     dword [rsp + 16], 0        ; 32-value group index
.group_loop_ssse3:
    mov     ecx, [rsp + 16]
    lea     rdx, [r12 + rcx*8 + 2]
    mov     eax, [rdx]
    mov     [rsp + 36], eax            ; four grid indices
    mov     eax, [rdx + 4]
    mov     [rsp + 32], eax            ; four sign indices and odd scale
    mov     ecx, eax
    shr     ecx, 28
    lea     ecx, [rcx*2 + 1]
    mov     [rsp + 28], ecx
    mov     dword [rsp + 24], 0
    mov     dword [rsp + 20], 0        ; eight-value lane index
.lane_loop_ssse3:
    mov     eax, [rsp + 36]
    mov     ecx, [rsp + 20]
    shl     ecx, 3
    shr     eax, cl
    and     eax, 255
    lea     r11, [rel iq2xxs_grid_u8]
    lea     r11, [r11 + rax*8]

    mov     eax, [rsp + 32]
    mov     ecx, [rsp + 20]
    imul    ecx, ecx, 7
    shr     eax, cl
    and     eax, 127
    lea     r10, [rel iq2xxs_signmask_ssse3]
    lea     r10, [r10 + rax*8]

    mov     eax, [rsp + 16]
    shl     eax, 5
    lea     r9, [r13 + rax + 4]
    mov     ecx, [rsp + 20]
    lea     r9, [r9 + rcx*8]

    movq    xmm0, [r9]
    movq    xmm1, [r10]
    psignb  xmm0, xmm1
    movq    xmm2, [r11]
    pmaddubsw xmm2, xmm0
    mov     eax, [rsp + 28]
    movd    xmm3, eax
    pshuflw xmm3, xmm3, 0
    pshufd  xmm3, xmm3, 0
    pmaddwd xmm2, xmm3
    movdqa  xmm4, xmm2
    pshufd  xmm4, xmm4, 0x4e
    paddd   xmm2, xmm4
    movdqa  xmm4, xmm2
    pshufd  xmm4, xmm4, 0xb1
    paddd   xmm2, xmm4
    movd    eax, xmm2
    add     [rsp + 24], eax

    inc     dword [rsp + 20]
    cmp     dword [rsp + 20], 4
    jb      .lane_loop_ssse3

    mov     eax, [rsp + 24]
    add     [rsp + 12], eax
    mov     dword [rsp + 24], 0
    inc     dword [rsp + 16]
    cmp     dword [rsp + 16], 8
    jb      .group_loop_ssse3

    cvtsi2ss xmm0, dword [rsp + 12]
    mulss   xmm0, [rsp + 8]
    addss   xmm0, [rsp]
    movss   [rsp], xmm0
    add     r12, 66
    add     r13, 292
    dec     r14
    jnz     .block_loop_ssse3

    mov     eax, 0x3e000000            ; 0.125f, IQ2_XXS scale factor
    movd    xmm0, eax
    movss   xmm1, [rsp]
    mulss   xmm1, xmm0
    movss   [r15], xmm1
    xor     eax, eax
    jmp     .return_ssse3
.invalid_ssse3:
    mov     eax, 1
.return_ssse3:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

%include "iq2_xxs_tables.inc"
