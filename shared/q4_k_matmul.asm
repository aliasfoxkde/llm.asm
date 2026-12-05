; Baseline-safe scalar Q4_K x Q8_K dot product for one row.
; int q4_k_dot_q8_k_scalar_safe(const void *q4_row, const void *q8_blocks,
;                                uint64_t nblocks, float *output)
; Q4_K blocks are 144 bytes; Q8_K activation blocks are 292 bytes.

bits 64
default rel

global q4_k_dot_q8_k_scalar_safe
extern fp16_to_f32_safe

section .text

q4_k_dot_q8_k_scalar_safe:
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

    mov     r12, rdi                    ; Q4_K row
    mov     r13, rsi                    ; Q8_K activation
    mov     r14, rdx                    ; blocks remaining
    mov     r15, rcx                    ; output
    xorps   xmm7, xmm7

.block_loop:
    movzx   edi, word [r12]
    call    fp16_to_f32_safe
    movss   [rsp], xmm0                 ; d
    movzx   edi, word [r12 + 2]
    call    fp16_to_f32_safe
    movss   [rsp + 4], xmm0             ; dmin
    movss   xmm0, [r13]
    movss   [rsp + 8], xmm0             ; Q8_K d
    mov     dword [rsp + 12], 0         ; element index

.element_loop:
    mov     eax, [rsp + 12]
    mov     r8d, eax
    shr     r8d, 6                      ; 64-element group, 0..3
    and     eax, 63
    mov     r9d, eax
    shr     r9d, 5                      ; nibble group, 0..1
    and     eax, 31
    mov     r10d, eax                   ; lane, 0..31
    lea     ebx, [r8d*2 + r9d]          ; scale/min index j

    ; Scale/min unpack follows ggml get_scale_min_k4.
    cmp     ebx, 4
    jae     .unpack_high
    movzx   eax, byte [r12 + rbx + 4]
    and     eax, 63
    mov     [rsp + 16], eax             ; scale
    movzx   eax, byte [r12 + rbx + 8]
    and     eax, 63
    mov     [rsp + 20], eax             ; minimum
    jmp     .scale_ready
.unpack_high:
    lea     ecx, [ebx + 4]
    movzx   eax, byte [r12 + rcx + 4]
    and     eax, 15
    lea     ecx, [ebx - 4]
    movzx   edx, byte [r12 + rcx + 4]
    shr     edx, 6
    shl     edx, 4
    or      eax, edx
    mov     [rsp + 16], eax
    lea     ecx, [ebx + 4]
    movzx   eax, byte [r12 + rcx + 4]
    shr     eax, 4
    lea     ecx, [ebx]
    movzx   edx, byte [r12 + rcx + 4]
    shr     edx, 6
    shl     edx, 4
    or      eax, edx
    mov     [rsp + 20], eax
.scale_ready:

    ; Q4 nibble, low half then high half of each 64-value group.
    mov     ecx, r8d
    shl     ecx, 5
    add     ecx, r10d
    add     ecx, 16
    movzx   eax, byte [r12 + rcx]
    test    r9d, r9d
    jnz     .high_nibble
    and     eax, 15
    jmp     .nibble_ready
.high_nibble:
    shr     eax, 4
.nibble_ready:
    mov     [rsp + 24], eax             ; quant

    ; weight = (d * scale * quant) - (dmin * minimum).
    cvtsi2ss xmm1, dword [rsp + 16]
    mulss   xmm1, [rsp]
    cvtsi2ss xmm2, dword [rsp + 24]
    mulss   xmm1, xmm2
    cvtsi2ss xmm3, dword [rsp + 20]
    mulss   xmm3, [rsp + 4]
    subss   xmm1, xmm3

    ; activation = Q8_K d * signed code.
    mov     ecx, [rsp + 12]
    movsx   eax, byte [r13 + rcx + 4]
    mov     [rsp + 28], eax
    cvtsi2ss xmm2, eax
    mulss   xmm2, [rsp + 8]
    mulss   xmm1, xmm2
    addss   xmm7, xmm1

    inc     dword [rsp + 12]
    cmp     dword [rsp + 12], 256
    jb      .element_loop

    add     r12, 144
    add     r13, 292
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
