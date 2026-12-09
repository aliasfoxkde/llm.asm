; Baseline-safe scalar Q6_K x Q8_K dot product for one row.
; int q6_k_dot_q8_k_scalar_safe(const void *q6_row, const void *q8_blocks,
;                                uint64_t nblocks, float *output)
; Q6_K blocks are 210 bytes; Q8_K blocks are 292 bytes.

bits 64
default rel

global q6_k_dot_q8_k_scalar_safe
extern fp16_to_f32_safe

section .text

q6_k_dot_q8_k_scalar_safe:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; aligned call and local slots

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

    mov     r12, rdi                    ; Q6_K row
    mov     r13, rsi                    ; Q8_K activation
    mov     r14, rdx                    ; blocks remaining
    mov     r15, rcx                    ; output pointer
    xorps   xmm7, xmm7

.block_loop:
    movzx   edi, word [r12 + 208]       ; Q6_K FP16 d
    call    fp16_to_f32_safe
    movss   [rsp], xmm0
    movss   xmm0, [r13]
    movss   [rsp + 8], xmm0             ; Q8_K FP32 d
    mov     dword [rsp + 4], 0          ; element index

.element_loop:
    mov     ebx, [rsp + 4]              ; i, 0..255
    mov     eax, ebx
    mov     r8d, eax
    shr     r8d, 7                      ; half, 0..1
    and     eax, 127
    mov     r9d, eax
    shr     r9d, 5                      ; 32-value group, 0..3
    and     eax, 31
    mov     r10d, eax                   ; lane, 0..31

    ; ql pair: groups 0/2 use lanes 0..31, groups 1/3 use lanes 32..63.
    mov     r11d, r9d
    and     r11d, 1
    shl     r11d, 5
    add     r11d, r10d
    mov     eax, r8d
    shl     eax, 6
    add     r11d, eax
    movzx   eax, byte [r12 + r11]       ; low packed byte
    cmp     r9d, 2
    jb      .low_nibble
    shr     eax, 4
    jmp     .nibble_ready
.low_nibble:
    and     eax, 15
.nibble_ready:
    ; Two high bits from qh complete the signed six-bit code.
    mov     r11d, r8d
    shl     r11d, 5
    add     r11d, r10d
    movzx   edx, byte [r12 + r11 + 128]
    mov     ecx, r9d
    shl     ecx, 1
    shr     edx, cl
    and     edx, 3
    shl     edx, 4
    or      eax, edx
    sub     eax, 32
    mov     [rsp + 12], eax             ; signed Q6 code

    ; Scale index = half*8 + group*2 + lane/16.
    mov     r11d, r8d
    shl     r11d, 3
    lea     r11d, [r11d + r9d*2]
    mov     eax, r10d
    shr     eax, 4
    add     r11d, eax
    movsx   r11d, byte [r12 + r11 + 192]

    ; weight = (d6 * signed_scale) * signed_code.
    cvtsi2ss xmm1, r11d
    mulss   xmm1, [rsp]
    cvtsi2ss xmm2, dword [rsp + 12]
    mulss   xmm1, xmm2

    ; activation = Q8_K d * signed_code.
    movsx   eax, byte [r13 + rbx + 4]
    mov     [rsp + 16], eax
    cvtsi2ss xmm2, eax
    mulss   xmm2, [rsp + 8]
    mulss   xmm1, xmm2
    addss   xmm7, xmm1

    inc     dword [rsp + 4]
    cmp     dword [rsp + 4], 256
    jb      .element_loop

    add     r12, 210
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
