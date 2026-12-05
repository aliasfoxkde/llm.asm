; Baseline-safe scalar Q5_K x Q8_K dot product for one row.
;
; int q5_k_dot_q8_k_scalar_safe(const void *q5_row, const void *q8_blocks,
;                               uint64_t nblocks, float *output)
; Q5_K blocks are 176 bytes. Q8_K blocks use GGML's 292-byte layout:
; f32 scale, 256 signed codes, and sixteen int16 block sums. The sums are not
; needed by this scalar implementation but remain part of the input ABI.

bits 64
default rel

global q5_k_dot_q8_k_scalar_safe
extern fp16_to_f32_safe

section .text

q5_k_dot_q8_k_scalar_safe:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; aligned calls and local float/int slots

    test    rdi, rdi
    jz      .invalid
    test    rsi, rsi
    jz      .invalid
    test    rdx, rdx
    jz      .invalid
    test    rcx, rcx
    jz      .invalid
    mov     eax, 0xffffffff
    cmp     rdx, rax                    ; bound row byte-offset arithmetic
    ja      .invalid

    mov     r12, rdi                    ; Q5_K block pointer
    mov     r13, rsi                    ; Q8_K block pointer
    mov     r14, rdx                    ; blocks remaining
    mov     r15, rcx                    ; output pointer
    xorps   xmm7, xmm7                  ; ordered FP32 accumulator

.block_loop:
    movzx   edi, word [r12]             ; Q5_K d (FP16)
    call    fp16_to_f32_safe
    movss   [rsp], xmm0                 ; d5
    movzx   edi, word [r12 + 2]         ; Q5_K dmin (FP16)
    call    fp16_to_f32_safe
    movss   [rsp + 4], xmm0             ; dmin5
    movss   xmm0, [r13]                 ; Q8_K d (FP32)
    movss   [rsp + 8], xmm0
    mov     dword [rsp + 16], 0         ; element index in this 256-value block

.element_loop:
    mov     ebx, [rsp + 16]             ; i, 0..255
    mov     r8d, ebx
    shr     r8d, 5                     ; Q5_K scale/min group, 0..7
    cmp     r8d, 4
    jae     .scale_min_high

    movzx   eax, byte [r12 + r8 + 4]
    and     eax, 63
    mov     [rsp + 20], eax             ; scale
    movzx   eax, byte [r12 + r8 + 8]
    and     eax, 63
    mov     [rsp + 24], eax             ; min
    jmp     .scale_min_ready

.scale_min_high:
    ; Packed upper groups follow GGML's get_scale_min_k4 mapping.
    movzx   eax, byte [r12 + r8 + 8]
    mov     edx, eax
    and     eax, 15
    movzx   ecx, byte [r12 + r8]
    shr     ecx, 6
    shl     ecx, 4
    or      eax, ecx
    mov     [rsp + 20], eax             ; scale

    mov     eax, edx
    shr     eax, 4
    movzx   ecx, byte [r12 + r8 + 4]
    shr     ecx, 6
    shl     ecx, 4
    or      eax, ecx
    mov     [rsp + 24], eax             ; min

.scale_min_ready:
    ; Q5_K code layout: each 64 values share 32 low-nibble bytes and
    ; 32 high-bit bytes; groups alternate low and high nibbles.
    mov     eax, ebx
    mov     edx, eax
    and     edx, 31                     ; lane within the 32-value group
    shr     eax, 6                      ; pair number, 0..3
    shl     eax, 5
    add     eax, edx                    ; byte index within ql/qh
    mov     r9d, eax
    movzx   eax, byte [r12 + r9 + 48]   ; ql
    test    ebx, 32
    jz      .low_nibble
    shr     eax, 4
    jmp     .nibble_ready
.low_nibble:
    and     eax, 15
.nibble_ready:
    mov     r11d, eax                   ; five-bit code, low four bits
    mov     ecx, ebx
    shr     ecx, 5
    and     ecx, 1                      ; low/high group within pair
    mov     edx, ebx
    shr     edx, 6
    shl     edx, 1
    add     ecx, edx                    ; high bit index
    mov     edx, 1
    shl     edx, cl
    mov     eax, ebx
    and     eax, 31
    movzx   eax, byte [r12 + rax + 16]  ; qh is reused across all 4 pairs
    test    eax, edx
    jz      .code_ready
    add     r11d, 16
.code_ready:
    ; weight = (d5 * scale) * code - dmin5 * min
    cvtsi2ss xmm1, dword [rsp + 20]
    mulss   xmm1, [rsp]
    cvtsi2ss xmm2, r11d
    mulss   xmm1, xmm2
    cvtsi2ss xmm2, dword [rsp + 24]
    mulss   xmm2, [rsp + 4]
    subss   xmm1, xmm2

    ; activation = Q8_K d * signed code
    movsx   eax, byte [r13 + rbx + 4]
    cvtsi2ss xmm2, eax
    mulss   xmm2, [rsp + 8]
    mulss   xmm1, xmm2
    addss   xmm7, xmm1

    inc     dword [rsp + 16]
    cmp     dword [rsp + 16], 256
    jb      .element_loop

    add     r12, 176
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
