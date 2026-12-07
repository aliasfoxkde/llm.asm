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
global q5_k_matvec_q8_k_scalar_safe
global quantize_q8_k_scalar_safe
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

; int q5_k_matvec_q8_k_scalar_safe(const void *q5_matrix, const void *q8_blocks,
;                                  uint64_t nblocks, uint64_t total_rows,
;                                  uint64_t first_row, uint64_t row_count,
;                                  float *output)
; Writes row_count FP32 results starting at output[0], reading rows
; [first_row, first_row + row_count) from a row-major Q5_K matrix.
q5_k_matvec_q8_k_scalar_safe:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; aligned calls and local slots

    test    rdi, rdi
    jz      .matvec_invalid
    test    rsi, rsi
    jz      .matvec_invalid
    test    rdx, rdx
    jz      .matvec_invalid
    mov     eax, 0xffffffff
    cmp     rdx, rax
    ja      .matvec_invalid
    test    rcx, rcx
    jz      .matvec_invalid
    cmp     rcx, rax
    ja      .matvec_invalid
    cmp     r8, rcx
    jae     .matvec_invalid
    test    r9, r9
    jz      .matvec_invalid
    mov     rax, rcx
    sub     rax, r8                    ; remaining rows from first_row
    cmp     r9, rax
    ja      .matvec_invalid
    mov     rax, [rsp + 96]            ; seventh SysV argument: output
    test    rax, rax
    jz      .matvec_invalid

    mov     r12, rdi                   ; matrix base
    mov     r13, rsi                   ; shared Q8_K activation
    mov     r14, rdx                   ; Q5_K/Q8_K blocks per row
    mov     rbp, r8                    ; first row
    mov     [rsp + 16], r9             ; rows remaining
    mov     r15, rax                   ; output base

    mov     r10, rdx
    imul    r10, 176                   ; bytes per Q5_K row
    mov     rax, rcx
    mul     r10                        ; reject total-matrix byte-size overflow
    test    rdx, rdx
    jnz     .matvec_invalid
    mov     [rsp + 24], r10            ; row stride survives row-dot calls
    mov     rax, rbp
    imul    rax, r10                   ; validated by total_rows * row_stride
    add     r12, rax

.matvec_row_loop:
    mov     rdi, r12
    mov     rsi, r13
    mov     rdx, r14
    mov     rcx, r15
    call    q5_k_dot_q8_k_scalar_safe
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

; int quantize_q8_k_scalar_safe(const float *activation, uint64_t nblocks,
;                               void *q8_blocks)
; Packs nblocks of 256 FP32 inputs into GGML's 292-byte Q8_K blocks.
quantize_q8_k_scalar_safe:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 56                     ; aligned MXCSR and local slots

    test    rdi, rdi
    jz      .quant_invalid
    test    rsi, rsi
    jz      .quant_invalid
    test    rdx, rdx
    jz      .quant_invalid
    mov     eax, 0xffffffff
    cmp     rsi, rax
    ja      .quant_invalid

    mov     r12, rdi                    ; FP32 input
    mov     r14, rsi                    ; blocks remaining
    mov     r13, rdx                    ; packed Q8_K output
    stmxcsr [rsp + 32]
    mov     eax, [rsp + 32]
    and     eax, 0xffff9fff             ; use nearest-even for code conversion
    mov     [rsp + 36], eax
    ldmxcsr [rsp + 36]

.quant_block_loop:
    mov     dword [rsp], 0              ; absolute maximum
    mov     dword [rsp + 4], 0          ; signed value at that maximum
    xor     ebx, ebx

.quant_find_max:
    movss   xmm0, [r12 + rbx*4]
    movd    eax, xmm0
    mov     edx, eax
    and     edx, 0x7f800000
    cmp     edx, 0x7f800000             ; reject NaN/Inf before quantizing this block
    je      .quant_invalid_restore
    and     eax, 0x7fffffff
    movd    xmm1, eax
    ucomiss xmm1, [rsp]
    jbe     .quant_next_max
    movss   [rsp], xmm1
    movss   [rsp + 4], xmm0
.quant_next_max:
    inc     ebx
    cmp     ebx, 256
    jb      .quant_find_max

    movss   xmm0, [rsp]
    xorps   xmm1, xmm1
    ucomiss xmm0, xmm1
    jne     .quant_nonzero

    ; All-zero block: canonical zero scale, codes, and bsums.
    mov     rdi, r13
    xor     eax, eax
    mov     ecx, 73                     ; 292 / 4
    cld
    rep stosd
    jmp     .quant_next_block

.quant_nonzero:
    mov     eax, 0xc2fe0000             ; -127.0f
    movd    xmm0, eax
    divss   xmm0, [rsp + 4]             ; inverse scale
    movss   [rsp + 8], xmm0
    mov     eax, 0x3f800000             ; 1.0f
    movd    xmm1, eax
    divss   xmm1, xmm0                  ; stored scale
    movss   [rsp + 12], xmm1
    movss   [r13], xmm1

    mov     dword [rsp + 16], 0         ; element index
    xor     r10d, r10d                  ; sum for current 16-code group
.quant_code_loop:
    mov     ebx, [rsp + 16]
    movss   xmm0, [r12 + rbx*4]
    mulss   xmm0, [rsp + 8]
    cvtss2si eax, xmm0                  ; nearest-even under controlled MXCSR
    cmp     eax, 127
    jle     .quant_clamp_low
    mov     eax, 127
.quant_clamp_low:
    cmp     eax, -127
    jge     .quant_store_code
    mov     eax, -127
.quant_store_code:
    mov     [r13 + rbx + 4], al
    movsx   edx, al
    add     r10d, edx
    mov     ecx, ebx
    and     ecx, 15
    cmp     ecx, 15
    jne     .quant_next_code
    mov     ecx, ebx
    shr     ecx, 4
    mov     [r13 + rcx*2 + 260], r10w
    xor     r10d, r10d
.quant_next_code:
    inc     dword [rsp + 16]
    cmp     dword [rsp + 16], 256
    jb      .quant_code_loop

.quant_next_block:
    add     r12, 1024
    add     r13, 292
    dec     r14
    jnz     .quant_block_loop

    ldmxcsr [rsp + 32]
    xor     eax, eax
    jmp     .quant_return

.quant_invalid_restore:
    ldmxcsr [rsp + 32]
.quant_invalid:
    mov     eax, 1
.quant_return:
    add     rsp, 56
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
