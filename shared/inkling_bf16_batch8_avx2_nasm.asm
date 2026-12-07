; AVX2 BF16 batch8 projection over feature-major staged activations.
; Caller validates sizes, stages eight token rows, and performs runtime AVX2 gating.

bits 64
default rel

global bf16_f32_matvec_batch8_avx2_nasm

section .text

; int bf16_f32_matvec_batch8_avx2_nasm(const uint16_t *matrix,
;                                      const float *feature_major_activations,
;                                      uint64_t input_width, uint64_t row_count,
;                                      float *token_major_outputs)
bf16_f32_matvec_batch8_avx2_nasm:
    push    rbp
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 136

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

    mov     r12, rdi                    ; current BF16 output row
    mov     r13, rsi                    ; feature-major activation matrix
    mov     r14, rdx                    ; input width
    mov     r15, rcx                    ; output rows remaining

    mov     rax, r14
    shl     rax, 1
    jc      .invalid
    mov     [rsp + 128], rax            ; BF16 matrix row stride

    mov     r10, r15
    shl     r10, 2                      ; token output row stride
    mov     r11, r8
    %assign token 0
    %rep 8
        mov     [rsp + 64 + token*8], r11
        add     r11, r10
        %assign token token+1
    %endrep

    vpbroadcastd ymm5, [rel bf16_rne_bias]
    vpbroadcastd ymm6, [rel bf16_lsb_mask]
    vpbroadcastd ymm7, [rel bf16_high_mask]

.row_loop:
    vxorps  ymm0, ymm0, ymm0
    xor     ebx, ebx

.feature_loop:
    cmp     rbx, r14
    jae     .store_row

    lea     rax, [rbx*4]
    vmovups ymm2, [r13 + rax*8]         ; 8 contiguous activations for this feature
    vpsrld  ymm4, ymm2, 16
    vpand   ymm4, ymm4, ymm6
    vpaddd  ymm2, ymm2, ymm5
    vpaddd  ymm2, ymm2, ymm4
    vpand   ymm2, ymm2, ymm7           ; round F32 activation to BF16 RNE

    movzx   eax, word [r12 + rbx*2]
    shl     eax, 16
    vmovd   xmm1, eax
    vpbroadcastd ymm1, xmm1            ; reuse one BF16 weight for all 8 tokens
    vmulps  ymm2, ymm2, ymm1
    vaddps  ymm0, ymm0, ymm2
    inc     rbx
    jmp     .feature_loop

.store_row:
    vmovups [rsp], ymm0
    %assign token 0
    %rep 8
        mov     rax, [rsp + 64 + token*8]
        movss   xmm1, [rsp + token*4]
        movss   [rax], xmm1
        add     qword [rsp + 64 + token*8], 4
        %assign token token+1
    %endrep

    add     r12, [rsp + 128]
    dec     r15
    jnz     .row_loop
    xor     eax, eax
    jmp     .return

.invalid:
    mov     eax, 1
.return:
    vzeroupper
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    pop     rbp
    ret

section .rodata align=32
bf16_lsb_mask:  times 8 dd 1
bf16_rne_bias:  times 8 dd 0x7fff
bf16_high_mask: times 8 dd 0xffff0000

section .note.GNU-stack noalloc noexec nowrite progbits
