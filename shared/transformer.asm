; ============================================================================
; transformer.asm — Full Qwen3-0.6B Transformer Forward Pass & Model Loader
;
; Implements exact Qwen3 architecture:
;   - Q8_0 tied embeddings + LM head
;   - 28 layers: RMSNorm -> Q/K/V (shared Q8_0 activation quant) -> per-head
;     QK-Norm -> split-half NeoX RoPE -> KV-cache -> GQA Attention (16Q/8KV)
;     -> O-proj + residual -> RMSNorm -> SwiGLU MLP + residual
;   - Final RMSNorm -> tied LM head logits
; ============================================================================

bits 64
default rel

%include "constants.inc"

%ifndef FAST_Q8
%define FAST_Q8 1
%endif
%ifndef SAFE_CPU
%define SAFE_CPU 0
%endif

%ifndef BARE_METAL
extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
%endif
extern sys_mmap_anon
extern sys_munmap

%if SAFE_CPU
extern init_rope_freqs_safe
extern compute_rope_cs_safe
extern yarn_adjust_safe
extern rope_apply_scalar_safe
extern rmsnorm_scalar_safe
extern softmax_scalar_safe
extern silu_mul_scalar_safe
extern vec_add_scalar_safe
extern matmul_set_fp16_safe
extern dequant_row_q8_0_scalar_safe
extern dot_f32_scalar_safe
extern saxpy_f32_scalar_safe
extern tp_matmul_q8_0_scalar_safe
extern tp_matmul_q4_0_scalar_safe
%define FN_INIT_ROPE init_rope_freqs_safe
%define FN_COMPUTE_ROPE compute_rope_cs_safe
%define FN_YARN yarn_adjust_safe
%define FN_ROPE_APPLY rope_apply_scalar_safe
%define FN_RMSNORM rmsnorm_scalar_safe
%define FN_SOFTMAX softmax_scalar_safe
%define FN_SILU silu_mul_scalar_safe
%define FN_VEC_ADD vec_add_scalar_safe
%define FN_SET_FP16 matmul_set_fp16_safe
%define FN_DEQUANT dequant_row_q8_0_scalar_safe
%define FN_DOT dot_f32_scalar_safe
%define FN_SAXPY saxpy_f32_scalar_safe
%define FN_TP_MATMUL tp_matmul_q8_0_scalar_safe
%else
extern init_rope_freqs
extern compute_rope_cs
extern yarn_adjust
extern rope_apply_avx2
extern rmsnorm_avx2
extern softmax_avx2
extern silu_mul_avx2
extern vec_add_avx2
extern matmul_set_fp16
extern dequant_row_q8_0
extern dot_f32_avx2
extern saxpy_f32_avx2
extern tp_matmul_q8_0
extern tp_matmul_q4_0
%define FN_INIT_ROPE init_rope_freqs
%define FN_COMPUTE_ROPE compute_rope_cs
%define FN_YARN yarn_adjust
%define FN_ROPE_APPLY rope_apply_avx2
%define FN_RMSNORM rmsnorm_avx2
%define FN_SOFTMAX softmax_avx2
%define FN_SILU silu_mul_avx2
%define FN_VEC_ADD vec_add_avx2
%define FN_SET_FP16 matmul_set_fp16
%define FN_DEQUANT dequant_row_q8_0
%define FN_DOT dot_f32_avx2
%define FN_SAXPY saxpy_f32_avx2
%define FN_TP_MATMUL tp_matmul_q8_0
%endif
extern tensor_metadata_find
extern dequant_row_q4_0_scalar_safe
%ifdef GPU
extern gpu_init
extern gpu_forward
%endif
%if FAST_Q8
extern tp_gqa_attn
%endif

section .text

global g_ctx
global model_init
global model_free
global transformer_forward
global g_model_err
%if FAST_Q8
global gqa_attn_range
%endif

; Helper macro: align reg up to 64 bytes
%macro ALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro

; ----------------------------------------------------------------------------
; Linux:      int64 model_init(const char *path, uint64 max_seq_override)
; Bare-Metal: int64 model_init(const void *base, uint64 size, uint64 max_seq_override)
; Returns 0 on success, negative error code on failure.
; ----------------------------------------------------------------------------
model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, STAT_SIZE + 8          ; 6 pushes (48) + 152 + 8(ret) = 208 (16B aligned)

    lea     rbx, [rel g_ctx]
%ifdef BARE_METAL
    mov     r15, rdi                    ; base ptr in physical RAM
    mov     r14, rsi                    ; size
    mov     r12, rdx                    ; max_seq_override
%else
    mov     r12, rsi                    ; max_seq_override

    ; Open .asmbin read-only
    call    sys_openat_ro
    test    rax, rax
    js      .err
    mov     r13, rax                    ; fd

    ; fstat to get file size
    mov     rdi, r13
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err_close
    mov     r14, [rsp + STAT_ST_SIZE]   ; file size

    ; mmap entire .asmbin read-only
    mov     rdi, r14
    mov     rsi, r13
    call    sys_mmap_file
    mov     r15, rax                    ; mmap_base

    ; Close fd (mmap keeps mapping alive)
    mov     rdi, r13
    call    sys_close

    test    r15, r15
    js      .err_mmap
%endif

    ; Verify header magic and version (v1 fp32 scales or v2 fp16 scales)
    cmp     dword [r15 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .err_bad_hdr
    mov     eax, [r15 + HDR_VERSION]
    cmp     eax, ASMBIN_VERSION
    je      .ver_ok
    cmp     eax, ASMBIN_VERSION_V2
    je      .ver_ok
    cmp     eax, ASMBIN_VERSION_V3
    jne     .err_bad_hdr
.ver_ok:
    xor     ecx, ecx
    test    dword [r15 + HDR_FLAGS], HDR_FLAG_FP16_SCALES
    setnz   cl
    cmp     eax, ASMBIN_VERSION_V2
    jne     .store_scale_mode          ; v1/v3 honor the explicit scale flag
    mov     ecx, 1
.store_scale_mode:
    mov     [rbx + CTX_FP16_SCALES], ecx
    mov     edx, 3
    add     edx, ecx                    ; 3 for fp32 (K>>3), 4 for fp16 (K>>4)
    mov     [rbx + CTX_SCALE_SHIFT], edx
    mov     edi, ecx
    call    FN_SET_FP16

    ; Validate every header field / section against the file size
    mov     rdi, r15
    mov     rsi, r14
    mov     edx, [rbx + CTX_SCALE_SHIFT]
    call    validate_asmbin
    mov     [rel g_model_err], rax
    test    rax, rax
    jnz     .err_bad_hdr

    mov     [rbx + CTX_MMAP_BASE], r15
    mov     [rbx + CTX_MMAP_SIZE], r14

    ; Load scalar dimensions from header
    mov     eax, [r15 + HDR_DIM]
    mov     [rbx + CTX_DIM], rax
    mov     eax, [r15 + HDR_HIDDEN_DIM]
    mov     [rbx + CTX_HIDDEN_DIM], rax
    mov     eax, [r15 + HDR_N_LAYERS]
    mov     [rbx + CTX_N_LAYERS], rax
    mov     eax, [r15 + HDR_N_HEADS]
    mov     [rbx + CTX_N_HEADS], rax
    mov     eax, [r15 + HDR_N_KV_HEADS]
    mov     [rbx + CTX_N_KV_HEADS], rax
    mov     eax, [r15 + HDR_HEAD_DIM]
    mov     [rbx + CTX_HEAD_DIM], rax

    ; q_dim = n_heads * head_dim; kv_dim = n_kv_heads * head_dim
    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_Q_DIM], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_KV_DIM], rax

    mov     eax, [r15 + HDR_VOCAB_SIZE]
    mov     [rbx + CTX_VOCAB_SIZE], rax
    mov     eax, [r15 + HDR_MAX_SEQ_LEN]
    test    r12, r12
    jz      .use_hdr_seq
    cmp     r12, rax
    ja      .use_hdr_seq
    mov     rax, r12
.use_hdr_seq:
    mov     [rbx + CTX_MAX_SEQ], rax

    mov     rax, [r15 + HDR_LAYER_STRIDE]
    mov     [rbx + CTX_LAYER_STRIDE], rax
    mov     eax, [r15 + HDR_HT_MASK]
    mov     [rbx + CTX_HT_MASK], rax
    mov     eax, [r15 + HDR_EOS_1]
    mov     [rbx + CTX_EOS_1], rax
    mov     eax, [r15 + HDR_EOS_2]
    mov     [rbx + CTX_EOS_2], rax
    mov     eax, [r15 + HDR_RMS_EPS]
    mov     [rbx + CTX_RMS_EPS], eax
    mov     eax, [r15 + HDR_ROPE_THETA]
    mov     [rbx + CTX_ROPE_THETA], eax
    mov     eax, [r15 + HDR_ROPE_FACTOR]
    mov     [rel g_rope_factor], eax
    mov     eax, [r15 + HDR_ROPE_ORIG_CTX]
    mov     [rel g_rope_orig], eax

    ; Resolve pointers into mmap'd .asmbin
    mov     rax, [r15 + HDR_OFF_TOKENIZER]
    add     rax, r15                    ; tok_base
    mov     rcx, [rax + TOKH_OFF_B2T]
    add     rcx, rax
    mov     [rbx + CTX_B2T_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_OFFSETS]
    add     rcx, rax
    mov     [rbx + CTX_TOK_OFFS_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_BYTES]
    add     rcx, rax
    mov     [rbx + CTX_TOK_BYTES_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_HT]
    add     rcx, rax
    mov     [rbx + CTX_HT_PTR], rcx

    mov     rax, [r15 + HDR_OFF_EMBED]
    add     rax, r15
    mov     [rbx + CTX_EMB_PTR], rax
    mov     ecx, [r15 + HDR_FLAGS]
    test    ecx, HDR_FLAG_TIED_EMB
    jnz     .lm_tied
    mov     rax, [r15 + HDR_OFF_LM_HEAD]
    add     rax, r15
.lm_tied:
    mov     [rbx + CTX_LM_HEAD_PTR], rax
    xor     eax, eax
    test    ecx, HDR_FLAG_QK_NORM
    setnz   al
    mov     [rbx + CTX_QK_NORM], eax
    mov     rax, [r15 + HDR_OFF_LAYERS]
    add     rax, r15
    mov     [rbx + CTX_LAYERS_PTR], rax
    mov     rax, [r15 + HDR_OFF_FINAL_NORM]
    add     rax, r15
    mov     [rbx + CTX_FINAL_NORM_PTR], rax
    xor     eax, eax
    cmp     dword [r15 + HDR_VERSION], ASMBIN_VERSION_V3
    jne     .store_meta_table
    mov     rax, [r15 + HDR_META_OFF]
    add     rax, r15
.store_meta_table:
    mov     [rbx + CTX_META_TABLE_PTR], rax

    ; Compute single anonymous mmap arena size for all activation buffers + KV cache
    ; First pass: compute exact aligned offsets (stored temporarily as relative offsets!)
    xor     rbp, rbp                    ; running offset = 0

    %macro ALLOC_BUF 2
        ALIGN64 rbp
        mov     [rbx + %1], rbp
        add     rbp, %2
    %endmacro

    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2                      ; dim * 4
    ALLOC_BUF CTX_BUF_X, rax
    ALLOC_BUF CTX_BUF_XB, rax

    ; Place buf_q, buf_k, buf_v CONTIGUOUSLY so Q+K+V execute in ONE fused matmul!
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2                      ; q_dim * 4
    ALLOC_BUF CTX_BUF_Q, rax
    mov     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2                      ; kv_dim * 4
    ALLOC_BUF CTX_BUF_K, rax
    ALLOC_BUF CTX_BUF_V, rax

    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2                      ; q_dim * 4
    ALLOC_BUF CTX_BUF_ATT_OUT, rax

    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    shl     rax, 2                      ; n_heads * max_seq * 4 (private per-head scores)
    ALLOC_BUF CTX_BUF_ATT_SCR, rax

    ; Place buf_gate and buf_up CONTIGUOUSLY so gate+up execute in ONE fused matmul!
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2                      ; hidden_dim * 4
    ALLOC_BUF CTX_BUF_GATE, rax
    ALLOC_BUF CTX_BUF_UP, rax

    mov     rax, [rbx + CTX_VOCAB_SIZE]
    shl     rax, 2                      ; vocab_size * 4
    ALLOC_BUF CTX_BUF_LOGITS, rax
    ALLOC_BUF CTX_BUF_PROBS, rax

    ; Activation Q8_0 buffers (max K = max(dim, q_dim, hidden_dim) <= hidden_dim + 4096)
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    cmp     rax, [rbx + CTX_Q_DIM]
    jae     .kmax_ok
    mov     rax, [rbx + CTX_Q_DIM]
.kmax_ok:
    ALLOC_BUF CTX_BUF_XQ, rax           ; max_K int8
    mov     rcx, rax
    shr     rcx, 3                      ; (max_K / 32) * 4
    ALLOC_BUF CTX_BUF_XS, rcx

    ; RoPE buffers: inv_freq (head_dim/2 * 8), cos (head_dim/2 * 4), sin (head_dim/2 * 4)
    mov     rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2                      ; (head_dim/2) * 8 = head_dim * 4
    ALLOC_BUF CTX_BUF_INV_FREQ, rax
    shr     rax, 1                      ; (head_dim/2) * 4
    ALLOC_BUF CTX_BUF_COS, rax
    ALLOC_BUF CTX_BUF_SIN, rax

    ; Prompt & gen token buffers
    ALLOC_BUF CTX_BUF_PROMPT, MAX_PROMPT_TOKENS * 4
    ALLOC_BUF CTX_BUF_GEN,    MAX_GEN_TOKENS * 4

    ; KV-cache: each is n_layers * max_seq * kv_dim * 4 bytes
%ifdef GPU
    xor     eax, eax                    ; KV cache lives on the GPU
%else
    mov     rax, [rbx + CTX_N_LAYERS]
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
%endif
    ALLOC_BUF CTX_BUF_K_CACHE, rax
    ALLOC_BUF CTX_BUF_V_CACHE, rax

    ALIGN64 rbp
    mov     [rbx + CTX_ARENA_SIZE], rbp

    ; Allocate arena via anonymous mmap
    mov     rdi, rbp
    call    sys_mmap_anon
    test    rax, rax
    js      .err_arena
    mov     [rbx + CTX_ARENA_BASE], rax

    ; Relocate all 20 CTX_BUF_* offsets -> absolute pointers
    lea     rcx, [rbx + CTX_BUF_X]
    mov     edx, 20
.reloc_lp:
    add     [rcx], rax
    add     rcx, 8
    dec     edx
    jnz     .reloc_lp

    ; Precompute exact FP64 RoPE inverse frequencies
    mov     rdi, [rbx + CTX_BUF_INV_FREQ]
    mov     rsi, [rbx + CTX_HEAD_DIM]
    movss   xmm0, [rbx + CTX_ROPE_THETA]
    call    FN_INIT_ROPE
    ; YaRN (header factor > 1.0): adjust inv_freq and the cos/sin scale
    cmp     dword [rel g_rope_factor], 0x3F800000
    jle     .no_yarn
    cmp     dword [rel g_rope_orig], 0
    je      .no_yarn
    mov     rdi, [rbx + CTX_BUF_INV_FREQ]
    mov     rsi, [rbx + CTX_HEAD_DIM]
    movss   xmm0, [rbx + CTX_ROPE_THETA]
    movss   xmm1, [rel g_rope_factor]
    mov     edx, [rel g_rope_orig]
    call    FN_YARN
.no_yarn:
%ifdef GPU
    call    gpu_init                    ; exits with a message on CUDA errors
%endif

    xor     eax, eax                    ; success!
    jmp     .ret

.err_arena:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -4
    jmp     .ret
.err_bad_hdr:
    mov     rdi, r15
    mov     rsi, r14
    call    sys_munmap
    mov     rax, -3
    jmp     .ret
%ifndef BARE_METAL
.err_mmap:
    mov     rax, -2
    jmp     .ret
.err_close:
    mov     rdi, r13
    call    sys_close
.err:
    mov     rax, -1
%endif
.ret:
    add     rsp, STAT_SIZE + 8
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void model_free(void)
; Unmaps arena and .asmbin file cleanly.
; ----------------------------------------------------------------------------
model_free:
    push    rbx
    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_ARENA_BASE]
    test    rdi, rdi
    jz      .unmap_model
    mov     rsi, [rbx + CTX_ARENA_SIZE]
    call    sys_munmap
.unmap_model:
    mov     rdi, [rbx + CTX_MMAP_BASE]
    test    rdi, rdi
    jz      .done
    mov     rsi, [rbx + CTX_MMAP_SIZE]
    call    sys_munmap
.done:
    pop     rbx
    ret


; ----------------------------------------------------------------------------
; rax = validate_asmbin(rdi = mapped base, rsi = file size, edx = scale shift)
; Checks every header field and section of an .asmbin against the file size
; before anything is dereferenced. Returns 0, or a pointer to a NUL-terminated
; reason. Limits are generous upper bounds that keep all size products far
; from 64-bit overflow.
; ----------------------------------------------------------------------------
%macro VFAIL_IF 2                       ; VFAIL_IF <cc>, <message label>; rax is only written on failure
    j%1     %%fail
    jmp     %%ok
%%fail:
    lea     rax, [rel %2]
    jmp     .out
%%ok:
%endmacro
; VRANGE off_reg, len_reg, msg: fail unless off <= size && len <= size - off
%macro VRANGE 3
    lea     rax, [rel %3]
    cmp     %1, r13
    ja      .out
    mov     r11, r13
    sub     r11, %1
    cmp     %2, r11
    ja      .out
%endmacro
; VDIM hdr_off, min, max, msg (u32 field, left in ecx)
%macro VDIM 4
    mov     ecx, [r12 + %1]
    lea     rax, [rel %4]
    cmp     ecx, %2
    jb      .out
    cmp     ecx, %3
    ja      .out
%endmacro
; VREL reg, tokbase, msg: reg = tokbase + reg (relative section offset), reg <= size
%macro VREL 3
    lea     rax, [rel %3]
    cmp     %1, r13
    ja      .out
    add     %1, %2
%endmacro

validate_asmbin:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14d, edx

    cmp     r13, HEADER_BYTES
    VFAIL_IF b, vm_small
    VDIM    HDR_DIM, 32, 65536, vm_dims
    test    ecx, 31
    VFAIL_IF nz, vm_dims
    VDIM    HDR_HIDDEN_DIM, 32, 262144, vm_dims
    test    ecx, 31
    VFAIL_IF nz, vm_dims
    VDIM    HDR_N_LAYERS, 1, 1024, vm_dims
    VDIM    HDR_HEAD_DIM, 32, 1024, vm_dims
    test    ecx, 31
    VFAIL_IF nz, vm_dims
    VDIM    HDR_N_HEADS, 1, 1024, vm_heads
    VDIM    HDR_N_KV_HEADS, 1, 1024, vm_heads
    mov     eax, [r12 + HDR_N_HEADS]
    xor     edx, edx
    div     ecx
    test    edx, edx
    VFAIL_IF nz, vm_heads
    VDIM    HDR_VOCAB_SIZE, 256, 4194304, vm_vocab
    VDIM    HDR_MAX_SEQ_LEN, 1, 1048576, vm_dims
    mov     eax, [r12 + HDR_EOS_1]
    cmp     eax, [r12 + HDR_VOCAB_SIZE]
    VFAIL_IF ae, vm_vocab
    mov     eax, [r12 + HDR_EOS_2]
    cmp     eax, [r12 + HDR_VOCAB_SIZE]
    VFAIL_IF ae, vm_vocab
    mov     eax, [r12 + HDR_HT_MASK]
    cmp     eax, (1 << 24)
    VFAIL_IF ae, vm_tokhdr
    lea     ecx, [eax + 1]
    test    eax, ecx
    VFAIL_IF nz, vm_tokhdr                 ; mask + 1 must be a power of two
    mov     rax, [r12 + HDR_FILE_SIZE]
    cmp     rax, r13
    VFAIL_IF a, vm_size

    ; --- tokenizer section
    mov     rbx, [r12 + HDR_OFF_TOKENIZER]
    mov     r8d, 64
    VRANGE  rbx, r8, vm_tokhdr
    mov     r15d, [r12 + HDR_VOCAB_SIZE]
    ; byte_to_tok[256]: in range, every id < vocab
    mov     r9, [r12 + rbx + TOKH_OFF_B2T]
    VREL    r9, rbx, vm_tokb2t
    mov     r8d, 1024
    VRANGE  r9, r8, vm_tokb2t
    add     r9, r12
    xor     ecx, ecx
.b2t_lp:
    mov     eax, [r9 + rcx*4]
    cmp     rax, r15
    VFAIL_IF ae, vm_tokb2t
    inc     ecx
    cmp     ecx, 256
    jb      .b2t_lp
    ; tok_offsets[vocab+1]: in range and non-decreasing; the bytes blob holds offsets[vocab]
    mov     r9, [r12 + rbx + TOKH_OFF_OFFSETS]
    VREL    r9, rbx, vm_tokoffs
    lea     r8, [r15*4 + 4]
    VRANGE  r9, r8, vm_tokoffs
    add     r9, r12
    xor     ecx, ecx
    xor     edx, edx                    ; previous offset
.offs_lp:
    mov     r10d, [r9 + rcx*4]
    cmp     r10d, edx
    VFAIL_IF b, vm_tokoffs
    mov     edx, r10d
    inc     rcx
    cmp     rcx, r15
    jbe     .offs_lp
    mov     r10, [r12 + rbx + TOKH_OFF_BYTES]
    VREL    r10, rbx, vm_tokoffs
    mov     r8d, edx                    ; offsets[vocab] = blob length
    VRANGE  r10, r8, vm_tokoffs
    ; merge table: (mask+1) x 16 B, merged ids of used slots < vocab
    mov     r9, [r12 + rbx + TOKH_OFF_HT]
    VREL    r9, rbx, vm_tokht
    mov     r8d, [r12 + HDR_HT_MASK]
    inc     r8
    shl     r8, 4
    VRANGE  r9, r8, vm_tokht
    add     r9, r12
    add     r8, r9                      ; end
.ht_lp:
    cmp     r9, r8
    jae     .ht_done
    cmp     dword [r9 + 12], 0xFFFFFFFF ; empty slot
    je      .ht_next
    mov     eax, [r9 + 8]
    cmp     rax, r15
    VFAIL_IF ae, vm_tokht
.ht_next:
    add     r9, 16
    jmp     .ht_lp
.ht_done:

    ; --- embedding: vocab rows of (dim + dim >> shift) bytes
    cmp     dword [r12 + HDR_VERSION], ASMBIN_VERSION_V3
    je      .head_ok                   ; descriptor validation checks exact v3 payload ranges
    mov     eax, [r12 + HDR_DIM]
    mov     r8, rax
    mov     ecx, r14d
    shr     r8, cl
    add     r8, rax                     ; row bytes
    imul    r8, r15
    mov     rbx, [r12 + HDR_OFF_EMBED]
    test    rbx, 15
    VFAIL_IF nz, vm_embed
    VRANGE  rbx, r8, vm_embed
    test    dword [r12 + HDR_FLAGS], HDR_FLAG_TIED_EMB
    jnz     .head_ok
    mov     rbx, [r12 + HDR_OFF_LM_HEAD]   ; untied LM head: same row size
    test    rbx, 15
    VFAIL_IF nz, vm_head
    VRANGE  rbx, r8, vm_head
.head_ok:

    ; --- layers: stride >= the layout transformer_forward / gpu_init expect
    cmp     dword [r12 + HDR_VERSION], ASMBIN_VERSION_V3
    je      .layers_v3                 ; v3 descriptors validate per-tensor sizes/offsets
    mov     ecx, r14d
    mov     eax, [r12 + HDR_DIM]
    mov     r8, rax
    shl     r8, 3                       ; in_norm + post_norm (f32)
    mov     eax, [r12 + HDR_HEAD_DIM]
    lea     r8, [r8 + rax*8]            ; + q_norm + k_norm
    add     r8, 63
    and     r8, -64                     ; start of q|k|v
    mov     eax, [r12 + HDR_N_HEADS]
    add     eax, [r12 + HDR_N_KV_HEADS]
    add     eax, [r12 + HDR_N_KV_HEADS]
    imul    eax, [r12 + HDR_HEAD_DIM]   ; q_dim + 2 kv_dim (< 2^32 by the limits above)
    mov     r9d, [r12 + HDR_DIM]
    mov     r10, r9
    shr     r10, cl
    add     r10, r9                     ; dim row bytes
    imul    rax, r10
    add     r8, rax
    add     r8, 63
    and     r8, -64                     ; o
    mov     eax, [r12 + HDR_N_HEADS]
    imul    eax, [r12 + HDR_HEAD_DIM]   ; q_dim
    mov     r9, rax
    shr     r9, cl
    add     r9, rax                     ; q_dim row bytes
    mov     eax, [r12 + HDR_DIM]
    imul    rax, r9
    add     r8, rax
    add     r8, 63
    and     r8, -64                     ; gate | up
    mov     eax, [r12 + HDR_HIDDEN_DIM]
    add     rax, rax
    imul    rax, r10
    add     r8, rax
    add     r8, 63
    and     r8, -64                     ; down
    mov     eax, [r12 + HDR_HIDDEN_DIM]
    mov     r9, rax
    shr     r9, cl
    add     r9, rax                     ; hidden row bytes
    mov     eax, [r12 + HDR_DIM]
    imul    rax, r9
    add     r8, rax                     ; minimal layer size
    mov     rax, [r12 + HDR_LAYER_STRIDE]
    cmp     rax, r8
    VFAIL_IF b, vm_layers
.layers_v3:
    mov     rax, [r12 + HDR_LAYER_STRIDE]
    test    rax, 63
    VFAIL_IF nz, vm_layers
    test    rax, 15
    VFAIL_IF nz, vm_layers
    mov     r8, [r12 + HDR_LAYER_STRIDE]
    cmp     r8, r13
    VFAIL_IF a, vm_layers               ; stride <= size < 2^40, so * n_layers fits
    mov     eax, [r12 + HDR_N_LAYERS]
    imul    r8, rax
    mov     rbx, [r12 + HDR_OFF_LAYERS]
    test    rbx, 15
    VFAIL_IF nz, vm_layers
    VRANGE  rbx, r8, vm_layers

    ; --- final norm
    mov     rbx, [r12 + HDR_OFF_FINAL_NORM]
    test    rbx, 15
    VFAIL_IF nz, vm_layers
    mov     r8d, [r12 + HDR_DIM]
    shl     r8, 2
    VRANGE  rbx, r8, vm_layers

    ; Validate v3 per-tensor descriptors before the explicit Q4 inference gate.
    mov     rdi, r12
    mov     rsi, r13
    mov     edx, r14d
    call    validate_tensor_metadata
    test    rax, rax
    jnz     .out

%ifndef ALLOW_Q4_TEST
    cmp     dword [r12 + HDR_VERSION], ASMBIN_VERSION_V3
    jne     .valid
    mov     rbx, [r12 + HDR_META_OFF]
    add     rbx, r12
    mov     ecx, [rbx + 12]
    add     rbx, 16
.q4_gate_loop:
    test    ecx, ecx
    jz      .valid
    cmp     word [rbx + 8], 3           ; DTYPE_Q4_0
    je      .q4_unavailable
    add     rbx, 40
    dec     ecx
    jmp     .q4_gate_loop
.q4_unavailable:
    lea     rax, [rel vm_q4_unavailable]
    jmp     .out
%endif

.valid:
    xor     eax, eax
.out:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; rax = validate_tensor_metadata(base=rdi, file_size=rsi, scale_shift=edx)
; Accepts v1/v2 unchanged. For v3, validates canonical tensor inventory,
; shapes, per-tensor Q8/Q4_0/F32 layouts, lengths, offsets and ranges.
validate_tensor_metadata:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi
    mov     r13, rsi
    mov     r14d, edx
    cmp     dword [r12 + HDR_VERSION], ASMBIN_VERSION_V3
    jne     .valid
    cmp     r13, 160
    jb      .invalid
    cmp     qword [r12 + HDR_FILE_SIZE], 160
    jb      .invalid
    cmp     qword [r12 + HDR_FILE_SIZE], r13
    ja      .invalid
    mov     r15, [r12 + HDR_META_OFF]
    mov     rbp, [r12 + HDR_META_SIZE]
    test    r15, 63
    jnz     .invalid
    cmp     r15, r13
    ja      .invalid
    mov     rax, r13
    mov     rdx, [r12 + HDR_FILE_SIZE]
    sub     rdx, r15
    mov     rax, r13
    sub     rax, r15
    cmp     rbp, rdx
    ja      .invalid
    cmp     rbp, rax
    ja      .invalid
    cmp     rbp, 16
    jb      .invalid
    lea     rbx, [r12 + r15]
    cmp     dword [rbx], 0x444D5441     ; "ATMD"
    jne     .invalid
    cmp     word [rbx + 4], 1           ; descriptor table version
    jne     .invalid
    cmp     word [rbx + 6], 16
    jne     .invalid
    cmp     dword [rbx + 8], 40
    jne     .invalid
    mov     eax, [rbx + 12]
    cmp     eax, [r12 + HDR_META_COUNT]
    jne     .invalid
    cmp     dword [r12 + HDR_META_ENTRY_SIZE], 40
    jne     .invalid
    cmp     qword [r12 + 152], 0          ; reserved v3 header extension bytes
    jne     .invalid
    mov     r8d, eax                    ; entry count
    mov     eax, [r12 + HDR_N_LAYERS]
    imul    eax, eax, 11
    add     eax, 2                      ; embedding + per-layer 11 + final norm
    test    dword [r12 + HDR_FLAGS], HDR_FLAG_TIED_EMB
    jnz     .count_ready
    inc     eax                         ; untied LM head
.count_ready:
    cmp     r8d, eax
    jne     .invalid
    mov     rax, r8
    imul    rax, 40
    add     rax, 16
    cmp     rax, rbp                    ; no truncation or trailing metadata bytes
    jne     .invalid
    add     rbx, 16                     ; first descriptor
    xor     r9d, r9d                    ; descriptor index
    xor     r10d, r10d                 ; previous tensor end
.entry_loop:
    cmp     r9, r8
    jae     .valid
    mov     r11, r9
    imul    r11, 40
    add     r11, rbx                    ; descriptor pointer

    ; Enforce canonical order: embedding; 11 descriptors per layer; final norm; optional LM head.
    test    r9d, r9d
    jz      .expect_embedding
    mov     eax, r9d
    dec     eax
    mov     ecx, [r12 + HDR_N_LAYERS]
    imul    ecx, ecx, 11
    cmp     eax, ecx
    jae     .expect_global_tail
    mov     ecx, 11
    xor     edx, edx
    div     ecx
    mov     edi, edx
    add     edi, 2                      ; IDs 2..12
    mov     esi, eax                    ; layer index
    jmp     .check_identity
.expect_embedding:
    mov     edi, 1
    mov     esi, -1
    jmp     .check_identity
.expect_global_tail:
    cmp     eax, ecx
    jne     .expect_lm_head
    mov     edi, 13
    mov     esi, -1
    jmp     .check_identity
.expect_lm_head:
    mov     edi, 14
    mov     esi, -1
.check_identity:
    cmp     [r11], edi
    jne     .invalid
    cmp     [r11 + 4], esi
    jne     .invalid
    mov     eax, [r11 + 12]
    shr     eax, 8
    test    eax, eax                    ; reserved descriptor bytes
    jnz     .invalid

    ; Compute the only legal rank and dimensions for each tensor ID.
    mov     ecx, 1                      ; expected rank
    xor     edx, edx                    ; expected dimension 1 for rank-1 tensors
    cmp     edi, 1
    je      .shape_q8_vocab
    cmp     edi, 14
    je      .shape_q8_vocab
    cmp     edi, 2
    je      .shape_dim
    cmp     edi, 5
    je      .shape_dim
    cmp     edi, 13
    je      .shape_dim
    cmp     edi, 3
    je      .shape_head
    cmp     edi, 4
    je      .shape_head
    mov     ecx, 2                      ; matrix descriptor
    cmp     edi, 6
    je      .shape_qdim_dim
    cmp     edi, 7
    je      .shape_kvdim_dim
    cmp     edi, 8
    je      .shape_kvdim_dim
    cmp     edi, 9
    je      .shape_dim_qdim
    cmp     edi, 10
    je      .shape_hidden_dim
    cmp     edi, 11
    je      .shape_hidden_dim
    cmp     edi, 12
    je      .shape_dim_hidden
    jmp     .invalid
.shape_q8_vocab:
    mov     ecx, 2
    mov     esi, [r12 + HDR_VOCAB_SIZE]
    mov     edx, [r12 + HDR_DIM]
    jmp     .shape_ready
.shape_dim:
    mov     esi, [r12 + HDR_DIM]
    jmp     .shape_ready
.shape_head:
    mov     esi, [r12 + HDR_HEAD_DIM]
    jmp     .shape_ready
.shape_qdim_dim:
    mov     eax, [r12 + HDR_N_HEADS]
    imul    eax, [r12 + HDR_HEAD_DIM]
    mov     esi, eax
    mov     edx, [r12 + HDR_DIM]
    jmp     .shape_ready
.shape_kvdim_dim:
    mov     eax, [r12 + HDR_N_KV_HEADS]
    imul    eax, [r12 + HDR_HEAD_DIM]
    mov     esi, eax
    mov     edx, [r12 + HDR_DIM]
    jmp     .shape_ready
.shape_dim_qdim:
    mov     esi, [r12 + HDR_DIM]
    mov     edx, [r12 + HDR_N_HEADS]
    imul    edx, [r12 + HDR_HEAD_DIM]
    jmp     .shape_ready
.shape_hidden_dim:
    mov     esi, [r12 + HDR_HIDDEN_DIM]
    mov     edx, [r12 + HDR_DIM]
    jmp     .shape_ready
.shape_dim_hidden:
    mov     esi, [r12 + HDR_DIM]
    mov     edx, [r12 + HDR_HIDDEN_DIM]
.shape_ready:
    cmp     [r11 + 12], cl              ; rank
    jne     .invalid
    cmp     [r11 + 16], esi             ; dimension 0
    jne     .invalid
    cmp     [r11 + 20], edx             ; dimension 1
    jne     .invalid

    ; Quantized tensors use per-tensor Q8 (layout 2/3) or Q4_0 (layout 4).
    cmp     edi, 1
    je      .check_q8_type
    cmp     edi, 14
    je      .check_q8_type
    cmp     edi, 13
    je      .check_f32_type
    cmp     edi, 6
    jb      .check_f32_type
.check_q8_type:
    cmp     word [r11 + 8], 2
    jne     .check_q4_type
    cmp     r14d, 4
    jne     .q8_fp32
    cmp     word [r11 + 10], 2
    jne     .invalid
    jmp     .q8_length
.q8_fp32:
    cmp     word [r11 + 10], 3
    jne     .invalid
.q8_length:
    mov     eax, edx                    ; columns
    mov     ecx, r14d
    shr     eax, cl                     ; scale bytes per row = cols >> shift
    add     eax, edx
    imul    rax, rsi                    ; row stride * rows
    cmp     [r11 + 32], rax
    jne     .invalid
    jmp     .check_exact_offset
.check_q4_type:
    cmp     word [r11 + 8], 3
    jne     .invalid
    cmp     word [r11 + 10], 4
    jne     .invalid
    mov     eax, edx                    ; Q4_0 columns
    test    eax, 31
    jnz     .invalid
    shr     eax, 5
    imul    eax, 18                     ; bytes per block
    imul    rax, rsi                    ; row count * Q4_0 row bytes
    cmp     [r11 + 32], rax
    jne     .invalid
    jmp     .check_exact_offset
.check_f32_type:
    cmp     word [r11 + 8], 1
    jne     .invalid
    cmp     word [r11 + 10], 1
    jne     .invalid
    mov     eax, esi
    shl     rax, 2
    cmp     [r11 + 32], rax
    jne     .invalid
.check_exact_offset:
    ; The current inference path still uses fixed header-derived pointers, so
    ; metadata offsets must describe those same payload locations exactly.
    cmp     edi, 1
    je      .offset_embedding
    cmp     edi, 2
    je      .offset_layer_start
    cmp     edi, 3
    je      .offset_previous_end
    cmp     edi, 4
    je      .offset_previous_end
    cmp     edi, 5
    je      .offset_previous_end
    cmp     edi, 12
    ja      .offset_global_tail
    mov     rax, r10
    add     rax, 63
    and     rax, -64
    jmp     .offset_compare
.offset_embedding:
    mov     rax, [r12 + HDR_OFF_EMBED]
    jmp     .offset_compare
.offset_layer_start:
    mov     eax, [r11 + 4]
    imul    rax, [r12 + HDR_LAYER_STRIDE]
    add     rax, [r12 + HDR_OFF_LAYERS]
    jmp     .offset_compare
.offset_previous_end:
    mov     rax, r10
    jmp     .offset_compare
.offset_global_tail:
    cmp     edi, 13
    je      .offset_final_norm
    mov     rax, [r12 + HDR_OFF_LM_HEAD]
    jmp     .offset_compare
.offset_final_norm:
    mov     rax, [r12 + HDR_OFF_FINAL_NORM]
.offset_compare:
    cmp     [r11 + 24], rax
    jne     .invalid
.check_range:
    mov     rax, [r11 + 24]
    cmp     rax, r10
    jb      .invalid                    ; descriptors must not overlap
    cmp     rax, r15
    ja      .invalid
    mov     rcx, [r11 + 32]
    test    rcx, rcx
    jz      .invalid
    mov     rdx, r15
    sub     rdx, rax
    cmp     rcx, rdx
    ja      .invalid
    add     rax, rcx
    mov     r10, rax
    inc     r9
    jmp     .entry_loop
.valid:
    xor     eax, eax
    jmp     .done
.invalid:
    lea     rax, [rel vm_meta]
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; void transformer_forward(uint32 token_id, uint64 pos, int compute_logits)
; rdi = token_id, rsi = pos, rdx = compute_logits (0 during non-final prefill)
; ----------------------------------------------------------------------------
transformer_forward:
%ifdef GPU
    jmp     gpu_forward
%endif
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Reserve 128 bytes of stack locals (6 pushes=48 + 128 + 8(ret)=184 -> use 136 for 16B align!)
    sub     rsp, 136
    ; Stack locals:
    ;   [rsp + 0]  = pos
    ;   [rsp + 8]  = compute_logits
    ;   [rsp + 16] = layer_idx l
    ;   [rsp + 24] = p_in_norm
    ;   [rsp + 32] = p_q_norm
    ;   [rsp + 40] = p_k_norm
    ;   [rsp + 48] = p_post_norm
    ;   [rsp + 56] = p_q_proj
    ;   [rsp + 64] = p_k_proj
    ;   [rsp + 72] = p_v_proj
    ;   [rsp + 80] = p_o_proj
    ;   [rsp + 88] = p_gate_proj
    ;   [rsp + 96] = p_up_proj
    ;   [rsp + 104]= p_down_proj
    ;   [rsp + 112]= att_scale (float32)
    ;   [rsp + 116]= gqa_ratio (uint32)
    ;   [rsp + 120]= layer_kv_base_bytes (l * max_seq * kv_dim * 4)

    mov     [rsp + 0], rsi              ; pos
    mov     [rsp + 8], rdx              ; compute_logits
    mov     [rsp + 128], rdi            ; token_id
    lea     rbx, [rel g_ctx]

    ; Precompute att_scale = 1.0f / sqrt(head_dim) and gqa_ratio = n_heads / n_kv_heads
    mov     rax, [rbx + CTX_HEAD_DIM]
    cvtsi2ss xmm0, rax
    sqrtss  xmm0, xmm0
    movss   xmm1, [rel t_one]
    divss   xmm1, xmm0
    movss   [rsp + 112], xmm1

    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [rsp + 116], eax

    ; 1. Embedding lookup: descriptor-aware for v3, fixed-stride for v1/v2.
    cmp     qword [rbx + CTX_META_TABLE_PTR], 0
    jne     .v3_embedding
    mov     rax, [rbx + CTX_DIM]
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     rdx, rax
    shr     rdx, cl
    add     rdx, rax                    ; emb_row_stride = dim + (dim >> scale_shift)
    imul    rdi, rdx
    add     rdi, [rbx + CTX_EMB_PTR]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, rax                    ; dim
    call    FN_DEQUANT
    jmp     .embedding_done
.v3_embedding:
    mov     rdi, [rbx + CTX_META_TABLE_PTR]
    mov     esi, [rbx + CTX_N_LAYERS]
    mov     edx, 1
    mov     ecx, -1
    call    tensor_metadata_find
    mov     r11, rax
    mov     rax, [r11 + 32]             ; payload length
    xor     edx, edx
    div     qword [rbx + CTX_VOCAB_SIZE]
    imul    rax, [rsp + 128]            ; token_id * descriptor row bytes
    add     rax, [r11 + 24]
    add     rax, [rbx + CTX_MMAP_BASE]
    mov     rdi, rax
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_DIM]
    cmp     word [r11 + 8], 3
    je      .v3_embedding_q4
    call    FN_DEQUANT
    jmp     .embedding_done
.v3_embedding_q4:
    call    dequant_row_q4_0_scalar_safe
.embedding_done:

    ; 2. Compute RoPE cos/sin tables ONCE for this position (reused by all 28 layers!)
    mov     rdi, [rbx + CTX_BUF_COS]
    mov     rsi, [rbx + CTX_BUF_SIN]
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1                      ; half_dim
    mov     r8,  [rsp + 0]              ; pos
    call    FN_COMPUTE_ROPE

    ; 3. Transformer Layer Loop (l = 0 .. n_layers - 1)
    mov     qword [rsp + 16], 0

.layer_lp:
    mov     rax, [rsp + 16]
    cmp     rax, [rbx + CTX_N_LAYERS]
    jae     .layers_done

    ; Compute all 11 tensor pointers for layer l (matching export_weights.py layout)
    imul    rax, [rbx + CTX_LAYER_STRIDE]
    add     rax, [rbx + CTX_LAYERS_PTR]

    mov     [rsp + 24], rax             ; in_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 32], rax             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 40], rax             ; k_norm
    add     rax, rcx
    mov     [rsp + 48], rax             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; Helper: row_stride(K) = K + (K >> scale_shift) [3 for v1 fp32, 4 for v2 fp16]
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     r12, [rbx + CTX_DIM]
    mov     r13, r12
    shr     r13, cl
    add     r12, r13                    ; r12 = dim_stride (1152 v1 / 1088 v2)

    ALIGN64 rax
    mov     [rsp + 56], rax             ; q_proj [q_dim, dim]
    mov     rcx, [rbx + CTX_Q_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 64], rax             ; k_proj [kv_dim, dim]
    mov     rcx, [rbx + CTX_KV_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 72], rax             ; v_proj [kv_dim, dim]
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 80], rax             ; o_proj [dim, q_dim]
    mov     ecx, [rbx + CTX_SCALE_SHIFT]
    mov     r13, [rbx + CTX_Q_DIM]
    mov     rdx, r13
    shr     rdx, cl
    add     r13, rdx                    ; q_dim_stride (2304 v1 / 2176 v2)
    imul    r13, [rbx + CTX_DIM]
    add     rax, r13

    ALIGN64 rax
    mov     [rsp + 88], rax             ; gate_proj [hidden_dim, dim]
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    imul    rcx, r12
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 96], rax             ; up_proj [hidden_dim, dim]
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 104], rax            ; down_proj [dim, hidden_dim]

    ; v3 metadata is authoritative for norm offsets. Legacy models keep the
    ; existing fixed-stride pointers; projection calls resolve descriptors.
    cmp     qword [rbx + CTX_META_TABLE_PTR], 0
    je      .legacy_norm_ptrs
    %macro RESOLVE_V3_NORM 2
        mov     rdi, [rbx + CTX_META_TABLE_PTR]
        mov     esi, [rbx + CTX_N_LAYERS]
        mov     edx, %1
        mov     ecx, [rsp + 16]
        call    tensor_metadata_find
        mov     rax, [rax + 24]
        add     rax, [rbx + CTX_MMAP_BASE]
        mov     [rsp + %2], rax
    %endmacro
    RESOLVE_V3_NORM 2, 24
    RESOLVE_V3_NORM 3, 32
    RESOLVE_V3_NORM 4, 40
    RESOLVE_V3_NORM 5, 48
    %unmacro RESOLVE_V3_NORM 2
.legacy_norm_ptrs:

    ; --- 3a. Input RMSNorm: buf_xb = rmsnorm(buf_x, in_norm) ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rsp + 24]
    mov     rcx, [rbx + CTX_DIM]
    movss   xmm0, [rbx + CTX_RMS_EPS]
    call    FN_RMSNORM

    ; --- 3b. Fused legacy Q/K/V or per-descriptor v3 projections ---
    cmp     qword [rbx + CTX_META_TABLE_PTR], 0
    jne     .v3_qkv
    mov     rdi, [rsp + 56]             ; q_proj (contiguous with k_proj, v_proj)
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_Q]      ; buf_q (contiguous with buf_k, buf_v)
    mov     rcx, [rbx + CTX_Q_DIM]
    add     rcx, [rbx + CTX_KV_DIM]
    add     rcx, [rbx + CTX_KV_DIM]     ; M = q_dim + 2*kv_dim (4096)
    mov     r8,  [rbx + CTX_DIM]        ; K = dim (1024)
    call    FN_TP_MATMUL
    jmp     .qkv_done
.v3_qkv:
    mov     edi, 6
    mov     rsi, [rsp + 16]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_BUF_Q]
    mov     r8,  [rbx + CTX_Q_DIM]
    mov     r9,  [rbx + CTX_DIM]
    call    tensor_matmul
    mov     edi, 7
    mov     rsi, [rsp + 16]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_BUF_K]
    mov     r8,  [rbx + CTX_KV_DIM]
    mov     r9,  [rbx + CTX_DIM]
    call    tensor_matmul
    mov     edi, 8
    mov     rsi, [rsp + 16]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_BUF_V]
    mov     r8,  [rbx + CTX_KV_DIM]
    mov     r9,  [rbx + CTX_DIM]
    call    tensor_matmul
.qkv_done:

    ; --- 3c. Qwen3 QK-Norm (RMSNorm per head over head_dim, in-place) ---
    cmp     dword [rbx + CTX_QK_NORM], 0
    je      .qk_done
    mov     r12, [rbx + CTX_BUF_Q]
    mov     r13, [rbx + CTX_N_HEADS]
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes
.qnorm_lp:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 32]             ; q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    movss   xmm0, [rbx + CTX_RMS_EPS]
    call    FN_RMSNORM
    add     r12, r14
    dec     r13
    jnz     .qnorm_lp

    mov     r12, [rbx + CTX_BUF_K]
    mov     r13, [rbx + CTX_N_KV_HEADS]
.knorm_lp:
    mov     rdi, r12
    mov     rsi, r12
    mov     rdx, [rsp + 40]             ; k_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    movss   xmm0, [rbx + CTX_RMS_EPS]
    call    FN_RMSNORM
    add     r12, r14
    dec     r13
    jnz     .knorm_lp
.qk_done:

    ; --- 3d. Split-half RoPE on Q and K ---
    mov     rdi, [rbx + CTX_BUF_Q]
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     rcx, [rbx + CTX_N_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    FN_ROPE_APPLY

    mov     rdi, [rbx + CTX_BUF_K]
    mov     rsi, [rbx + CTX_BUF_COS]
    mov     rdx, [rbx + CTX_BUF_SIN]
    mov     rcx, [rbx + CTX_N_KV_HEADS]
    mov     r8,  [rbx + CTX_HEAD_DIM]
    call    FN_ROPE_APPLY

    ; --- 3e. Store K, V at contiguous cache[l, kv_h, pos, head_dim] ---
    ; layer_kv_base_bytes = l * max_seq * kv_dim * 4
    mov     rax, [rsp + 16]             ; l
    imul    rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    mov     [rsp + 120], rax

%if FAST_Q8
    ; Head-major contiguous KV layout: cache[l, kv_h, pos, head_dim]
    ; Eliminates 4KB L1D set aliasing & TLB thrashing across timesteps!
    mov     r14, [rbx + CTX_HEAD_DIM]
    shl     r14, 2                      ; head_bytes (512)
    mov     r15, [rbx + CTX_MAX_SEQ]
    imul    r15, r14                    ; kv_head_stride = max_seq * head_bytes
    mov     rcx, [rsp + 0]              ; pos
    imul    rcx, r14                    ; pos_off = pos * head_bytes
    add     rax, rcx                    ; layer_kv_base + pos_off

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     r8,  [rbx + CTX_BUF_V]
    mov     r12, [rbx + CTX_N_KV_HEADS]
.kv_head_lp:
    xor     r9d, r9d
.kv_copy_lp:
    cmp     r9, r14
    jae     .kv_head_next
%if SAFE_CPU
    mov     rax, [rsi + r9]
    mov     [rdi + r9], rax
    mov     rax, [r8 + r9]
    mov     [rdx + r9], rax
    add     r9, 8
%else
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
%endif
    jmp     .kv_copy_lp
.kv_head_next:
    add     rsi, r14
    add     r8,  r14
    add     rdi, r15
    add     rdx, r15
    dec     r12
    jnz     .kv_head_lp

    ; --- 3f. Parallel GQA Attention over heads h = 0 .. n_heads - 1 ---
    mov     rdi, [rsp + 120]            ; layer_kv_base
    mov     rsi, [rsp + 0]              ; pos
    mov     edx, [rsp + 116]            ; gqa_ratio (upper 32 bits)
    shl     rdx, 32
    mov     eax, [rsp + 112]            ; att_scale float32 bits (lower 32 bits)
    or      rdx, rax
    mov     rcx, [rbx + CTX_N_HEADS]
    call    tp_gqa_attn
%else
    ; Legacy layout: cache[l, pos, kv_h, head_dim]
    mov     rcx, [rsp + 0]              ; pos
    imul    rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2
    add     rax, rcx                    ; total byte offset into k_cache / v_cache

    mov     rdi, [rbx + CTX_BUF_K_CACHE]
    add     rdi, rax
    mov     rsi, [rbx + CTX_BUF_K]
    mov     rdx, [rbx + CTX_BUF_V_CACHE]
    add     rdx, rax
    mov     r8,  [rbx + CTX_BUF_V]
    mov     rcx, [rbx + CTX_KV_DIM]
    shl     rcx, 2                      ; kv_bytes
    xor     r9d, r9d
.kv_copy_lp:
    cmp     r9, rcx
    jae     .kv_copy_done
%if SAFE_CPU
    mov     rax, [rsi + r9]
    mov     [rdi + r9], rax
    mov     rax, [r8 + r9]
    mov     [rdx + r9], rax
    add     r9, 8
%else
    vmovups ymm0, [rsi + r9]
    vmovups ymm1, [r8 + r9]
    vmovups [rdi + r9], ymm0
    vmovups [rdx + r9], ymm1
    add     r9, 32
%endif
    jmp     .kv_copy_lp
.kv_copy_done:

    ; --- 3f. GQA Attention over all heads h = 0 .. n_heads - 1 ---
    xor     r12d, r12d                  ; h = 0
.head_lp:
    cmp     r12, [rbx + CTX_N_HEADS]
    jae     .att_done

    ; kv_h = h / gqa_ratio
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 116]           ; eax = kv_h
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2                      ; kv_h_bytes = kv_h * head_dim * 4
    mov     r13, rax                    ; r13 = kv_h_bytes

    ; q_head = buf_q + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax                    ; r14 = q_head

    ; Compute attention scores[0..pos]: dot(q_head, k_cache[l, t, kv_h]) * att_scale
    mov     r15, [rbx + CTX_BUF_K_CACHE]
    add     r15, [rsp + 120]            ; layer_k_base
    add     r15, r13                    ; k_ptr for t = 0
    mov     rbp, [rbx + CTX_KV_DIM]
    shl     rbp, 2                      ; step per timestep t = kv_dim * 4

    xor     ecx, ecx                    ; t = 0
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
.score_lp:
    cmp     rcx, [rsp + 0]
    ja      .scores_done
    push    rcx
    push    r11                         ; 2 pushes -> 16B aligned
    mov     rdi, r14                    ; q_head
    mov     rsi, r15                    ; k_vec
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    FN_DOT                ; xmm0 = dot
    pop     r11
    pop     rcx
    mulss   xmm0, [rsp + 112]     ; * att_scale
    movss   [r11 + rcx*4], xmm0
    add     r15, rbp
    inc     rcx
    jmp     .score_lp

.scores_done:
    ; Softmax scores[0..pos] (length = pos + 1)
    mov     rdi, [rbx + CTX_BUF_ATT_SCR]
    mov     rsi, [rsp + 0]
    inc     rsi
    call    FN_SOFTMAX

    ; Zero att_head = buf_att_out + h * head_dim * 4
    mov     rax, r12
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax                    ; r14 = att_head

    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
%if SAFE_CPU
    xor     eax, eax
%else
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
%endif
.zero_att:
    cmp     rax, rcx
    jae     .val_accum
%if SAFE_CPU
    mov     qword [r14 + rax], 0
    add     rax, 8
%else
    vmovups [r14 + rax], ymm0
    add     rax, 32
%endif
    jmp     .zero_att

.val_accum:
    ; Weighted sum of V vectors: att_head += probs[t] * v_cache[l, t, kv_h]
    mov     r15, [rbx + CTX_BUF_V_CACHE]
    add     r15, [rsp + 120]
    add     r15, r13                    ; v_ptr for t = 0
    xor     ecx, ecx
    mov     r11, [rbx + CTX_BUF_ATT_SCR]
.val_lp:
    cmp     rcx, [rsp + 0]
    ja      .head_next
    movss   xmm0, [r11 + rcx*4]         ; prob[t]
    push    rcx
    push    r11
    mov     rdi, r14                    ; att_head
    mov     rsi, r15                    ; v_vec
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    FN_SAXPY
    pop     r11
    pop     rcx
    add     r15, rbp
    inc     rcx
    jmp     .val_lp

.head_next:
    inc     r12
    jmp     .head_lp
%endif

.att_done:
    ; --- 3g. Output projection + residual: buf_x += o_proj @ buf_att_out ---
    mov     rdi, [rsp + 80]             ; o_proj
    mov     rsi, [rbx + CTX_BUF_ATT_OUT]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_Q_DIM]
    cmp     qword [rbx + CTX_META_TABLE_PTR], 0
    jne     .v3_o_proj
    call    FN_TP_MATMUL
    jmp     .o_proj_done
.v3_o_proj:
    mov     edi, 9
    mov     rsi, [rsp + 16]
    mov     rdx, [rbx + CTX_BUF_ATT_OUT]
    mov     rcx, [rbx + CTX_BUF_XB]
    mov     r8,  [rbx + CTX_DIM]
    mov     r9,  [rbx + CTX_Q_DIM]
    call    tensor_matmul
.o_proj_done:

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    FN_VEC_ADD

    ; --- 3h. Post-attention RMSNorm + SwiGLU MLP + residual ---
    mov     rdi, [rbx + CTX_BUF_XB]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rsp + 48]             ; post_norm
    mov     rcx, [rbx + CTX_DIM]
    movss   xmm0, [rbx + CTX_RMS_EPS]
    call    FN_RMSNORM

    ; Fused legacy gate/up or descriptor-dispatched v3 projections.
    cmp     qword [rbx + CTX_META_TABLE_PTR], 0
    jne     .v3_gate_up
    mov     rdi, [rsp + 88]             ; gate_proj (contiguous with up_proj)
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_BUF_GATE]   ; buf_gate (contiguous with buf_up)
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    add     rcx, rcx                    ; M = 2 * hidden_dim (6144)
    mov     r8,  [rbx + CTX_DIM]        ; K = dim (1024)
    call    FN_TP_MATMUL
    jmp     .gate_up_done
.v3_gate_up:
    mov     edi, 10
    mov     rsi, [rsp + 16]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_BUF_GATE]
    mov     r8,  [rbx + CTX_HIDDEN_DIM]
    mov     r9,  [rbx + CTX_DIM]
    call    tensor_matmul
    mov     edi, 11
    mov     rsi, [rsp + 16]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_BUF_UP]
    mov     r8,  [rbx + CTX_HIDDEN_DIM]
    mov     r9,  [rbx + CTX_DIM]
    call    tensor_matmul
.gate_up_done:

    ; SwiGLU: buf_gate = silu(buf_gate) * buf_up
    mov     rdi, [rbx + CTX_BUF_GATE]
    mov     rsi, [rbx + CTX_BUF_UP]
    mov     rdx, [rbx + CTX_HIDDEN_DIM]
    call    FN_SILU

    ; down_proj + residual
    mov     rdi, [rsp + 104]            ; down_proj
    mov     rsi, [rbx + CTX_BUF_GATE]
    mov     rdx, [rbx + CTX_BUF_XB]
    mov     rcx, [rbx + CTX_DIM]
    mov     r8,  [rbx + CTX_HIDDEN_DIM]
    cmp     qword [rbx + CTX_META_TABLE_PTR], 0
    jne     .v3_down_proj
    call    FN_TP_MATMUL
    jmp     .down_proj_done
.v3_down_proj:
    mov     edi, 12
    mov     rsi, [rsp + 16]
    mov     rdx, [rbx + CTX_BUF_GATE]
    mov     rcx, [rbx + CTX_BUF_XB]
    mov     r8,  [rbx + CTX_DIM]
    mov     r9,  [rbx + CTX_HIDDEN_DIM]
    call    tensor_matmul
.down_proj_done:

    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_XB]
    mov     rdx, [rbx + CTX_DIM]
    call    FN_VEC_ADD

    inc     qword [rsp + 16]
    jmp     .layer_lp

.layers_done:
    cmp     qword [rsp + 8], 0
    je      .done

    ; 4. Final RMSNorm + tied LM-head projection -> buf_logits
    mov     rdi, [rbx + CTX_BUF_X]
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_FINAL_NORM_PTR]
    mov     rcx, [rbx + CTX_DIM]
    movss   xmm0, [rbx + CTX_RMS_EPS]
    call    FN_RMSNORM

    cmp     qword [rbx + CTX_META_TABLE_PTR], 0
    jne     .v3_lm_head
    mov     rdi, [rbx + CTX_LM_HEAD_PTR] ; = embeddings when tied
    mov     rsi, [rbx + CTX_BUF_X]
    mov     rdx, [rbx + CTX_BUF_LOGITS]
    mov     rcx, [rbx + CTX_VOCAB_SIZE]
    mov     r8,  [rbx + CTX_DIM]
    call    FN_TP_MATMUL
    jmp     .logits_done
.v3_lm_head:
    mov     rdi, [rbx + CTX_MMAP_BASE]
    test    dword [rdi + HDR_FLAGS], HDR_FLAG_TIED_EMB
    jz      .v3_untied_head
    mov     edi, 1
    jmp     .v3_head_call
.v3_untied_head:
    mov     edi, 14
.v3_head_call:
    mov     rsi, -1
    mov     rdx, [rbx + CTX_BUF_X]
    mov     rcx, [rbx + CTX_BUF_LOGITS]
    mov     r8,  [rbx + CTX_VOCAB_SIZE]
    mov     r9,  [rbx + CTX_DIM]
    call    tensor_matmul
.logits_done:

.done:
    add     rsp, 136
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; Per-tensor v3 projection dispatch.
; Args: id, layer, x, out, rows, cols. Descriptors have been validated by
; model_init; offsets are relative to the .asmbin mmap base.
tensor_matmul:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 16
    mov     r12d, edi
    mov     r13d, esi
    mov     r14, rdx
    mov     r15, rcx
    mov     [rsp], r8
    mov     [rsp + 8], r9
    lea     rbx, [rel g_ctx]
    mov     rdi, [rbx + CTX_META_TABLE_PTR]
    mov     esi, [rbx + CTX_N_LAYERS]
    mov     edx, r12d
    mov     ecx, r13d
    call    tensor_metadata_find
    test    rax, rax
    jz      .invalid
    mov     r10, rax
    movzx   r11d, word [r10 + 8]
    mov     rdi, [rbx + CTX_MMAP_BASE]
    add     rdi, [r10 + 24]
    mov     rsi, r14
    mov     rdx, r15
    mov     rcx, [rsp]
    mov     r8,  [rsp + 8]
    cmp     r11d, 3
    je      .q4
    cmp     r11d, 2
    jne     .invalid
%if SAFE_CPU
    call    tp_matmul_q8_0_scalar_safe
%else
    call    tp_matmul_q8_0
%endif
    jmp     .return
.q4:
%if SAFE_CPU
    call    tp_matmul_q4_0_scalar_safe
%else
    call    tp_matmul_q4_0
%endif
    jmp     .return
.invalid:
    ; Impossible after metadata validation; fail closed if context is corrupted.
.return:
    add     rsp, 16
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

%if FAST_Q8
; ----------------------------------------------------------------------------
; void gqa_attn_range(uint64 layer_kv_base, uint64 pos, uint64 scale_gqa_packed,
;                     uint64 h0, uint64 h1)
; rdi = layer_kv_base, rsi = pos, rdx = (gqa_ratio << 32) | att_scale_bits,
; rcx = h0, r8 = h1
; Thread-safe parallel GQA attention over contiguous cache[l, kv_h, pos, hd].
; ----------------------------------------------------------------------------
gqa_attn_range:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 40                     ; 6 pushes(48) + 40 + ret(8) = 96 (16B aligned)
    ; [rsp + 0]  = layer_kv_base
    ; [rsp + 8]  = pos
    ; [rsp + 16] = att_scale (f32)
    ; [rsp + 20] = gqa_ratio (u32)
    ; [rsp + 24] = h1
    ; [rsp + 32] = kv_head_stride (max_seq * head_dim * 4)

    mov     [rsp + 0], rdi
    mov     [rsp + 8], rsi
    mov     [rsp + 16], edx             ; att_scale bits
    shr     rdx, 32
    mov     [rsp + 20], edx             ; gqa_ratio
    mov     [rsp + 24], r8              ; h1

    lea     rbx, [rel g_ctx]
    mov     rbp, [rbx + CTX_HEAD_DIM]
    shl     rbp, 2                      ; rbp = head_bytes (step per t = 512B contiguous!)
    mov     rax, [rbx + CTX_MAX_SEQ]
    imul    rax, rbp
    mov     [rsp + 32], rax             ; kv_head_stride

    mov     r12, rcx                    ; h = h0
.h_lp:
    cmp     r12, [rsp + 24]
    jae     .h_done

    ; kv_h = h / gqa_ratio; r13 = layer_kv_base + kv_h * kv_head_stride
    mov     eax, r12d
    xor     edx, edx
    div     dword [rsp + 20]
    imul    rax, [rsp + 32]
    add     rax, [rsp + 0]
    mov     r13, rax

    ; q_head = buf_q + h * head_bytes
    mov     rax, r12
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_Q]
    add     r14, rax

    ; Private score buffer scr_h = buf_att_scr + h * max_seq * 4
    mov     r11, r12
    imul    r11, [rbx + CTX_MAX_SEQ]
    shl     r11, 2
    add     r11, [rbx + CTX_BUF_ATT_SCR]

    ; Scores[0..pos]: dot(q_head, k_cache[l, kv_h, t]) * att_scale
    mov     r15, [rbx + CTX_BUF_K_CACHE]
    add     r15, r13
    xor     ecx, ecx
.sc_lp:
    cmp     rcx, [rsp + 8]
    ja      .sc_done
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    FN_DOT
    pop     r11
    pop     rcx
    mulss   xmm0, [rsp + 16]
    movss   [r11 + rcx*4], xmm0
    add     r15, rbp                    ; contiguous +512B!
    inc     rcx
    jmp     .sc_lp

.sc_done:
    push    r11
    sub     rsp, 8                      ; 16B align
    mov     rdi, r11
    mov     rsi, [rsp + 24]             ; pos (rsp+8 + 16 = rsp+24)
    inc     rsi
    call    FN_SOFTMAX
    add     rsp, 8
    pop     r11

    ; Zero att_head = buf_att_out + h * head_bytes
    mov     rax, r12
    imul    rax, rbp
    mov     r14, [rbx + CTX_BUF_ATT_OUT]
    add     r14, rax
%if SAFE_CPU
    xor     eax, eax
%else
    vxorps  ymm0, ymm0, ymm0
    xor     eax, eax
%endif
.z_lp:
    cmp     rax, rbp
    jae     .v_acc
%if SAFE_CPU
    mov     qword [r14 + rax], 0
    add     rax, 8
%else
    vmovups [r14 + rax], ymm0
    add     rax, 32
%endif
    jmp     .z_lp

.v_acc:
    mov     r15, [rbx + CTX_BUF_V_CACHE]
    add     r15, r13
    xor     ecx, ecx
.v_lp:
    cmp     rcx, [rsp + 8]
    ja      .h_next
    movss   xmm0, [r11 + rcx*4]
    push    rcx
    push    r11
    mov     rdi, r14
    mov     rsi, r15
    mov     rdx, [rbx + CTX_HEAD_DIM]
    call    FN_SAXPY
    pop     r11
    pop     rcx
    add     r15, rbp                    ; contiguous +512B!
    inc     rcx
    jmp     .v_lp

.h_next:
    inc     r12
    jmp     .h_lp

.h_done:
    add     rsp, 40
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
%endif

section .rodata
align 4
t_one: dd 1.0
vm_small:  db "invalid .asmbin: file smaller than the header", 0
vm_dims:   db "invalid .asmbin: model dimensions out of range", 0
vm_heads:  db "invalid .asmbin: bad head counts (n_heads must be a multiple of n_kv_heads)", 0
vm_vocab:  db "invalid .asmbin: bad vocab size or EOS ids", 0
vm_head:   db "invalid .asmbin: LM head out of range", 0
vm_size:   db "invalid .asmbin: header file size larger than the file (truncated?)", 0
vm_tokhdr: db "invalid .asmbin: tokenizer header / merge-table size out of range", 0
vm_tokb2t: db "invalid .asmbin: tokenizer byte map out of range", 0
vm_tokoffs: db "invalid .asmbin: tokenizer string table out of range or not sorted", 0
vm_tokht:  db "invalid .asmbin: tokenizer merge table out of range", 0
vm_embed:  db "invalid .asmbin: embedding table out of range", 0
vm_layers: db "invalid .asmbin: layer / final-norm section out of range", 0
vm_meta:   db "invalid .asmbin: tensor metadata malformed or incompatible", 0
vm_q4_unavailable: db "Q4_0 inference is unavailable until per-tensor dispatch is integrated", 0

section .bss
alignb 64
g_ctx: resb CTX_SIZE
g_model_err: resq 1                    ; reason string when model_init fails validation
g_rope_factor: resd 1
g_rope_orig:   resd 1
