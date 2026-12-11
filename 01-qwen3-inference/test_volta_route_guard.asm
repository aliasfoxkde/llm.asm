; Minimal shape-valid context to exercise gpu_init's multi-device route guard.
; The test must run on a host with at least two visible CUDA devices and with
; CUDA_VISIBLE_DEVICES unset. It exits from gpu_init before context retention.
bits 64
default rel

%include "constants.inc"

extern g_ctx
extern gpu_init

global _start

section .text
_start:
    mov     dword [g_ctx + CTX_FP16_SCALES], 1
    mov     qword [g_ctx + CTX_HEAD_DIM], 128
    mov     qword [g_ctx + CTX_DIM], 512
    mov     qword [g_ctx + CTX_Q_DIM], 512
    mov     qword [g_ctx + CTX_HIDDEN_DIM], 512
    mov     qword [g_ctx + CTX_MAX_SEQ], 1024
    call    gpu_init

    ; Reaching this point means the ambiguous-route guard did not fire.
    mov     edi, 99
    mov     eax, 60
    syscall
