bits 64
default rel

%include "cpu_features.inc"

extern cpu_decode

section .text
global _start

_start:
    lea     rdi, [rel case_avx2]
    lea     rsi, [rel result]
    call    cpu_decode
    cmp     dword [rel result + CPU_OUT_FAMILY], 6
    jne     .fail
    cmp     dword [rel result + CPU_OUT_MODEL], 0xA9
    jne     .fail
    cmp     qword [rel result + CPU_OUT_FLAGS], 2047
    jne     .fail
    cmp     dword [rel result + CPU_OUT_KERNEL], CPU_KERNEL_AVX2_Q8
    jne     .fail

    lea     rdi, [rel case_sse42]
    lea     rsi, [rel result]
    call    cpu_decode
    cmp     dword [rel result + CPU_OUT_FAMILY], 6
    jne     .fail
    cmp     dword [rel result + CPU_OUT_MODEL], 0x1A
    jne     .fail
    cmp     qword [rel result + CPU_OUT_FLAGS], CPU_FEAT_SSE42
    jne     .fail
    cmp     dword [rel result + CPU_OUT_KERNEL], CPU_KERNEL_UNSUPPORTED
    jne     .fail

    lea     rdi, [rel case_no_fma]
    lea     rsi, [rel result]
    call    cpu_decode
    cmp     qword [rel result + CPU_OUT_FLAGS], 1527
    jne     .fail
    cmp     dword [rel result + CPU_OUT_KERNEL], CPU_KERNEL_UNSUPPORTED
    jne     .fail

    lea     rdi, [rel case_no_f16c]
    lea     rsi, [rel result]
    call    cpu_decode
    cmp     qword [rel result + CPU_OUT_FLAGS], 1007
    jne     .fail
    cmp     dword [rel result + CPU_OUT_KERNEL], CPU_KERNEL_UNSUPPORTED
    jne     .fail

    lea     rdi, [rel case_no_osxsave]
    lea     rsi, [rel result]
    call    cpu_decode
    cmp     qword [rel result + CPU_OUT_FLAGS], 31
    jne     .fail
    cmp     dword [rel result + CPU_OUT_KERNEL], CPU_KERNEL_UNSUPPORTED
    jne     .fail

    lea     rdi, [rel case_bad_xcr0]
    lea     rsi, [rel result]
    call    cpu_decode
    cmp     qword [rel result + CPU_OUT_FLAGS], 63
    jne     .fail
    cmp     dword [rel result + CPU_OUT_KERNEL], CPU_KERNEL_UNSUPPORTED
    jne     .fail

    lea     rdi, [rel case_leaf1_only]
    lea     rsi, [rel result]
    call    cpu_decode
    cmp     qword [rel result + CPU_OUT_FLAGS], 1787
    jne     .fail
    cmp     dword [rel result + CPU_OUT_KERNEL], CPU_KERNEL_UNSUPPORTED
    jne     .fail

    lea     rdi, [rel case_extended_family]
    lea     rsi, [rel result]
    call    cpu_decode
    cmp     dword [rel result + CPU_OUT_FAMILY], 17
    jne     .fail
    cmp     dword [rel result + CPU_OUT_MODEL], 0x43
    jne     .fail
    cmp     qword [rel result + CPU_OUT_FLAGS], 0
    jne     .fail

    lea     rdi, [rel case_old_leaf]
    lea     rsi, [rel result]
    call    cpu_decode
    cmp     dword [rel result + CPU_OUT_FAMILY], 0
    jne     .fail
    cmp     dword [rel result + CPU_OUT_MODEL], 0
    jne     .fail
    cmp     qword [rel result + CPU_OUT_FLAGS], 0
    jne     .fail
    cmp     dword [rel result + CPU_OUT_KERNEL], CPU_KERNEL_UNSUPPORTED
    jne     .fail

    xor     edi, edi
    jmp     .exit
.fail:
    mov     edi, 1
.exit:
    mov     eax, 60
    syscall

section .data
align 8
case_avx2:
    dd 7, ((6 << 8) | (9 << 4) | (0xA << 16))
    dd ((1 << 20) | (1 << 12) | (1 << 27) | (1 << 28) | (1 << 29)), (1 << 5)
    dq 6
case_sse42:
    dd 7, ((6 << 8) | (0xA << 4) | (1 << 16))
    dd (1 << 20), 0
    dq 0
case_no_osxsave:
    dd 7, 0x6A520
    dd ((1 << 20) | (1 << 12) | (1 << 28) | (1 << 29)), (1 << 5)
    dq 6
case_no_fma:
    dd 7, 0x6A520
    dd ((1 << 20) | (1 << 27) | (1 << 28) | (1 << 29)), (1 << 5)
    dq 6
case_no_f16c:
    dd 7, 0x6A520
    dd ((1 << 20) | (1 << 12) | (1 << 27) | (1 << 28)), (1 << 5)
    dq 6
case_bad_xcr0:
    dd 7, 0x6A520
    dd ((1 << 20) | (1 << 12) | (1 << 27) | (1 << 28) | (1 << 29)), (1 << 5)
    dq 2
case_leaf1_only:
    dd 1, 0x6A520
    dd ((1 << 20) | (1 << 12) | (1 << 27) | (1 << 28) | (1 << 29)), (1 << 5)
    dq 6
case_extended_family:
    dd 1, ((0x0f << 8) | (2 << 20) | (3 << 4) | (4 << 16))
    dd 0, 0
    dq 0
case_old_leaf:
    dd 0, 0x6A520, 0xffffffff, 0xffffffff
    dq 0xffffffffffffffff

section .bss
align 8
result: resb CPU_OUT_SIZE
