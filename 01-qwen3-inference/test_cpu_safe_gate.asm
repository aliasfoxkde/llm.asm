bits 64
default rel
%include "cpu_features.inc"
extern cpu_decode
extern cpu_startup_action

section .text
global _start
_start:
    ; Mock an X5675-class CPUID inventory: SSE4.2, no AVX/OSXSAVE.
    mov     dword [rel cpu_input + CPU_IN_MAX_LEAF], 7
    mov     dword [rel cpu_input + CPU_IN_SIGNATURE], 0x000206c2
    mov     dword [rel cpu_input + CPU_IN_LEAF1_ECX], (1 << 20)
    mov     dword [rel cpu_input + CPU_IN_LEAF7_EBX], 0
    mov     qword [rel cpu_input + CPU_IN_XCR0], 0
    lea     rdi, [rel cpu_input]
    lea     rsi, [rel cpu_output]
    call    cpu_decode
    cmp     dword [rel cpu_output + CPU_OUT_KERNEL], CPU_KERNEL_SCALAR_Q8_SAFE
    jne     .fail_1

    ; Safe binary may run this selected backend without AVX state.
    mov     edi, CPU_KERNEL_SCALAR_Q8_SAFE
    mov     esi, 2
    lea     rdx, [rel arg_model]
    call    cpu_startup_action
    test    eax, eax
    jnz     .fail_2

    ; A fully capable host still selects the compile-time scalar backend.
    mov     dword [rel cpu_input + CPU_IN_LEAF1_ECX], (1 << 20) | (1 << 27) | (1 << 28) | (1 << 12) | (1 << 29)
    mov     dword [rel cpu_input + CPU_IN_LEAF7_EBX], (1 << 5)
    mov     qword [rel cpu_input + CPU_IN_XCR0], 6
    lea     rdi, [rel cpu_input]
    lea     rsi, [rel cpu_output]
    call    cpu_decode
    cmp     dword [rel cpu_output + CPU_OUT_KERNEL], CPU_KERNEL_SCALAR_Q8_SAFE
    jne     .fail_3

    ; Unknown and unsupported families remain fail-closed.
    xor     edi, edi
    mov     esi, 2
    lea     rdx, [rel arg_model]
    call    cpu_startup_action
    cmp     eax, CPU_STARTUP_REJECT
    jne     .fail_4
    xor     edi, edi
    jmp     .exit
.fail_1:
    mov     edi, 1
    jmp     .exit
.fail_2:
    mov     edi, 2
    jmp     .exit
.fail_3:
    mov     edi, 3
    jmp     .exit
.fail_4:
    mov     edi, 4
.exit:
    mov     eax, 60
    syscall

section .rodata
arg_model: db "-m", 0

section .bss
alignb 8
cpu_input:  resb CPU_IN_SIZE
cpu_output: resb CPU_OUT_SIZE
