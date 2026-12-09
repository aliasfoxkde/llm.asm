bits 64
default rel

%include "cpu_features.inc"

%ifndef SAFE_CPU
%define SAFE_CPU 0
%endif

section .text
global cpu_detect
global cpu_decode
global cpu_startup_action
global cpu_reject_startup
global cpu_print_info
global cpu_vendor
global cpu_cpuinfo
global cpu_selected_kernel

extern write_cstr
extern write_u64
extern str_eq
extern sys_exit_group

; Read CPUID and OS AVX state. This function and cpu_decode contain only
; baseline integer instructions; xgetbv runs only after OSXSAVE and AVX checks.
cpu_detect:
    push    rbx
    xor     eax, eax
    cpuid
    mov     [rel cpu_cpuinfo + CPU_IN_MAX_LEAF], eax
    mov     [rel cpu_vendor], ebx
    mov     [rel cpu_vendor + 4], edx
    mov     [rel cpu_vendor + 8], ecx
    mov     byte [rel cpu_vendor + 12], 0
    mov     qword [rel cpu_cpuinfo + CPU_IN_XCR0], 0
    mov     dword [rel cpu_cpuinfo + CPU_IN_SIGNATURE], 0
    mov     dword [rel cpu_cpuinfo + CPU_IN_LEAF1_ECX], 0
    mov     dword [rel cpu_cpuinfo + CPU_IN_LEAF7_EBX], 0

    cmp     dword [rel cpu_cpuinfo + CPU_IN_MAX_LEAF], 1
    jb      .decode
    mov     eax, 1
    xor     ecx, ecx
    cpuid
    mov     [rel cpu_cpuinfo + CPU_IN_SIGNATURE], eax
    mov     [rel cpu_cpuinfo + CPU_IN_LEAF1_ECX], ecx

    cmp     dword [rel cpu_cpuinfo + CPU_IN_MAX_LEAF], 7
    jb      .check_xstate
    mov     eax, 7
    xor     ecx, ecx
    cpuid
    mov     [rel cpu_cpuinfo + CPU_IN_LEAF7_EBX], ebx

.check_xstate:
    mov     ecx, [rel cpu_cpuinfo + CPU_IN_LEAF1_ECX]
    and     ecx, (1 << 27) | (1 << 28) ; OSXSAVE and AVX
    cmp     ecx, (1 << 27) | (1 << 28)
    jne     .decode
    xor     ecx, ecx                    ; XCR0
    xgetbv
    shl     rdx, 32
    or      rax, rdx
    mov     [rel cpu_cpuinfo + CPU_IN_XCR0], rax

.decode:
    lea     rdi, [rel cpu_cpuinfo]
    lea     rsi, [rel cpu_features]
    call    cpu_decode
    mov     eax, [rel cpu_features + CPU_OUT_FAMILY]
    mov     [rel cpu_family], eax
    mov     eax, [rel cpu_features + CPU_OUT_MODEL]
    mov     [rel cpu_model], eax
    mov     rax, [rel cpu_features + CPU_OUT_FLAGS]
    mov     [rel cpu_flags], rax
    mov     eax, [rel cpu_features + CPU_OUT_KERNEL]
    mov     [rel cpu_selected_kernel], eax
    pop     rbx
    ret

; cpu_decode(input*, output*). Pure integer decoder for deterministic tests.
; Input layout is documented in cpu_features.inc.
cpu_decode:
    mov     dword [rsi + CPU_OUT_FAMILY], 0
    mov     dword [rsi + CPU_OUT_MODEL], 0
    mov     qword [rsi + CPU_OUT_FLAGS], 0
    mov     dword [rsi + CPU_OUT_KERNEL], CPU_KERNEL_UNSUPPORTED
    cmp     dword [rdi + CPU_IN_MAX_LEAF], 1
    jb      .return
%if SAFE_CPU
    mov     dword [rsi + CPU_OUT_KERNEL], CPU_KERNEL_SCALAR_Q8_SAFE
%endif

    mov     r10d, [rdi + CPU_IN_SIGNATURE]
    mov     r8d, r10d
    shr     r8d, 8
    and     r8d, 0x0f                   ; base family
    mov     r9d, r8d
    cmp     r8d, 0x0f
    jne     .family_ready
    mov     ecx, r10d
    shr     ecx, 20
    and     ecx, 0xff
    add     r9d, ecx                    ; extended family
.family_ready:
    mov     [rsi + CPU_OUT_FAMILY], r9d
    mov     ecx, r10d
    shr     ecx, 4
    and     ecx, 0x0f                   ; base model
    cmp     r8d, 6
    je      .extended_model
    cmp     r8d, 0x0f
    jne     .model_ready
.extended_model:
    mov     edx, r10d
    shr     edx, 16
    and     edx, 0x0f
    shl     edx, 4
    or      ecx, edx
.model_ready:
    mov     [rsi + CPU_OUT_MODEL], ecx

    mov     r10d, [rdi + CPU_IN_LEAF1_ECX]
    test    r10d, 1 << 20
    jz      .no_sse42
    or      qword [rsi + CPU_OUT_FLAGS], CPU_FEAT_SSE42
.no_sse42:
    test    r10d, 1 << 28
    jz      .no_avx
    or      qword [rsi + CPU_OUT_FLAGS], CPU_FEAT_AVX
.no_avx:
    test    r10d, 1 << 12
    jz      .no_fma
    or      qword [rsi + CPU_OUT_FLAGS], CPU_FEAT_FMA
.no_fma:
    test    r10d, 1 << 29
    jz      .no_f16c
    or      qword [rsi + CPU_OUT_FLAGS], CPU_FEAT_F16C
.no_f16c:
    test    r10d, 1 << 27
    jz      .no_osxsave
    or      qword [rsi + CPU_OUT_FLAGS], CPU_FEAT_OSXSAVE
.no_osxsave:
    cmp     dword [rdi + CPU_IN_MAX_LEAF], 7
    jb      .check_xcr0
    test    dword [rdi + CPU_IN_LEAF7_EBX], 1 << 5
    jz      .check_xcr0
    or      qword [rsi + CPU_OUT_FLAGS], CPU_FEAT_AVX2

.check_xcr0:
    mov     rax, [rsi + CPU_OUT_FLAGS]
    mov     rdx, CPU_FEAT_OSXSAVE | CPU_FEAT_AVX
    and     rax, rdx
    cmp     rax, rdx
    jne     .return
    test    qword [rdi + CPU_IN_XCR0], 6
    jz      .return
    mov     rax, [rdi + CPU_IN_XCR0]
    and     eax, 6
    cmp     eax, 6
    jne     .return

    or      qword [rsi + CPU_OUT_FLAGS], CPU_FEAT_AVX_STATE | CPU_FEAT_AVX_USABLE
    test    qword [rsi + CPU_OUT_FLAGS], CPU_FEAT_AVX2
    jz      .no_avx2_usable
    or      qword [rsi + CPU_OUT_FLAGS], CPU_FEAT_AVX2_USABLE
.no_avx2_usable:
    test    qword [rsi + CPU_OUT_FLAGS], CPU_FEAT_FMA
    jz      .no_fma_usable
    or      qword [rsi + CPU_OUT_FLAGS], CPU_FEAT_FMA_USABLE
.no_fma_usable:
    test    qword [rsi + CPU_OUT_FLAGS], CPU_FEAT_F16C
    jz      .no_f16c_usable
    or      qword [rsi + CPU_OUT_FLAGS], CPU_FEAT_F16C_USABLE
.no_f16c_usable:
    mov     rdx, CPU_FEAT_AVX2_USABLE | CPU_FEAT_FMA_USABLE | CPU_FEAT_F16C_USABLE
    mov     rax, [rsi + CPU_OUT_FLAGS]
    and     rax, rdx
    cmp     rax, rdx
    jne     .return
%if !SAFE_CPU
    mov     dword [rsi + CPU_OUT_KERNEL], CPU_KERNEL_AVX2_Q8
%endif
.return:
    ret

; cpu_startup_action(kernel_id, argc, argv1) -> RUN / INFO / HELP / REJECT.
; Unsupported CPUs are limited to standalone diagnostics before any AVX code.
cpu_startup_action:
    push    rbx                            ; align nested str_eq calls
    cmp     edi, CPU_KERNEL_AVX2_Q8
    je      .run
%if SAFE_CPU
    cmp     edi, CPU_KERNEL_SCALAR_Q8_SAFE
    je      .run
%endif
    cmp     edi, CPU_KERNEL_UNSUPPORTED
    jne     .reject
    cmp     esi, 2
    jne     .reject
    test    rdx, rdx
    jz      .reject
    mov     rbx, rdx
    mov     rdi, rbx
    lea     rsi, [rel flag_cpu_info]
    call    str_eq
    test    eax, eax
    jnz     .info
    mov     rdi, rbx
    lea     rsi, [rel flag_help]
    call    str_eq
    test    eax, eax
    jnz     .help
    mov     rdi, rbx
    lea     rsi, [rel flag_short_help]
    call    str_eq
    test    eax, eax
    jnz     .help
.reject:
    mov     eax, CPU_STARTUP_REJECT
    pop     rbx
    ret
.run:
    xor     eax, eax
    pop     rbx
    ret
.info:
    mov     eax, CPU_STARTUP_INFO
    pop     rbx
    ret
.help:
    mov     eax, CPU_STARTUP_HELP
    pop     rbx
    ret

; Emit the fail-closed startup message and exit with status 2. This path is
; deliberately kept in the integer-only CPU support module for direct testing.
cpu_reject_startup:
    sub     rsp, 8
    mov     edi, 2
    lea     rsi, [rel msg_err_unsupported_cpu]
    call    write_cstr
    mov     edi, 2
    call    sys_exit_group
    ud2

; Optional user-facing inventory command. The formatting calls are integer-only.
cpu_print_info:
    push    rbp                            ; align stack for nested calls
    mov     edi, 1
    lea     rsi, [rel msg_vendor]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel cpu_vendor]
    call    write_cstr
    mov     edi, 1
    lea     rsi, [rel msg_family]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel cpu_family]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_model]
    call    write_cstr
    mov     edi, 1
    mov     esi, [rel cpu_model]
    call    write_u64
    mov     edi, 1
    lea     rsi, [rel msg_features]
    call    write_cstr
%macro PRINT_FEATURE 2
    mov     edi, 1
    lea     rsi, [rel %1]
    call    write_cstr
    test    qword [rel cpu_flags], %2
    jz      %%no
    mov     edi, 1
    lea     rsi, [rel msg_yes]
    call    write_cstr
    jmp     %%next
%%no:
    mov     edi, 1
    lea     rsi, [rel msg_no]
    call    write_cstr
%%next:
%endmacro
    PRINT_FEATURE msg_sse42, CPU_FEAT_SSE42
    PRINT_FEATURE msg_avx, CPU_FEAT_AVX
    PRINT_FEATURE msg_avx2, CPU_FEAT_AVX2
    PRINT_FEATURE msg_fma, CPU_FEAT_FMA
    PRINT_FEATURE msg_f16c, CPU_FEAT_F16C
    PRINT_FEATURE msg_osxsave, CPU_FEAT_OSXSAVE
    PRINT_FEATURE msg_avx_state, CPU_FEAT_AVX_STATE
    PRINT_FEATURE msg_avx2_usable, CPU_FEAT_AVX2_USABLE
    mov     edi, 1
    lea     rsi, [rel msg_kernel]
    call    write_cstr
%if SAFE_CPU
    cmp     dword [rel cpu_selected_kernel], CPU_KERNEL_SCALAR_Q8_SAFE
    jne     .unsupported_kernel
    mov     edi, 1
    lea     rsi, [rel msg_kernel_scalar]
    call    write_cstr
    jmp     .printed
%endif
    cmp     dword [rel cpu_selected_kernel], CPU_KERNEL_AVX2_Q8
    jne     .unsupported_kernel
    mov     edi, 1
    lea     rsi, [rel msg_kernel_avx2]
    call    write_cstr
    jmp     .printed
.unsupported_kernel:
    mov     edi, 1
    lea     rsi, [rel msg_kernel_none]
    call    write_cstr
.printed:
    pop     rbp
    ret

section .rodata
flag_cpu_info:   db "--cpu-info", 0
flag_help:       db "--help", 0
flag_short_help: db "-h", 0
msg_err_unsupported_cpu: db "error: CPU lacks AVX2/FMA/F16C with OS-enabled AVX state; inference is unavailable", 10, 0
msg_vendor:       db "vendor=", 0
msg_family:       db 10, "family=", 0
msg_model:        db 10, "model=", 0
msg_features:     db 10, "features: ", 0
msg_sse42:        db "SSE4.2=", 0
msg_avx:          db " AVX=", 0
msg_avx2:         db " AVX2=", 0
msg_fma:          db " FMA=", 0
msg_f16c:         db " F16C=", 0
msg_osxsave:      db " OSXSAVE=", 0
msg_avx_state:    db " AVX_STATE=", 0
msg_avx2_usable:  db " AVX2_USABLE=", 0
msg_kernel:       db 10, "selected_kernel_family=", 0
msg_kernel_avx2:  db "AVX2_Q8", 10, 0
msg_kernel_scalar: db "SCALAR_Q8_SAFE", 10, 0
msg_kernel_none:  db "unsupported (no compatible fallback)", 10, 0
msg_yes:          db "1", 0
msg_no:           db "0", 0

section .bss
alignb 8
cpu_vendor:          resb 13
alignb 8
cpu_cpuinfo:         resb CPU_IN_SIZE
cpu_features:        resb CPU_OUT_SIZE
cpu_family:          resd 1
cpu_model:           resd 1
cpu_flags:           resq 1
cpu_selected_kernel: resd 1
