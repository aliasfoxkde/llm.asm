bits 64
default rel
extern cpu_startup_action

%macro CHECK 2
    cmp     eax, %1
    je      %%ok
    mov     edi, %2
    jmp     .exit
%%ok:
%endmacro

section .text
global _start
_start:
    mov     edi, 1
    mov     esi, 1
    xor     edx, edx
    call    cpu_startup_action
    CHECK   0, 1

    xor     edi, edi
    mov     esi, 2
    lea     rdx, [rel arg_cpu_info]
    call    cpu_startup_action
    CHECK   1, 2

    xor     edi, edi
    mov     esi, 2
    lea     rdx, [rel arg_help]
    call    cpu_startup_action
    CHECK   2, 3

    xor     edi, edi
    mov     esi, 2
    lea     rdx, [rel arg_short_help]
    call    cpu_startup_action
    CHECK   2, 4

    xor     edi, edi
    mov     esi, 2
    lea     rdx, [rel arg_model]
    call    cpu_startup_action
    CHECK   3, 5

    xor     edi, edi
    mov     esi, 1
    xor     edx, edx
    call    cpu_startup_action
    CHECK   3, 6

    xor     edi, edi
    mov     esi, 3
    lea     rdx, [rel arg_cpu_info]
    call    cpu_startup_action
    CHECK   3, 7

    mov     edi, 2
    mov     esi, 2
    lea     rdx, [rel arg_cpu_info]
    call    cpu_startup_action
    CHECK   3, 8

    mov     edi, 99
    mov     esi, 2
    lea     rdx, [rel arg_cpu_info]
    call    cpu_startup_action
    CHECK   3, 9

    xor     edi, edi
.exit:
    mov     eax, 60
    syscall

section .rodata
arg_cpu_info:   db "--cpu-info", 0
arg_help:       db "--help", 0
arg_short_help: db "-h", 0
arg_model:      db "-m", 0
