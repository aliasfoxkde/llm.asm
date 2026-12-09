bits 64
default rel

extern cpu_reject_startup

section .text
global _start
_start:
    call    cpu_reject_startup
    mov     edi, 99
    mov     eax, 60
    syscall
