; Constant-time identity lookup in a validated canonical v3 descriptor table.
%include "constants.inc"

global tensor_metadata_find
global tensor_metadata_same_format

section .text

; const void *tensor_metadata_find(const void *table, uint32 n_layers,
;                                  uint32 tensor_id, int32 layer)
; Returns a descriptor pointer, or NULL. Layer tensors require 0 <= layer <
; n_layers; global tensors (embedding, final norm, LM head) require layer=-1.
; The table must already have passed validate_tensor_metadata.
tensor_metadata_find:
    test    rdi, rdi
    jz      .invalid
    cmp     dword [rdi], 0x444D5441     ; ATMD
    jne     .invalid
    mov     r8d, [rdi + 12]             ; descriptor count
    mov     r9d, edx                    ; tensor id
    cmp     r9d, 1
    je      .embedding
    cmp     r9d, 13
    je      .final_norm
    cmp     r9d, 14
    je      .lm_head
    cmp     r9d, 2
    jb      .invalid
    cmp     r9d, 12
    ja      .invalid
    test    ecx, ecx
    js      .invalid
    cmp     ecx, esi
    jae     .invalid
    mov     eax, ecx
    imul    eax, 11
    add     eax, r9d
    dec     eax                         ; idx=1 + layer*11 + (id-2)
    jmp     .check_index
.embedding:
    cmp     ecx, -1
    jne     .invalid
    xor     eax, eax
    jmp     .check_index
.final_norm:
    cmp     ecx, -1
    jne     .invalid
    mov     eax, esi
    imul    eax, 11
    inc     eax
    jmp     .check_index
.lm_head:
    cmp     ecx, -1
    jne     .invalid
    mov     eax, esi
    imul    eax, 11
    add     eax, 2
.check_index:
    cmp     eax, r8d
    jae     .invalid
    imul    rax, 40
    lea     rax, [rdi + 16 + rax]
    cmp     [rax], r9d
    jne     .invalid
    cmp     [rax + 4], ecx
    jne     .invalid
    ret
.invalid:
    xor     eax, eax
    ret

; uint32 tensor_metadata_same_format(table, n_layers, id_a, layer_a,
;                                    id_b, layer_b)
; Returns 1 iff both valid descriptors have identical dtype and layout.
tensor_metadata_same_format:
    push    rbx
    sub     rsp, 32
    mov     [rsp], rdi
    mov     [rsp + 8], esi
    mov     [rsp + 16], r8d
    mov     [rsp + 24], r9d
    call    tensor_metadata_find
    test    rax, rax
    jz      .different
    mov     rbx, rax
    mov     rdi, [rsp]
    mov     esi, [rsp + 8]
    mov     edx, [rsp + 16]
    mov     ecx, [rsp + 24]
    call    tensor_metadata_find
    test    rax, rax
    jz      .different
    movzx   ecx, word [rbx + 8]
    cmp     cx, [rax + 8]
    jne     .different
    movzx   ecx, word [rbx + 10]
    cmp     cx, [rax + 10]
    jne     .different
    mov     eax, 1
    jmp     .done
.different:
    xor     eax, eax
.done:
    add     rsp, 32
    pop     rbx
    ret
