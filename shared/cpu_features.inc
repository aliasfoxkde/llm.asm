%define CPU_IN_MAX_LEAF      0
%define CPU_IN_SIGNATURE     4
%define CPU_IN_LEAF1_ECX     8
%define CPU_IN_LEAF7_EBX     12
%define CPU_IN_XCR0          16
%define CPU_IN_SIZE          24

%define CPU_OUT_FAMILY       0
%define CPU_OUT_MODEL        4
%define CPU_OUT_FLAGS        8
%define CPU_OUT_KERNEL       16
%define CPU_OUT_SIZE         24

%define CPU_FEAT_SSE42        (1 << 0)
%define CPU_FEAT_AVX          (1 << 1)
%define CPU_FEAT_AVX2         (1 << 2)
%define CPU_FEAT_FMA          (1 << 3)
%define CPU_FEAT_F16C         (1 << 4)
%define CPU_FEAT_OSXSAVE      (1 << 5)
%define CPU_FEAT_AVX_STATE    (1 << 6)
%define CPU_FEAT_AVX_USABLE   (1 << 7)
%define CPU_FEAT_AVX2_USABLE  (1 << 8)
%define CPU_FEAT_FMA_USABLE   (1 << 9)
%define CPU_FEAT_F16C_USABLE  (1 << 10)

%define CPU_KERNEL_UNSUPPORTED 0
%define CPU_KERNEL_AVX2_Q8     1
%define CPU_KERNEL_SCALAR_Q8_SAFE 2

%define CPU_STARTUP_RUN        0
%define CPU_STARTUP_INFO       1
%define CPU_STARTUP_HELP       2
%define CPU_STARTUP_REJECT     3
