#include <cuda.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ELEMENT_COUNT 16

static int report_cuda(CUresult result, const char *operation) {
    if (result == CUDA_SUCCESS) return 0;
    const char *name = NULL;
    const char *description = NULL;
    (void)cuGetErrorName(result, &name);
    (void)cuGetErrorString(result, &description);
    fprintf(stderr, "%s failed: %s (%s)\n", operation,
            name ? name : "unknown CUDA error",
            description ? description : "no description");
    return 1;
}

static char *read_ptx(void) {
    FILE *file = fopen("shared/volta_smoke.ptx", "rb");
    if (!file) {
        perror("open shared/volta_smoke.ptx");
        return NULL;
    }
    if (fseek(file, 0, SEEK_END) != 0) {
        perror("seek shared/volta_smoke.ptx");
        fclose(file);
        return NULL;
    }
    long length = ftell(file);
    if (length <= 0 || fseek(file, 0, SEEK_SET) != 0) {
        fprintf(stderr, "invalid PTX size\n");
        fclose(file);
        return NULL;
    }
    char *text = malloc((size_t)length + 1);
    if (!text) {
        perror("allocate PTX buffer");
        fclose(file);
        return NULL;
    }
    if (fread(text, 1, (size_t)length, file) != (size_t)length) {
        perror("read shared/volta_smoke.ptx");
        free(text);
        fclose(file);
        return NULL;
    }
    fclose(file);
    text[length] = '\0';
    return text;
}

int main(void) {
    CUdevice device = 0;
    CUcontext context = NULL;
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUdeviceptr input_device = 0;
    CUdeviceptr output_device = 0;
    uint32_t input[ELEMENT_COUNT];
    uint32_t output[ELEMENT_COUNT] = {0};
    char pci_bus_id[32] = {0};
    int major = 0;
    int minor = 0;
    char *ptx = NULL;
    int failed = 1;

    if (report_cuda(cuInit(0), "cuInit") != 0 ||
        report_cuda(cuDeviceGet(&device, 0), "cuDeviceGet") != 0 ||
        report_cuda(cuDeviceGetAttribute(
                        &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                        device),
                    "query compute capability major") != 0 ||
        report_cuda(cuDeviceGetAttribute(
                        &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                        device),
                    "query compute capability minor") != 0 ||
        report_cuda(cuDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), device),
                    "query PCI bus id") != 0) {
        goto cleanup;
    }
    if (major != 7 || minor != 0) {
        fprintf(stderr, "expected V100 CC7.0, selected device reports CC%d.%d\n",
                major, minor);
        goto cleanup;
    }
    printf("selected visible device 0: CC%d.%d, PCI %s\n", major, minor,
           pci_bus_id);

    ptx = read_ptx();
    if (!ptx) goto cleanup;
    if (report_cuda(cuCtxCreate(&context, 0, device), "cuCtxCreate") != 0 ||
        report_cuda(cuModuleLoadData(&module, ptx), "cuModuleLoadData") != 0 ||
        report_cuda(cuModuleGetFunction(&function, module, "add_seven_u32"),
                    "cuModuleGetFunction") != 0 ||
        report_cuda(cuMemAlloc(&input_device, sizeof(input)), "allocate input") != 0 ||
        report_cuda(cuMemAlloc(&output_device, sizeof(output)), "allocate output") != 0) {
        goto cleanup;
    }

    for (uint32_t i = 0; i < ELEMENT_COUNT; ++i) input[i] = i * 17u + 3u;
    if (report_cuda(cuMemcpyHtoD(input_device, input, sizeof(input)),
                    "upload input") != 0) {
        goto cleanup;
    }
    void *arguments[] = {&input_device, &output_device, &(uint32_t){ELEMENT_COUNT}};
    if (report_cuda(cuLaunchKernel(function, 1, 1, 1, 32, 1, 1, 0, NULL,
                                   arguments, NULL),
                    "launch add_seven_u32") != 0 ||
        report_cuda(cuCtxSynchronize(), "synchronize kernel") != 0 ||
        report_cuda(cuMemcpyDtoH(output, output_device, sizeof(output)),
                    "download output") != 0) {
        goto cleanup;
    }
    for (uint32_t i = 0; i < ELEMENT_COUNT; ++i) {
        if (output[i] != input[i] + 7u) {
            fprintf(stderr, "output mismatch at %u: got %u expected %u\n", i,
                    output[i], input[i] + 7u);
            goto cleanup;
        }
    }
    puts("PASS: CC7.0 PTX add kernel matched all 16 expected values");
    failed = 0;

cleanup:
    if (output_device) (void)cuMemFree(output_device);
    if (input_device) (void)cuMemFree(input_device);
    if (module) (void)cuModuleUnload(module);
    if (context) (void)cuCtxDestroy(context);
    free(ptx);
    return failed;
}
