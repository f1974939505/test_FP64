#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda_runtime.h>
#include <math.h>

// 简单的错误检查宏
#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s\n",                          \
                    __FILE__, __LINE__, cudaGetErrorString(err__));            \
            exit(EXIT_FAILURE);                                                \
        }                                                                      \
    } while (0)

// 每个 block 中的线程数，可根据需要调整
static const int THREADS_PER_BLOCK = 256;

// ──────────────────────────────────────────────
// 用法说明
// ──────────────────────────────────────────────
static void usage(const char *prog) {
    printf("用法: %s [选项]\n", prog);
    printf("选项:\n");
    printf("  -d, --device <n>   选择 GPU 设备索引 (默认 0)\n");
    printf("  -n, --iters  <n>   每次线程的 FMA 循环迭代次数 (默认 %d)\n", 1 << 20);
    printf("  -l, --list         列出所有可用的 GPU 设备\n");
    printf("  -h, --help         显示此帮助信息\n");
}

// ──────────────────────────────────────────────
// 列出所有 GPU
// ──────────────────────────────────────────────
static void list_devices() {
    int count = 0;
    CHECK_CUDA(cudaGetDeviceCount(&count));
    printf("检测到 %d 个 CUDA 设备:\n\n", count);
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop;
        CHECK_CUDA(cudaGetDeviceProperties(&prop, i));
        printf("  [%d] %-40s CC=%d.%d  SM=%d  显存=%.1f GB\n",
               i, prop.name,
               prop.major, prop.minor,
               prop.multiProcessorCount,
               (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    }
}

// 内核：每个线程在寄存器中做大量 double FMA
__global__ void dp_fma_kernel(double * __restrict__ out, int iters)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // 使用多个寄存器变量增加 ILP，减少流水线停顿
    double a0 = 1.0000001, a1 = 2.0000001, a2 = 3.0000001, a3 = 4.0000001;
    double b0 = 1.0000002, b1 = 2.0000002, b2 = 3.0000002, b3 = 4.0000002;
    double c0 = 0.0,       c1 = 0.0,       c2 = 0.0,       c3 = 0.0;

    // 适度展开循环，NVCC 会进一步优化
    #pragma unroll 128
    for (int i = 0; i < iters; ++i) {
        c0 = fma(a0, b0, c0);
        c1 = fma(a1, b1, c1);
        c2 = fma(a2, b2, c2);
        c3 = fma(a3, b3, c3);
    }

    // 防止优化器把计算全部消掉：写回一个结果
    out[tid] = c0 + c1 + c2 + c3;
}

int main(int argc, char** argv)
{
    int device  = 0;
    int iters   = 1 << 20;  // 默认 ~1M 次循环
    int do_list = 0;

    // ── 解析命令行参数 ──
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else if (strcmp(argv[i], "-l") == 0 || strcmp(argv[i], "--list") == 0) {
            do_list = 1;
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--device") == 0) {
            if (i + 1 < argc) device = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--iters") == 0) {
            if (i + 1 < argc) iters = atoi(argv[++i]);
        } else {
            // 兼容旧用法: 直接给数字当作 iters
            iters = atoi(argv[i]);
        }
    }

    if (do_list) {
        list_devices();
        return 0;
    }

    if (iters <= 0) iters = 1 << 20;

    // ── 显示设备信息 ──
    CHECK_CUDA(cudaSetDevice(device));

    cudaDeviceProp prop;
    CHECK_CUDA(cudaGetDeviceProperties(&prop, device));
    printf("=====================================================\n");
    printf("  GPU FP64 峰值性能测试\n");
    printf("=====================================================\n");
    printf("  设备索引    : GPU %d\n", device);
    printf("  设备名称    : %s\n", prop.name);
    printf("  计算能力    : %d.%d\n", prop.major, prop.minor);
    printf("  SM 数量     : %d\n", prop.multiProcessorCount);
    printf("  显存大小    : %.1f GB\n",
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("  每线程迭代  : %d\n", iters);

    // 通过 occupancy API 获取每个 SM 上可同时驻留的 block 数
    int blocksPerSm = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocksPerSm,
        dp_fma_kernel,
        THREADS_PER_BLOCK,
        0  // no dynamic shared memory
    ));
    printf("  每 SM 最大  块: %d\n", blocksPerSm);

    int smCount     = prop.multiProcessorCount;
    int numBlocks    = smCount * blocksPerSm;
    int totalThreads = numBlocks * THREADS_PER_BLOCK;

    printf("  总线程数    : %d (blocks=%d, threads/block=%d)\n",
           totalThreads, numBlocks, THREADS_PER_BLOCK);
    printf("-----------------------------------------------------\n");

    // 分配输出数组（只为防止被优化掉）
    double *d_out = nullptr;
    CHECK_CUDA(cudaMalloc((void **)&d_out, sizeof(double) * totalThreads));

    // 预热一次，避免首次启动的额外开销影响结果
    dp_fma_kernel<<<numBlocks, THREADS_PER_BLOCK>>>(d_out, iters);
    CHECK_CUDA(cudaDeviceSynchronize());

    // 使用 CUDA events 计时
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    CHECK_CUDA(cudaEventRecord(start, 0));
    dp_fma_kernel<<<numBlocks, THREADS_PER_BLOCK>>>(d_out, iters);
    CHECK_CUDA(cudaEventRecord(stop, 0));
    CHECK_CUDA(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&ms, start, stop));

    // 每次循环: 4 个 FMA，每个 FMA = 2 FLOPs(1 multiply + 1 add)
    const int fmaPerIter = 4;
    double flopsPerThread = (double)iters * fmaPerIter * 2.0;
    double totalFlops     = flopsPerThread * (double)totalThreads;

    double seconds = ms / 1000.0;
    double gflops  = totalFlops / seconds / 1.0e9;
    double tflops  = gflops / 1000.0;

    printf("  耗时        : %.3f ms\n", ms);
    printf("  总 FLOPs    : %.3e\n", totalFlops);
    printf("  FP64 性能   : %.2f GFLOPS  (%.3f TFLOPS)\n", gflops, tflops);
    printf("=====================================================\n");

    // 清理资源
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));
    CHECK_CUDA(cudaFree(d_out));

    CHECK_CUDA(cudaDeviceReset());
    return 0;
}
