# DP Peak FP64 — 任意 NVIDIA GPU 双精度浮点峰值性能测试

## 简介

本项目用于在 **任意 NVIDIA GPU** 上测试 **双精度浮点（FP64）** 的峰值计算性能（GFLOPS/TFLOPS）。程序通过运行一个寄存器密集型的 FMA（Fused Multiply-Add）内核，最大化每个 SM 的计算吞吐量，从而逼近理论峰值。

支持一键脚本 `run_bench.sh`，只需传入 GPU 型号关键字（如 `--gpu A800`），自动完成 GPU 匹配 → 架构检测 → 编译 → 运行全流程。

## 原理

- 使用 `fma(a, b, c)` 指令（一次乘加融合操作 = 2 FLOPs）。
- 每个线程在寄存器中同时运行 4 个 FMA 流水线，增加指令级并行（ILP），减少流水线停顿。
- 通过 `cudaOccupancyMaxActiveBlocksPerMultiprocessor` API 自动获取最优的 Block/SM 驻留数，确保满 Occupancy。
- 使用 CUDA Events 进行高精度计时，排除主机端开销。

## 文件结构

```
├── dp_peak_a800.cu    # CUDA 源码（通用，支持任意 GPU）
├── run_bench.sh       # 一键测试脚本
└── README.md          # 本说明文档
```

## 方式一：一键脚本（推荐）

### 基本用法

```bash
# 测试名称包含 "A800" 的 GPU（全自动：匹配→编译→运行）
./run_bench.sh --gpu A800

# 测试 A100
./run_bench.sh --gpu A100

# 测试 H100
./run_bench.sh --gpu H100

# 自定义迭代次数
./run_bench.sh --gpu A800 --iters 500000

# 列出所有可用 GPU
./run_bench.sh --list

# 列出 GPU 并测试指定型号
./run_bench.sh --gpu NVIDIA --list
```

### 脚本参数

| 参数 | 说明 |
|------|------|
| `--gpu <关键字>` | **必需**。GPU 名称关键字，支持部分匹配（如 `A800` 匹配 `NVIDIA A800 80GB PCIe`） |
| `--iters <N>` | 可选。每线程迭代次数，默认 1,048,576 |
| `--list` | 列出所有可用 GPU 及计算能力 |
| `-h, --help` | 显示帮助信息 |

### 脚本工作流程

```mermaid
flowchart LR
    A[./run_bench.sh --gpu A800] --> B[nvidia-smi 获取 GPU 列表]
    B --> C[按关键字匹配 GPU]
    C --> D[读取 compute_cap]
    D --> E[nvcc -arch=sm_80 自动编译]
    E --> F[运行测试]
    F --> G[输出 GFLOPS / TFLOPS]
```

## 方式二：手动编译运行

### 列出可用 GPU

```bash
./dp_peak_fp64_bench --list
```

### 编译

```bash
# 根据目标 GPU 的计算能力替换 sm_xx
nvcc -O3 -arch=sm_80 -o dp_peak_fp64_bench dp_peak_a800.cu
```

常见架构对应：

| GPU 系列 | 代表型号 | `-arch` 参数 |
|----------|----------|-------------|
| Volta | V100 | `sm_70` |
| Turing | T4, RTX 2080 Ti | `sm_75` |
| Ampere | A100, A800, A40, RTX 3090 | `sm_80` / `sm_86` |
| Ada Lovelace | L40S, RTX 4090 | `sm_89` |
| Hopper | H100, H800 | `sm_90` |
| Blackwell | B100, B200 | `sm_100` |

> **提示**：如果不确定 `-arch`，先用 `nvidia-smi --query-gpu=compute_cap --format=csv,noheader` 获取计算能力，例如 `8.0` 对应 `sm_80`。

### 运行

```bash
# 测试 GPU 0
./dp_peak_fp64_bench

# 测试指定 GPU 索引
./dp_peak_fp64_bench --device 1

# 自定义迭代次数
./dp_peak_fp64_bench --device 0 --iters 2000000

# 列出所有 GPU
./dp_peak_fp64_bench --list

# 查看帮助
./dp_peak_fp64_bench --help
```

### 可执行文件参数

| 参数 | 说明 |
|------|------|
| `-d, --device <n>` | GPU 设备索引，默认 0 |
| `-n, --iters <n>` | 每线程迭代次数，默认 1,048,576 |
| `-l, --list` | 列出所有可用 CUDA 设备 |
| `-h, --help` | 显示帮助信息 |

### 示例输出

```
=====================================================
  GPU FP64 峰值性能测试
=====================================================
  设备索引    : GPU 0
  设备名称    : NVIDIA A800 80GB PCIe
  计算能力    : 8.0
  SM 数量     : 108
  显存大小    : 80.0 GB
  每线程迭代  : 1048576
  每 SM 最大块 : 4
  总线程数    : 110592 (blocks=432, threads/block=256)
-----------------------------------------------------
  耗时        : 12.345 ms
  总 FLOPs    : 9.266e+14
  FP64 性能   : 75056.23 GFLOPS  (75.056 TFLOPS)
=====================================================
```

## 计算公式

每线程计算量：
$$\text{FLOPs/thread} = \text{iters} \times 4_{\text{(FMA/iter)}} \times 2_{\text{(1 multiply + 1 add)}}$$

总 GFLOPS：
$$\text{GFLOPS} = \frac{\text{FLOPs/thread} \times \text{TotalThreads}}{\text{ElapsedSeconds} \times 10^9}$$

## 参数调优

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `THREADS_PER_BLOCK` | 256 | 内核线程块大小，可按需改为 128/512/1024 |
| `iters` | $2^{20}$ | 迭代次数越大，计时越稳定 |
| `#pragma unroll` | 128 | 循环展开因子 |

## 依赖

- NVIDIA GPU（任意计算能力版本）
- NVIDIA 驱动 + `nvidia-smi`
- CUDA Toolkit 11.0+
- NVCC 编译器
- Bash（一键脚本需要）
