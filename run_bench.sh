#!/usr/bin/env bash
set -euo pipefail

# ============================================================
#  FP64 峰值性能一键测试脚本
#  用法: ./run_bench.sh --gpu <GPU型号关键字> [--iters N] [--list] [-h]
# ============================================================

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC="${SCRIPT_DIR}/dp_peak_a800.cu"
BIN="${SCRIPT_DIR}/dp_peak_fp64_bench"

# ── 默认值 ──
GPU_FILTER=""
ITERS=""
DO_LIST=0

usage() {
    cat <<EOF
用法: $0 [选项]

选项:
  --gpu <关键字>   根据 GPU 名称关键字自动匹配设备并测试 (必需)
  --iters <N>      每个线程的 FMA 循环迭代次数 (默认自动)
  --list           列出所有可用 GPU 及其计算能力
  -h, --help       显示此帮助信息

示例:
  $0 --gpu A800                  # 测试名称包含 "A800" 的 GPU
  $0 --gpu NVIDIA --list         # 先列出所有 GPU
  $0 --gpu A100 --iters 500000   # 自定义迭代次数
EOF
    exit 0
}

# ── 解析参数 ──
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu)
            if [[ -z "${2:-}" ]]; then
                echo "错误: --gpu 需要参数" >&2
                exit 1
            fi
            GPU_FILTER="$2"
            shift 2
            ;;
        --iters)
            if [[ -z "${2:-}" ]]; then
                echo "错误: --iters 需要参数" >&2
                exit 1
            fi
            ITERS="$2"
            shift 2
            ;;
        --list)
            DO_LIST=1
            shift
            ;;
        -h|--help)
            usage
            ;;
        *)
            echo "未知选项: $1" >&2
            usage
            ;;
    esac
done

# ── 检查依赖 ──
if ! command -v nvidia-smi &>/dev/null; then
    echo "错误: 未找到 nvidia-smi，请确保已安装 NVIDIA 驱动" >&2
    exit 1
fi

if ! command -v nvcc &>/dev/null; then
    echo "错误: 未找到 nvcc，请确保已安装 CUDA Toolkit" >&2
    exit 1
fi

echo "[*] nvcc 路径: $(which nvcc)"
echo "[*] nvidia-smi 路径: $(which nvidia-smi)"
echo ""

# ── 获取 GPU 列表 ──
GPU_NAMES=()
GPU_CCS=()
while IFS=, read -r name cc; do
    GPU_NAMES+=("$name")
    GPU_CCS+=("$cc")
done < <(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader 2>/dev/null)

if [[ ${#GPU_NAMES[@]} -eq 0 ]]; then
    echo "错误: 未检测到任何 NVIDIA GPU" >&2
    exit 1
fi

# ── 列出 GPU ──
list_gpus() {
    echo "检测到 ${#GPU_NAMES[@]} 个 GPU:"
    echo ""
    for i in "${!GPU_NAMES[@]}"; do
        local cc="${GPU_CCS[$i]}"
        local major="${cc%.*}"
        local minor="${cc#*.}"
        printf "  [%d] %-40s CC=%s  ->  -arch=sm_%d%d\n" \
               "$i" "${GPU_NAMES[$i]}" "$cc" "$major" "$minor"
    done
}

if [[ $DO_LIST -eq 1 ]]; then
    list_gpus
    [[ -z "$GPU_FILTER" ]] && exit 0
fi

# ── 匹配 GPU ──
if [[ -z "$GPU_FILTER" ]]; then
    echo "错误: 请使用 --gpu 指定要测试的 GPU 型号关键字" >&2
    echo ""
    list_gpus
    echo ""
    echo "示例: $0 --gpu A800"
    exit 1
fi

TARGET_IDX=-1
for i in "${!GPU_NAMES[@]}"; do
    if [[ "${GPU_NAMES[$i]}" == *"${GPU_FILTER}"* ]]; then
        TARGET_IDX=$i
        break
    fi
done

if [[ $TARGET_IDX -lt 0 ]]; then
    echo "错误: 未找到名称包含 '${GPU_FILTER}' 的 GPU" >&2
    echo ""
    list_gpus
    exit 1
fi

TARGET_CC="${GPU_CCS[$TARGET_IDX]}"
TARGET_NAME="${GPU_NAMES[$TARGET_IDX]}"
MAJOR="${TARGET_CC%.*}"
MINOR="${TARGET_CC#*.}"
ARCH="sm_${MAJOR}${MINOR}"

echo "====================================================="
echo "  匹配到 GPU:"
echo "    索引       : $TARGET_IDX"
echo "    名称       : $TARGET_NAME"
echo "    计算能力   : $TARGET_CC"
echo "    编译 arch  : $ARCH"
echo "====================================================="
echo ""

# ── 编译 ──
echo "[*] 编译 ${SRC} ..."
nvcc -O3 -arch="$ARCH" -o "$BIN" "$SRC"
echo "[*] 编译完成 -> ${BIN}"
echo ""

# ── 运行 ──
CMD=("$BIN" "--device" "$TARGET_IDX")
if [[ -n "$ITERS" ]]; then
    CMD+=("--iters" "$ITERS")
fi

echo "[*] 运行: ${CMD[*]}"
echo ""
"${CMD[@]}"

# 清理编译产物 (可选)
# rm -f "$BIN"
