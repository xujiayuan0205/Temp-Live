#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# 对比实验多环境调度：按 model_key 选择 conda 环境并依次运行，结果追加到同一 CSV。
# 用法：
#   ./run_comparison_all_envs.sh [--output_csv path] [--data_path path] [--gpu N] [--seed N]
#   # 仅跑某几个模型：
#   ./run_comparison_all_envs.sh --models graph_omvd_v2 lstm_gru xgboost_lightgbm
#   # 环境在别的 conda 下时（如 miniconda3）：
#   CONDA_ROOT=$HOME/miniconda3 ./run_comparison_all_envs.sh ...
# ---------------------------------------------------------------------------
set -e
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"

# 若设置了 CONDA_ROOT，用该 conda 的 bin/conda 跑子环境（避免当前 base 在 ENTER 时找不到 env_xxx）
CONDA_EXE="${CONDA_ROOT:+$CONDA_ROOT/bin/conda}"
CONDA_EXE="${CONDA_EXE:-conda}"

OUTPUT_CSV=""
DATA_PATH=""
GPU=0
SEED=42
EXTRA_ARGS=()
MODELS_FILTER=()

while [[ $# -gt 0 ]]; do
    case $1 in
        --output_csv)   OUTPUT_CSV="$2"; shift 2 ;;
        --data_path)   DATA_PATH="$2";  shift 2 ;;
        --gpu)         GPU="$2";        shift 2 ;;
        --seed)        SEED="$2";       shift 2 ;;
        --models)      shift; while [[ $# -gt 0 ]] && [[ ! "$1" =~ ^-- ]]; do MODELS_FILTER+=("$1"); shift; done ;;
        *)             EXTRA_ARGS+=("$1"); shift ;;
    esac
done

# 默认输出路径（与 run_comparison_experiments 的 RESULTS_PATH 一致，若 config 可读则用，否则用当前目录）
if [[ -z "$OUTPUT_CSV" ]]; then
    OUTPUT_CSV="${PROJECT_ROOT}/results/comparison_results_merged_$(date +%Y%m%d_%H%M%S).csv"
fi
mkdir -p "$(dirname "$OUTPUT_CSV")"

# 确保 nohup 重定向时日志立即写入（无缓冲）
export PYTHONUNBUFFERED=1

# model_key -> conda env
run_one() {
    local env="$1"
    local model="$2"
    if [[ ${#MODELS_FILTER[@]} -gt 0 ]]; then
        local found=0
        for m in "${MODELS_FILTER[@]}"; do [[ "$m" == "$model" ]] && found=1; done
        [[ $found -eq 0 ]] && return 0
    fi
    echo "=========================================="
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [env=$env] 开始训练模型: $model"
    echo "=========================================="
    local cmd=(python -u codes/run_comparison_experiments.py --output_csv "$OUTPUT_CSV" --append --gpu "$GPU" --seed "$SEED" --models "$model")
    [[ -n "$DATA_PATH" ]] && cmd+=(--data_path "$DATA_PATH")
    [[ ${#EXTRA_ARGS[@]} -gt 0 ]] && cmd+=("${EXTRA_ARGS[@]}")
    "$CONDA_EXE" run -n "$env" "${cmd[@]}" || true
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [env=$env] 模型 $model 结束"
    echo ""
}

# 按你提供的环境分组执行（主模型用 env_torch111）
run_one "env_torch111"     "graph_omvd_v2"

run_one "env_modern_ml"    "xgboost_lightgbm"
run_one "env_modern_ml"    "arima_sarima"
run_one "env_modern_ml"    "prophet"

run_one "env_torch111"     "lstm_gru"
run_one "env_torch111"     "tcn"
run_one "env_torch111"     "vanilla_transformer"
run_one "env_torch111"     "patchtst_backbone"
run_one "env_torch111"     "fedformer_timesnet"
run_one "env_torch111"     "dlinear_nonstationary"

run_one "env_informer_legacy" "informer_autoformer"

# MTGNN、Graph Attention LSTM 改用 env_torch111（与 lstm_gru/tcn 等一致），避免 env_mtgnn_legacy 下 PyTorch 导入失败（iJIT_NotifyEvent）
run_one "env_torch111" "mtgnn"
run_one "env_torch111" "graph_attention_lstm"

echo ""
echo "=========================================="
echo "[$(date '+%Y-%m-%d %H:%M:%S')] 全部完成，结果汇总: $OUTPUT_CSV"
echo "=========================================="
