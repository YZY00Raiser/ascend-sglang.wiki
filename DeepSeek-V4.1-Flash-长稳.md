## 服务

```bash
#!/bin/bash
# RP4 1P1D MegaMoE 变体: 67=Prefill, 66=Decode
# 优化版 v2: chunk 32768(每rank 4096) + DSPARK gamma5 + overlap plan stream + D 侧 multi-stream
#   - target: prefill=alltoallv, decode=fused_op (arch22 fused prefill 容量<=4096, 128k 场景先只开 decode)
#   - DSPARK draft 几何(128e/topk3)与 target(384e/topk6)不同, 不能共享对称 buffer,
#     draft 强制非融合: prefill=alltoallv, decode=low_latency
# 其余参数与 serve_pd.sh 保持一致以便对比

# ===== Cleanup =====
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING

pkill -9 python  2>/dev/null || true
pkill -9 sglang 2>/dev/null || true

# ===== Environment =====
echo performance | tee /sys/devices/system/cpu/cpufreq/policy*/scaling_governor 2>/dev/null || true
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

#export PYTHONPATH=$HOME/repos/sglang-ascend/python:$PYTHONPATH

export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1

export FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_DEFAULT_THINKING=1
export SGLANG_DSV4_REASONING_EFFORT=max
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
# PR Ascend/sglang#1589: DSV4.1 A3 page8 indexer + fused GMM1
# PR1589 off (memory pressure): export SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
# page8 ACLNN op not in PR1172 wheel; keep off until kernel ships it
# PR1589 off (memory pressure): export SGLANG_OPT_DSV41_A3_PAGE8_INDEXER=0
# PR1589 off (memory pressure): export SGLANG_OPT_DSV41_A3_PAGED_VERIFY_INDEXER=0
# PR1589 off (memory pressure): export SGLANG_OPT_DSV41_A3_PAGED_EXTEND_INDEXER=0
# PR1589 off (memory pressure): export SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=16
export TRANSFORMERS_VERBOSITY=error

unset HCCL_IF_IP 2>/dev/null || true
unset HCCL_SOCKET_FAMILY 2>/dev/null || true
unset RANK_TABLE_FILE 2>/dev/null || true

export MODEL_PATH=/home/weights/DeepSeek-V4.1-Flash-1017-w4a8
SERVED_MODEL_NAME=dsv4

P_IPS=(
  "61.47.19.75"
)
P_IFS=(
  "enp196s0f0"
)
D_IPS=(
  "61.47.19.76"
)
D_IFS=(
  "enp196s0f0"
)
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MOONCAKE_PACKAGE_DIR="$(python3 -c 'import pathlib,mooncake; print(pathlib.Path(mooncake.__file__).parent)' | tail -1)"
MEMFABRIC_PACKAGE_DIR="$(python3 -c 'import pathlib,memfabric_hybrid; print(pathlib.Path(memfabric_hybrid.__file__).parent)' | tail -1)"
export LD_LIBRARY_PATH="$MEMFABRIC_PACKAGE_DIR/lib:$MOONCAKE_PACKAGE_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MF_PROTOCOL=device_sdma
export MC_USE_TENT=1
export MC_TENT_CONF="$ROOT/memfabric_tent.json"
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=true
#export ASCEND_MF_STORE_URL="tcp://61.47.19.67:31001"

NUM_NPUS_PER_NODE=16
P_NNODES=${#P_IPS[@]}
D_NNODES=${#D_IPS[@]}
P_TP_SIZE=$(( P_NNODES * NUM_NPUS_PER_NODE ))
D_TP_SIZE=$(( D_NNODES * NUM_NPUS_PER_NODE ))
P_DP_SIZE=8
D_DP_SIZE=8

P_MASTER="${P_IPS[0]}"
D_MASTER="${D_IPS[0]}"
P_DIST_INIT="${P_MASTER}:5567"
D_DIST_INIT="${D_MASTER}:5569"

LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')
export SGLANG_DSPARK_NVLINK_VOCAB_GATHER=0

# ===== Launch Prefill (67) ====================================
for i in "${!P_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${P_IPS[$i]}" || "$LOCAL_HOST2" == "${P_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${P_IFS[$i]}"
    export GLOO_SOCKET_IFNAME="${P_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=384
    export SGLANG_ENABLE_WAR_BARRIER=1
    export SGLANG_FORCE_COARSE_WAR_BARRIER=1
    export SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES=64

    if ! ss -tln | grep -q ':50193 '; then
      nohup mooncake_master --rpc_port 50193 --metrics_port 19193 \
        > "$HOME/log/mooncake_master_pd.log" 2>&1 &
      sleep 2
    fi

    echo "========================================"
    echo "Launching DSV4.1-w4a8 Prefill (MegaMoE) node ${i}"
    echo "========================================"

    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --page-size 128 \
      --host 0.0.0.0 \
      --port 30000 \
      --nnodes ${P_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${P_DIST_INIT} \
      --tp-size 16 \
      --attn-dp-size 8 \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode prefill \
      --disaggregation-transfer-backend mooncake \
      --disaggregation-bootstrap-port 8998 \
      --trust-remote-code \
      --attention-backend dsv4 \
      --tokenizer-worker-num 16 \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 16 \
      --mem-fraction-static 0.85 \
      --kv-cache-dtype auto \
      --max-prefill-tokens 131072 \
      --chunked-prefill-size 32768 \
      --moe-a2a-backend ascend_ops \
      --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op","fused_op_max_tokens_per_rank":64}' \
      --disable-prefill-cuda-graph \
      --enable-metrics \
      --language-model-only \
      --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"], "quantization_config": null}' \
      --speculative-algorithm DSPARK \
      --speculative-draft-model-path "${MODEL_PATH}" \
      --speculative-draft-model-quantization modelslim \
      --speculative-dspark-block-size 5 \
      --speculative-num-draft-tokens 6 \
      --speculative-moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}' \
      --enable-hierarchical-cache \
      --hicache-ratio 2 \
      --hicache-io-backend kernel_ascend \
      --hicache-mem-layout page_first \
      --hicache-write-policy write_through \
      --hicache-storage-prefetch-policy wait_complete \
      --hicache-storage-backend mooncake \
      --hicache-storage-backend-extra-config '{"master_server_address":"127.0.0.1:50193","master_metrics_port":19193,"metadata_server":"P2PHANDSHAKE","protocol":"ascend","global_segment_size":"8gb","local_hostname":"127.0.0.1","extra_backend_tag":"dsv41-rp4-pd"}' \
      --reasoning-parser deepseek-v41 \
    --tool-call-parser deepseekv41 \
    --watchdog-timeout 9000 \
    --allow-auto-truncate \
    2>&1 | tee sglang_server_prefil_2_$(date +%Y%m%d_%H%M%S).log
    exit 1
  fi
done

# ===== Launch Decode (66) =====================================
for i in "${!D_IPS[@]}"; do
  if [[ "$LOCAL_HOST1" == "${D_IPS[$i]}" || "$LOCAL_HOST2" == "${D_IPS[$i]}" ]]; then
    export HCCL_SOCKET_IFNAME="${D_IFS[$i]}"
    export GLOO_SOCKET_IFNAME="${D_IFS[$i]}"
    export DEEPEP_HCCL_BUFFSIZE=256
    export SGLANG_NPU_USE_MULTI_STREAM=1

    echo "========================================"
    echo "Launching DSV4.1-w4a8 Decode (MegaMoE) node ${i}"
    echo "========================================"

    python3 -m sglang.launch_server \
      --model-path ${MODEL_PATH} \
      --served-model-name "${SERVED_MODEL_NAME}" \
      --host 0.0.0.0 \
      --port 30000 \
      --nnodes ${D_NNODES} \
      --node-rank ${i} \
      --dist-init-addr ${D_DIST_INIT} \
      --tp-size 16 \
      --attn-dp-size 8 \
      --enable-dp-lm-head \
      --load-balance-method round_robin \
      --disaggregation-mode decode \
      --disaggregation-transfer-backend mooncake \
      --trust-remote-code \
      --attention-backend dsv4 \
      --device npu \
      --watchdog-timeout 9000 \
      --max-running-requests 32 \
      --mem-fraction-static 0.83 \
      --moe-a2a-backend ascend_ops \
      --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op","fused_op_max_tokens_per_rank":64}' \
      --cuda-graph-bs-decode 1 2 4 8 10 12 \
      --tokenizer-worker-num 8 \
      --enable-metrics \
      --language-model-only \
      --json-model-override-args '{"architectures": ["DeepseekV4ForCausalLM"], "quantization_config": null}' \
      --speculative-algorithm DSPARK \
      --speculative-draft-model-path "${MODEL_PATH}" \
      --speculative-draft-model-quantization modelslim \
      --speculative-dspark-block-size 5 \
      --speculative-num-draft-tokens 6 \
      --speculative-moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}' \
    --reasoning-parser deepseek-v41 \
    --tool-call-parser deepseekv41 \
    --watchdog-timeout 9000 \
    --allow-auto-truncate \
    2>&1 | tee sglang_server_decode_2_$(date +%Y%m%d_%H%M%S).log
    exit 1
  fi
done

echo "ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not found in P_IPS=[${P_IPS[*]}] or D_IPS=[${D_IPS[*]}]"
exit 1
```

```bash
# 取消代理设置
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
unset ALL_PROXY all_proxy
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

sgl-router \
--model-id dsv4 \
--no-tokenizer \
--worker-urls http://80.5.17.37:30000 http://80.5.17.39:30000 \
--host 127.0.0.1 \
--port 6688 \
--request-timeout-secs 7200 \
--stale-request-timeout-secs 7200 \
2>&1 | tee sglang_server_roter_$(date +%Y%m%d_%H%M%S).log
```

```json
{
  "metadata_type": "p2p",
  "rpc_server_hostname": "80.5.17.37",
  "rpc_server_port": 0,
  "log_level": "info",
  "transports": {
    "memfabric": {
      "enable": true
    },
    "ascend_direct": {
      "enable": false
    },
    "rdma": {
      "enable": false
    },
    "tcp": {
      "enable": false
    },
    "shm": {
      "enable": false
    },
    "gds": {
      "enable": false
    },
    "hp_tcp": {
      "enable": false
    },
    "fabric": {
      "enable": false
    },
    "mnnvl": {
      "enable": false
    },
    "nvlink": {
      "enable": false
    }
  },
  "policy": [
    {
      "name": "default_memory",
      "segment_type": "memory",
      "transports": [
        "memfabric"
      ]
    }
  ]
}
```

## L3

```bash
mooncake_master \
--rpc_address=0.0.0.0 \
--rpc_port=50193 \
--metrics_host=127.0.0.1 \
--metrics_port=19193 \
--eviction_high_watermark_ratio=0.95
```

## 压测

```bash
#!/usr/bin/env bash

# 取消代理设置
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy
unset ALL_PROXY all_proxy
export NO_PROXY=127.0.0.1,localhost
export no_proxy=127.0.0.1,localhost

# 模型路径配置（根据需要选择）
# MODEL_PATH=/home/weights/DeepseekV4-Flash-0731-W4A8
MODEL_PATH=/home/weights/DeepSeek-V4.1-Flash-1017-w4a8

# 日志文件路径（文件名带启动时间戳）
LOG_FILE="./gpqa_run_$(date '+%Y%m%d_%H%M%S').log"

# 无限循环执行
loop_count=0
while true; do
    loop_count=$((loop_count + 1))
    timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    echo "========== [${timestamp}] 开始第 ${loop_count} 次 GPQA+Bench 评测 ==========" | tee -a "${LOG_FILE}"

    # 执行评测命令，输出同时追加到日志文件
    # 随机参数
    # --gsp-num-groups: 3 ~ 10
    GSP_NUM_GROUPS=$(( 3 + RANDOM % (10 - 3 + 1) ))
    # --gsp-prompts-per-group: 20 ~ 40
    GSP_PROMPTS_PER_GROUP=$(( 20 + RANDOM % (40 - 20 + 1) ))
    # --gsp-system-prompt-len: 28800 ~ 43200
    GSP_SYS_PROMPT_LEN=$(( 28800 + RANDOM % (43200 - 28800 + 1) ))
    # --max-concurrency: 20 ~ 40
    MAX_CONCURRENCY=$(( 20 + RANDOM % (40 - 20 + 1) ))

    echo "本轮随机参数:"
    echo "  gsp-num-groups=${GSP_NUM_GROUPS}"
    echo "  gsp-prompts-per-group=${GSP_PROMPTS_PER_GROUP}"
    echo "  gsp-system-prompt-len=${GSP_SYS_PROMPT_LEN}"
    echo "  max-concurrency=${MAX_CONCURRENCY}"
    echo "====================================="

    python3 -m sglang.benchmark.serving \
        --host 127.0.0.1 \
        --port 6688 \
        --backend sglang \
        --dataset-name generated-shared-prefix \
        --gsp-num-groups "${GSP_NUM_GROUPS}" \
        --gsp-prompts-per-group "${GSP_PROMPTS_PER_GROUP}" \
        --gsp-system-prompt-len "${GSP_SYS_PROMPT_LEN}" \
        --gsp-question-len 3200 \
        --gsp-output-len 1024 \
        --max-concurrency "${MAX_CONCURRENCY}" \
        --random-range-ratio 1 \
        --seed 100 \
        --model "$MODEL_PATH" \
        --tokenizer "$MODEL_PATH" \
        --warmup-requests 16 \
        --cache-report \
        --dataset-path /home/y/dataset/ShareGPT_V3_unfiltered_cleaned_split.json \
        2>&1 | while IFS= read -r line; do
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${line}" | tee -a "${LOG_FILE}"
        done

    python3 -m sglang.benchmark.serving \
        --host 127.0.0.1 \
        --port 6688 \
        --backend sglang \
        --dataset-name generated-shared-prefix \
        --gsp-num-groups 1 \
        --gsp-prompts-per-group 64 \
        --gsp-system-prompt-len 117965 \
        --gsp-question-len 13107 \
        --gsp-output-len 1024 \
        --max-concurrency 8 \
        --random-range-ratio 1 \
        --seed 1 \
        --model "$MODEL_PATH" \
        --tokenizer "$MODEL_PATH" \
        --warmup-requests 16 \
        --max-concurrency 16 \
        --cache-report \
        --dataset-path /home/y/dataset/ShareGPT_V3_unfiltered_cleaned_split.json \
        --extra-request-body '{"top_p": 0.9}' \
        2>&1 | while IFS= read -r line; do
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${line}" | tee -a "${LOG_FILE}"
        done

    evalscope eval \
        --model ${MODEL_PATH} \
        --api-url http://0.0.0.0:6688/v1 \
        --api-key EMPTY \
        --eval-type openai_api \
        --generation-config '{"max_tokens":120000,"top_p":1,"temperature":1,"timeout":6000,"stream":true,"extra_body":{"chat_template_kwargs":{"thinking":true}}}' \
        --datasets gpqa_diamond \
        --dataset-args '{"gpqa_diamond":{"local_path":"/home/y/dataset/gpqa","subset_list":["gpqa_diamond"]}}' \
        --eval-batch-size 16 \
        --ignore-errors \
        --work-dir ./gpqa/ \
        2>&1 | while IFS= read -r line; do
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] ${line}" | tee -a "${LOG_FILE}"
        done

    # 检查命令退出状态
    exit_code=${PIPESTATUS[0]}
    timestamp=$(date '+%Y-%m-%d %H:%M:%S')
    if [ ${exit_code} -ne 0 ]; then
        echo "!!! [${timestamp}] 第 ${loop_count} 次评测失败，退出码: ${exit_code} !!!" | tee -a "${LOG_FILE}"
    else
        echo "========== [${timestamp}] 第 ${loop_count} 次评测完成 ==========" | tee -a "${LOG_FILE}"
    fi

    # 可选：在每次循环之间添加短暂延迟，避免资源竞争
    # sleep 5

    echo "" >> "${LOG_FILE}"
done
```
