## 服务

```bash
#!/usr/bin/env bash
set -eo pipefail
# 集群地址在脚本内指定，按实际环境修改；prefill/decode 各自的通信网卡独立设置
P_HOST=192.0.2.10
D_HOST=192.0.2.11
P_NET_IF=eth0
D_NET_IF=eth0
# MODEL_PATH/HOST/PORT 可用环境变量覆盖；P_PORT/D_PORT 在此显式设置
MODEL_PATH=${MODEL_PATH:-/weights}
P_PORT=${PORT:-32151}
D_PORT=${PORT:-32152}
# 用法：bash serve.sh（无参数），根据本机 IP 自动判断 prefill/decode；Router 见 router.sh
if [[ $# -gt 0 ]];then
 echo "用法：bash serve.sh（无参数；Router 请用 router.sh）" >&2
 exit 2
fi
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY ASCEND_LAUNCH_BLOCKING HCCL_HOST_SOCKET_PORT_RANGE HCCL_DETERMINISTIC
# 扫描本机全部 IPv4 地址，命中 P_HOST 为 prefill、命中 D_HOST 为 decode，并选用对应网卡
local_ip=$(ip -4 -o addr show 2>/dev/null | awk '{split($4,a,"/");print a[1]}' || true)
for a in $local_ip;do
 if [[ $a = "$P_HOST" ]];then
  role=prefill; NET_IF=$P_NET_IF; break
 elif [[ $a = "$D_HOST" ]];then
  role=decode; NET_IF=$D_NET_IF; break
 fi
done
if [[ -z ${role:-} ]];then
 echo "本机 IPv4 地址与 P_HOST=$P_HOST、D_HOST=$D_HOST 均不一致，无法判断角色" >&2
 exit 2
fi
echo "本机地址 $a → 角色 $role，通信网卡 $NET_IF"
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
lib=$(python3 -c 'import importlib.util,pathlib;print(pathlib.Path(importlib.util.find_spec("mooncake").origin).parent.parent)')
driver=/usr/local/Ascend/driver/lib64
export LD_LIBRARY_PATH=$lib/memfabric_hybrid/lib:$lib/mooncake:$driver/driver:$driver/common:$driver:$LD_LIBRARY_PATH
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME=$PWD/cache TRITON_CACHE_DIR=$PWD/cache/triton TORCH_EXTENSIONS_DIR=$PWD/cache/torch CANNBOTDSL_CACHE_DIR=$PWD/cache/cannbot
mkdir -p "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR" "$CANNBOTDSL_CACHE_DIR"
export HCCL_SOCKET_IFNAME=$NET_IF GLOO_SOCKET_IFNAME=$NET_IF
export HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=900 HCCL_OP_EXPANSION_MODE=AIV
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1 TASK_QUEUE_ENABLE=1 INF_NAN_MODE_FORCE_DISABLE=1 OMP_NUM_THREADS=2
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_NPU_USE_MULTI_STREAM=1
export SGLANG_DSV4_FP4_EXPERTS=True SGLANG_OPT_FUSE_WQA_WKV=1 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False SGLANG_OPT_DEEPGEMM_HC_PRENORM=False SGLANG_OPT_USE_TILELANG_MHC_POST=False SGLANG_OPT_FP8_WO_A_GEMM=False
export SGLANG_COMPRESSOR_PREFILL_USE_TRITON=1 SGLANG_COMPRESSOR_DECODE_USE_TRITON=1 SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS=0
export SGLANG_DEFAULT_THINKING=1 SGLANG_DSV4_REASONING_EFFORT=max SGLANG_DSV4_GRAPH_MAX_SEQ=131072
export SGLANG_DSPARK_USE_GREEDY_DRAFT=1 SGLANG_ENABLE_SPEC_V2=1 SGLANG_RAGGED_VERIFY_MODE=static SGLANG_DSPARK_FAST_KERNEL=0 FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_NPU_FUSE_MEGA_MOE_INPUTS=1 SGLANG_NPU_DIRECT_DSPARK_SPARSE=1 SGL_IDLE_COALESCE_MS=0
export ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE=1 MF_DEVICE_URMA_ENABLE_UBOE=1 MF_HYBM_USE_VMM_SEGMENT=1 MF_LOG_LEVEL=2
export MF_PROTOCOL=device_urma MF_TRANSFER_TIMEOUT=10000 MC_USE_TENT=1 MC_TENT_CONF=$PWD/memfabric_tent.json
if [[ $role = prefill ]];then
 ip=$P_HOST; tails=32; frac=0.86
 export HCCL_BUFFSIZE=128
 extra=(--port $P_PORT --disaggregation-bootstrap-port 32155 --max-running-requests 96 --max-total-tokens 327680
  --chunked-prefill-size 215040 --max-prefill-tokens 262144 --optimistic-prefill-attempts 1 --prefill-max-requests 2 --pp-max-micro-batch-size 4
  --engram-config '{"placement":"cpu","pool":{"store_url":"tcp://127.0.0.1:18626"}}'
  --enable-prefill-delayer --prefill-delayer-max-delay-passes 96 --disable-decode-cuda-graph
  --ep-num-redundant-experts 8 --eplb-rebalance-num-iterations 16 --expert-distribution-recorder-buffer-size 16 --expert-balancedness-report-mode server_log --eplb-min-rebalancing-utilization-threshold 0.89
  --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"low_latency"}')
elif [[ $role = decode ]];then
 ip=$D_HOST; tails=0; frac=0.91
 export SGLANG_NPU_DSV41_VERIFY_OVERLAP=1 SGLANG_NPU_DSV41_DP_FOLD_ACCEPT=1
 export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=288
 export HCCL_BUFFSIZE=400 SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1200
 extra=(--port $D_PORT --stream-interval 16 --max-running-requests 256 --max-total-tokens 4587520 --chunked-prefill-size -1
  --cuda-graph-bs-decode 1 2 4 8 12 16 20 24 28 32
  --ep-num-redundant-experts 16 --eplb-rebalance-num-iterations 2048 --expert-distribution-recorder-buffer-size 1000 --eplb-rebalance-layers-per-chunk 1
  --moe-ascend-ops-config '{"prefill":"alltoallv","decode":"fused_op","fused_op_max_tokens_per_rank":192}')
fi
export SGLANG_HOST_IP=$ip MOONCAKE_LOCAL_HOSTNAME=$ip
ulimit -c 0
exec python3 -m sglang.launch_server --model-path "$MODEL_PATH" --served-model-name dsv4 --host "${HOST:-$ip}" \
 --disaggregation-mode "$role" --disaggregation-transfer-backend mooncake --nccl-port 32157 \
 --tp-size 8 --attn-dp-size 8 --enable-dp-lm-head --tokenizer-worker-num 8 \
 --device npu --page-size 128 --trust-remote-code --attention-backend dsv4 --language-model-only \
 --load-balance-method round_robin --swa-prefix-tails "$tails" --context-length 135168 --mem-fraction-static "$frac" --kv-cache-dtype auto \
 --json-model-override-args '{"architectures":["DeepseekV4ForCausalLM"]}' --reasoning-parser deepseek-v4 \
 --ep-size 8 --moe-a2a-backend ascend_ops --enable-eplb --ep-dispatch-algorithm dynamic \
 --enable-metrics --enable-cache-report --disable-prefill-cuda-graph --enable-decoder-swa-bounded-replay \
 --speculative-algorithm DSPARK --speculative-moe-ascend-ops-config '{"decode":"low_latency"}' \
 --speculative-draft-attention-backend ascend --speculative-num-draft-tokens 6 --speculative-dspark-block-size 5 \
 --watchdog-timeout 1800 "${extra[@]}"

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
