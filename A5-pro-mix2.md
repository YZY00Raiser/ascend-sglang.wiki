```
#!/bin/bash

# ===== Cleanup =====
unset https_proxy http_proxy HTTPS_PROXY HTTP_PROXY ASCEND_LAUNCH_BLOCKING

pkill -9 python  2>/dev/null || true
pkill -9 sglang 2>/dev/null || true
pkill -9 VLLM   2>/dev/null || true

# ===== Environment =====
echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sysctl -w vm.swappiness=0
sysctl -w kernel.numa_balancing=0
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

#export PYTHONPATH=/mnt/share/r/sglang/python:$PYTHONPATH
#export PYTHONPATH=/mnt/share/w/sglang/python:$PYTHONPATH

export DEEPEP_HCCL_BUFFSIZE=2500
export HCCL_CONNECT_TIMEOUT=300
export HCCL_EXEC_TIMEOUT=68
export HCCL_OP_EXPANSION_MODE=AIV
export ACL_DEVICE_SYNC_TIMEOUT=60

# 内存碎片
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1

# skip gpu branch
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export FORCE_DRAFT_MODEL_NON_QUANT=1
export SGLANG_DSV4_FP4_EXPERTS=True
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=False
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_FP8_WO_A_GEMM=False

# [DEEPEP]
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=64

# [Prefill Delay]
export SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE=1
export SGLANG_PREFILL_DELAYER_MAX_DELAY_PASSES=200

# perfermance
export SGLANG_NPU_USE_MULTI_STREAM=1

#dspark
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_FAST_KERNEL=0
export SGLANG_DSPARK_A5_EXTRA_OPS_SO=/usr/local/Ascend/extra-ops/vllm_ascend_C.cpython-312-aarch64-linux-gnu.so
export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/extra-ops/vendors/custom_transformer/:$ASCEND_CUSTOM_OPP_PATH
export LD_LIBRARY_PATH=/usr/local/Ascend/extra-ops/vendors/custom_transformer/op_api/lib:$LD_LIBRARY_PATH

# [MTP]
export SGLANG_ENABLE_SPEC_V2=1
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1

export TRANSFORMERS_VERBOSITY=error

unset HCCL_IF_IP 2>/dev/null || true
unset HCCL_SOCKET_FAMILY 2>/dev/null || true
unset RANK_TABLE_FILE 2>/dev/null || true

# 设置基础收集路径
export COLLECT_LOGS_PATH=/mnt/share/y/A5-pro-mix-2/plog

# 创建带时间戳的子目录
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
export LOG_PATH="$COLLECT_LOGS_PATH/$TIMESTAMP"
mkdir -p "$LOG_PATH"

# Plog相关配置
export ASCEND_SLOG_PRINT_TO_STDOUT=0  # 1/0 Plog是否打屏（推荐为0）
export ASCEND_GLOBAL_LOG_LEVEL=3  # 日志等级 0: debug 1: info 2: warning 3: error
export ASCEND_PROCESS_LOG_PATH="$LOG_PATH"  # 设置Plog存储路径
# ===== Model Config =====
# MODEL_PATH=/mnt/share/DeepSeek-V4-Flash-0731
MODEL_PATH=/mnt/share/weights/DeepSeek-V4-Pro
SERVED_MODEL_NAME=dsv4
SERVER_PORT=6699

# ===== Cluster Config ===========================================
export HCCL_HOST_SOCKET_PORT_RANGE=auto
export GLOO_SOCKET_IFNAME=data0.173

# 每台机器: IP + HCCL 网卡名 (一一对应)
NODE_IPS=(
  "141.61.94.99"
  "141.61.94.111"
)

HCCL_IFS=(
  "enp35s0f2"
  "enp35s0f2"
)

NUM_NPUS_PER_NODE=8          # 每机 NPU 数
# ================================================================

MASTER_ADDR=""${NODE_IPS[0]}""
MASTER_PORT=""5567""
DIST_INIT_ADDR=""${MASTER_ADDR}:${MASTER_PORT}""

NNODES=${#NODE_IPS[@]}
TP_SIZE=$(( NNODES * NUM_NPUS_PER_NODE ))
DP_SIZE=$(( NNODES * NUM_NPUS_PER_NODE ))                    # DP 并行度
DP_SIZE=8
# ===== Auto-detect node rank by matching local IPs =============
LOCAL_HOST1=$(hostname -I | awk '{print $1}')
LOCAL_HOST2=$(hostname -I | awk '{print $2}')

NODE_RANK=""""
for i in ""${!NODE_IPS[@]}""; do
  if [[ ""$LOCAL_HOST1"" == ""${NODE_IPS[$i]}"" || ""$LOCAL_HOST2"" == ""${NODE_IPS[$i]}"" ]]; then
    NODE_RANK=""$i""
    SERVER_HOST=""${NODE_IPS[$i]}""
    export HCCL_SOCKET_IFNAME=""${HCCL_IFS[$i]}""
    break
  fi
done

if [[ -z ""${NODE_RANK}"" ]]; then
  echo ""ERROR: local IPs [${LOCAL_HOST1} ${LOCAL_HOST2}] not found in NODE_IPS=[${NODE_IPS[*]}]""
  exit 1
fi

echo ""========================================""
echo ""Launching GLM5.2 ${NNODES} Nodes""
echo ""node-rank       : ${NODE_RANK}""
echo ""local IPs       : ${LOCAL_HOST1} ${LOCAL_HOST2}""
echo ""dist-init-addr  : ${DIST_INIT_ADDR}""
echo ""nnodes          : ${NNODES}""
echo ""tp-size         : ${TP_SIZE}""
echo ""dp-size         : ${DP_SIZE}""
echo ""HCCL interface  : ${HCCL_SOCKET_IFNAME}""
echo ""GLOO interface  : ${GLOO_SOCKET_IFNAME}""
echo ""========================================""


# ===== Launch =====
python3 -m sglang.launch_server --model-path ${MODEL_PATH} \
  --served-model-name ""${SERVED_MODEL_NAME}"" \
  --host ""${SERVER_HOST}"" \
  --port ""${SERVER_PORT}"" \
  --nnodes ""${NNODES}"" \
  --node-rank ""${NODE_RANK}"" \
  --dist-init-addr ""${DIST_INIT_ADDR}"" \
  --tp-size ""${TP_SIZE}"" \
  --trust-remote-code \
  --attention-backend ascend \
  --device npu \
  --watchdog-timeout 9000 \
  --max-running-requests 32 \
  --mem-fraction-static 0.82 \
  --quantization fp8 \
  --max-prefill-tokens 70000 \
  --chunked-prefill-size 65536 \
  --kv-cache-dtype ""fp8_e4m3"" \
  --dp ${DP_SIZE} \
  --enable-dp-attention \
  --enable-dp-lm-head \
  --moe-dense-tp-size 1 \
  --cuda-graph-bs-decode 1 2 4 8 10 12\
  --load-balance-method round_robin \
  --moe-a2a-backend deepep \
  --deepep-mode auto \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path ""${MODEL_PATH}"" \
  --speculative-draft-model-quantization fp8 \
  --speculative-draft-attention-backend ascend \
  --speculative-num-draft-tokens 6 \
  --enable-metrics \
  2>&1 | tee sglang_server_${NODE_IPS[$i]}_$(date +%Y%m%d_%H%M%S).log

```

```
  File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 6069, in run_scheduler_process
    scheduler = Scheduler(server_args, port_args)
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 552, in __init__
    self.init_model_worker()
  File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 1100, in init_model_worker
    self.init_tp_model_worker()
  File "/sgl-workspace/sglang/python/sglang/srt/managers/scheduler.py", line 1012, in init_tp_model_worker
    self.tp_worker = TpModelWorker(**worker_kwargs)
                     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/managers/tp_worker.py", line 314, in __init__
    self._init_model_runner()
  File "/sgl-workspace/sglang/python/sglang/srt/managers/tp_worker.py", line 478, in _init_model_runner
    self._model_runner = ModelRunner(
                         ^^^^^^^^^^^^
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py", line 397, in __init__
    self.init_spec_aux_hidden_state()
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner.py", line 564, in init_spec_aux_hidden_state
    resolve_spec_aux_hidden_state_config(
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner_components/spec_aux_hidden_state.py", line 64, in resolve_spec_aux_hidden_state_config
    _resolve_dflash_aux_hidden_state(
  File "/sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner_components/spec_aux_hidden_state.py", line 198, in _resolve_dflash_aux_hidden_state
    raise ValueError(
ValueError: DSPARK requires markov_rank > 0 in the draft config, got markov_rank=0.
```

```
cat /mnt/share/weights/DeepSeek-V4-Pro/config.json
{
  "architectures": [
    "DeepseekV4ForCausalLM"
  ],
  "attention_bias": false,
  "attention_dropout": 0.0,
  "bos_token_id": 0,
  "eos_token_id": 1,
  "expert_dtype": "fp4",
  "hc_eps": 1e-06,
  "hc_mult": 4,
  "hc_sinkhorn_iters": 20,
  "head_dim": 512,
  "hidden_act": "silu",
  "hidden_size": 7168,
  "index_head_dim": 128,
  "index_n_heads": 64,
  "index_topk": 1024,
  "initializer_range": 0.02,
  "max_position_embeddings": 1048576,
  "model_type": "deepseek_v4",
  "moe_intermediate_size": 3072,
  "n_routed_experts": 384,
  "n_shared_experts": 1,
  "norm_topk_prob": true,
  "num_attention_heads": 128,
  "num_experts_per_tok": 6,
  "num_hidden_layers": 61,
  "num_hash_layers": 3,
  "num_key_value_heads": 1,
  "num_nextn_predict_layers": 1,
  "o_groups": 16,
  "o_lora_rank": 1024,
  "q_lora_rank": 1536,
  "qk_rope_head_dim": 64,
  "quantization_config": {
    "activation_scheme": "dynamic",
    "fmt": "e4m3",
    "quant_method": "fp8",
    "scale_fmt": "ue8m0",
    "weight_block_size": [
      128,
      128
    ]
  },
  "rms_norm_eps": 1e-06,
  "rope_scaling": {
    "beta_fast": 32,
    "beta_slow": 1,
    "factor": 16,
    "original_max_position_embeddings": 65536,
    "type": "yarn"
  },
  "rope_theta": 10000,
  "routed_scaling_factor": 2.5,
  "scoring_func": "sqrtsoftplus",
  "sliding_window": 128,
  "swiglu_limit": 10.0,
  "tie_word_embeddings": false,
  "topk_method": "noaux_tc",
  "torch_dtype": "bfloat16",
  "transformers_version": "4.57.1",
  "use_cache": true,
  "vocab_size": 129280,
  "compress_rope_theta": 160000,
  "compress_ratios": [128, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 0]
}

```
