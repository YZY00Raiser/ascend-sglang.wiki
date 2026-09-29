```
#!/bin/bash
# ============================================================
# Kimi-K3 多节点部署脚本（4 节点 x 8 卡 NPU，TP=32，DSPark）
# 用法: 在四台节点上分别执行本脚本，仅需修改下方配置区
# ============================================================

# ============ 配置区（每个节点按需修改）============
NODE_RANK=0                  # 本机节点编号: 头节点=0，其余=1/2/3
NODE0_IP="192.168.1.10"      # 头节点 IP（所有节点保持一致）
LOCAL_IP="192.168.1.10"      # 本机在跨节点网卡上的 IP
NIC_NAME="eth0"              # 跨节点通信网卡名（ip addr 查看）
# ===================================================

# 非官方镜像需先加载 Ascend 环境（官方镜像可注释掉）
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh

# ============ 环境变量 ============
export SGLANG_USE_MODELSCOPE=1
export GLOO_SOCKET_IFNAME=${NIC_NAME}
export HCCL_SOCKET_IFNAME=${NIC_NAME}
export SGLANG_HOST_IP=${LOCAL_IP}
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export SGLANG_NPU_USE_FIAS_V2_BSND=True
export SGLANG_NPU_FINE_GRAINED_MOE_DUAL_STREAM=True
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_FOLDED_PROPOSAL=0
export SGLANG_DSPARK_FOLDED_SAMPLING=0
export SGLANG_DSPARK_STACKED_CTX_KV=0
export SGLANG_DSPARK_EMBED_IN_GRAPH=0
export STREAMS_PER_DEVICE=32
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128
export HCCL_BUFFSIZE=2000
export DEEPEP_NORMAL_LONG_SEQ_ROUND=64
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=512
export HCCL_OP_EXPANSION_MODE=AIV

# ============ 启动服务 ============
sglang serve \
  --trust-remote-code \
  --model-path moonshotai/Kimi-K3 \
  --tokenizer-path moonshotai/Kimi-K3 \
  --attention-backend ascend \
  --device npu \
  --dtype bfloat16 \
  --tp-size 32 \
  --enable-dp-attention \
  --nnodes 4 \
  --node-rank ${NODE_RANK} \
  --dist-init-addr ${NODE0_IP}:20000 \
  --enable-dp-lm-head \
  --mem-fraction-static 0.9 \
  --chunked-prefill-size 8192 \
  --cuda-graph-bs-decode 32 \
  --max-running-requests 32 \
  --enable-shared-experts-attn-tp \
  --enable-dense-mlp-attn-tp \
  --shared-experts-tp-size 4 \
  --reasoning-parser kimi_k3 \
  --moe-a2a-backend deepep \
  --deepep-mode auto \
  --linear-attn-verify-backend triton \
  --disable-radix-cache \
  --disable-custom-all-reduce \
  --watchdog-timeout 9000 \
  --model-loader-extra-config '{"enable_multithread_load": true}' \
  --host 0.0.0.0 \
  --port 30000 \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path RadixArk/Kimi-K3-DSpark \
  --speculative-dspark-block-size 7 \
  --speculative-draft-attention-backend ascend \
  --speculative-eagle-topk 1 \
  --speculative-draft-model-quantization unquant
```