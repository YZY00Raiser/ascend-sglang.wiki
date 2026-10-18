
P节点
'''
#!/usr/bin/env bash
source /home/sbw/common.sh
#export PYTHONPATH=/home/sbw/sglang/python:$PYTHONPATH
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=128 DEEPEP_HCCL_BUFFSIZE=2600
export DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=8192 DEEPEP_NORMAL_LONG_SEQ_ROUND=1
export DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1 SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK=0
export SGLANG_ENABLE_WAR_BARRIER=1 SGLANG_FORCE_COARSE_WAR_BARRIER=1 SGLANG_PROFILE_WITH_STACK=False
exec python3 -m sglang.launch_server --model-path "$MODEL_PATH" \
 --page-size 128 --tp-size 16 --trust-remote-code --device npu --attention-backend dsv4 \
 --watchdog-timeout 9000 --host 192.168.25.216 --port 30000 \
 --disaggregation-mode prefill --disaggregation-transfer-backend ascend --disaggregation-bootstrap-port 18998 \
 --mem-fraction-static 0.62 --prefill-max-requests 256 --max-prefill-tokens 70000 \
 --max-running-requests 256 --chunked-prefill-size 131072 \
 --dp-size 16 --enable-dp-attention --tokenizer-worker-num 16 \
 --moe-a2a-backend deepep --deepep-mode normal --quantization modelslim --enable-dp-lm-head \
 --kv-cache-dtype bfloat16 --disable-cuda-graph --load-balance-method round_robin \
 --enable-metrics --enable-cache-report "$@"

'''