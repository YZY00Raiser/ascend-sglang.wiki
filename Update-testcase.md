```
python - <<'EOF'
import torch, torch_npu
print("kv_exchange:", hasattr(torch.ops.npu, "kv_exchange"))
try:
    from sgl_kernel_npu.operators.mem_cache.memfabric import host_memory
    print("host_memory:", [n for n in dir(host_memory) if "register" in n or "pool" in n])
except Exception as e:
    print("host_memory import failed:", e)
try:
    from memfabric_hybrid import offload
    print("offload ok:", hasattr(offload, "Offload"))
except Exception as e:
    print("offload import failed:", e)
EOF


```