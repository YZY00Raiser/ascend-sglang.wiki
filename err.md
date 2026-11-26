```
performance
vm.swappiness = 0
kernel.numa_balancing = 0
dsv4-flash.sh: line 19: /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/customize/bin/set_env.bash: No such file or directory
dsv4-flash.sh: line 20: /usr/local/Ascend/ascend-toolkit/latest/opp/vendors/custom_transformer/bin/set_env.bash: No such file or directory
61.47.19.76
172.17.0.1
Decode -> 61.47.19.76
Traceback (most recent call last):
  File "<frozen runpy>", line 189, in _run_module_as_main
  File "<frozen runpy>", line 112, in _get_module_details
  File "/sgl-workspace/sglang/python/sglang/__init__.py", line 34, in <module>
    from sglang.lang.api import (
  File "/sgl-workspace/sglang/python/sglang/lang/api.py", line 6, in <module>
    from sglang.lang.backend.base_backend import BaseBackend
  File "/sgl-workspace/sglang/python/sglang/lang/backend/base_backend.py", line 5, in <module>
    from sglang.lang.interpreter import StreamExecutor
  File "/sgl-workspace/sglang/python/sglang/lang/interpreter.py", line 36, in <module>
    from sglang.utils import encode_image_base64, encode_video_base64
  File "/sgl-workspace/sglang/python/sglang/utils.py", line 21, in <module>
    import requests
  File "/usr/local/python3.12.15/lib/python3.12/site-packages/requests/__init__.py", line 158, in <module>
    from . import packages, utils
  File "/usr/local/python3.12.15/lib/python3.12/site-packages/requests/packages.py", line 9, in <module>
    locals()[package] = __import__(package)
                        ^^^^^^^^^^^^^^^^^^^
  File "/usr/local/python3.12.15/lib/python3.12/site-packages/idna/__init__.py", line 1, in <module>
    from .core import (
ModuleNotFoundError: No module named 'idna.core'

```
