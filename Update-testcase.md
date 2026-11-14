```
==================================================
[2026-11-13 11:39:11] INFO:     127.0.0.1:34218 - "GET /server_info HTTP/1.1" 200 OK
/usr/local/python3.12.13/lib/python3.12/subprocess.py:1127: ResourceWarning: subprocess 68399 is still running
  _warn("subprocess %s is still running" % self.pid,
[repeat 10/10] no-fdfo: mean_ttft=7324.6ms p99_ttft=10718.8ms throughput=315.8 token/s
| repeat | mode | mean TTFT (ms) | P99 TTFT (ms) | throughput (token/s) |
| --- | --- | --- | --- | --- |
| 1 | fdfo | 5603.1 | 11316.7 | 377.6 |
| 1 | no-fdfo | 7437.1 | 11071.3 | 312.5 |
| 2 | fdfo | 5852.2 | 10959.2 | 373.4 |
| 2 | no-fdfo | 7514.7 | 11306.7 | 310.1 |
| 3 | fdfo | 5640.1 | 10957.0 | 384.2 |
| 3 | no-fdfo | 7625.1 | 11043.2 | 305.9 |
| 4 | fdfo | 5650.6 | 10189.5 | 373.3 |
| 4 | no-fdfo | 7385.6 | 11102.4 | 313.6 |
| 5 | fdfo | 5409.6 | 9592.3 | 389.4 |
| 5 | no-fdfo | 7540.6 | 11167.8 | 300.9 |
| 6 | fdfo | 5672.2 | 10975.9 | 386.6 |
| 6 | no-fdfo | 7464.3 | 11120.3 | 310.1 |
| 7 | fdfo | 5716.6 | 10294.5 | 378.4 |
| 7 | no-fdfo | 7423.6 | 11273.7 | 308.9 |
| 8 | fdfo | 5536.3 | 10846.5 | 391.2 |
| 8 | no-fdfo | 7267.7 | 11034.7 | 309.3 |
| 9 | fdfo | 5624.7 | 10645.3 | 383.3 |
| 9 | no-fdfo | 7429.7 | 11450.4 | 307.4 |
| 10 | fdfo | 5675.3 | 11121.7 | 377.7 |
| 10 | no-fdfo | 7324.6 | 10718.8 | 315.8 |
WARNING:root:GITHUB_STEP_SUMMARY environment variable not set
mean over 10 repeats: fdfo={'mean_ttft_ms': np.float64(5638.062949906271), 'total_throughput': 381.49778694291973, 'p99_ttft_ms': np.float64(10689.860080750253)}, no-fdfo={'mean_ttft_ms': np.float64(7441.309027750049), 'total_throughput': 309.45027915723244, 'p99_ttft_ms': np.float64(11128.930224441225)}
FF
======================================================================
FAIL: test_dlla_fdfo_vs_no_fdfo_performance (__main__.TestLLaDA2MiniFDFO.test_dlla_fdfo_vs_no_fdfo_performance) (repeat=1)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/home/y30082119/10fdfo.py", line 129, in test_dlla_fdfo_vs_no_fdfo_performance
    assert fdfo["p99_ttft_ms"] < no_fdfo["p99_ttft_ms"], (
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: P99 TTFT 11316.7ms is not below no-fdfo 11071.3ms

======================================================================
FAIL: test_dlla_fdfo_vs_no_fdfo_performance (__main__.TestLLaDA2MiniFDFO.test_dlla_fdfo_vs_no_fdfo_performance) (repeat=10)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/home/y30082119/10fdfo.py", line 129, in test_dlla_fdfo_vs_no_fdfo_performance
    assert fdfo["p99_ttft_ms"] < no_fdfo["p99_ttft_ms"], (
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
AssertionError: P99 TTFT 11121.7ms is not below no-fdfo 10718.8ms

----------------------------------------------------------------------
Ran 1 test in 10350.574s

FAILED (failures=2)


```