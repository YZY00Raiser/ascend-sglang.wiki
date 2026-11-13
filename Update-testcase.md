```
import statistics
import unittest

from sglang.test.ascend.test_ascend_utils import (
    LLaDA2_0_MINI_WEIGHTS_PATH,
    run_bench_serving,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase, write_github_step_summary

# Moved from nightly-2-npu-a3 to full-2-npu-a3: the model requires maintenance.
# Each repeat benchmarks both modes, so this launches 2 * NUM_REPEATS servers.
register_npu_ci(est_time=4000, suite="full-2-npu-a3", nightly=True)

NUM_REPEATS = 10
BENCH_MODES = (("fdfo", []), ("no-fdfo", ["--no-dllm-fdfo"]))
METRICS = ("mean_ttft_ms", "total_throughput", "p99_ttft_ms")


class TestLLaDA2MiniFDFO(CustomTestCase):
    """The test used the LLaDA2.0-mini model, with --dllm-fdfo, and throughputs improved.

    [Test Category] Diffusion LLM
    [Test Target] --dllm-fdfo
    """

    def _bench_one_run(self, extra_args):
        """Launch a server, benchmark it, and return the metrics of interest."""
        other_args = [
            "--trust-remote-code",
            "--tp-size",
            2,
            "--mem-fraction-static",
            0.9,
            "--disable-radix-cache",
            "--max-running-requests",
            16,
            "--dllm-algorithm",
            "LowConfidence",
            "--attention-backend",
            "ascend",
            "--disable-cuda-graph",
            *extra_args,
        ]
        # run_bench_serving launches the server and kills it in a finally block, so
        # every call measures a cold process (nothing is carried between repeats).
        res = run_bench_serving(
            model=LLaDA2_0_MINI_WEIGHTS_PATH,
            num_prompts=32,
            random_input_len=6144,
            random_output_len=3072,
            request_rate=float("inf"),
            max_concurrency=8,
            other_server_args=other_args,
        )
        return {metric: res[metric] for metric in METRICS}

    def test_dlla_fdfo_vs_no_fdfo_performance(self):
        # repeats[i][mode] holds METRICS for that (repeat, mode) pair
        repeats = []
        for repeat in range(NUM_REPEATS):
            run_info = {}
            for mode, extra_args in BENCH_MODES:
                run_info[mode] = self._bench_one_run(extra_args)
                metrics = run_info[mode]
                print(
                    f"[repeat {repeat + 1}/{NUM_REPEATS}] {mode}: "
                    f"mean_ttft={metrics['mean_ttft_ms']:.1f}ms "
                    f"p99_ttft={metrics['p99_ttft_ms']:.1f}ms "
                    f"throughput={metrics['total_throughput']:.1f} token/s"
                )
            repeats.append(run_info)

        table = [
            "| repeat | mode | mean TTFT (ms) | P99 TTFT (ms) | throughput (token/s) |",
            "| --- | --- | --- | --- | --- |",
        ]
        for repeat, run_info in enumerate(repeats, start=1):
            for mode, _ in BENCH_MODES:
                metrics = run_info[mode]
                table.append(
                    f"| {repeat} | {mode} | {metrics['mean_ttft_ms']:.1f} | "
                    f"{metrics['p99_ttft_ms']:.1f} | "
                    f"{metrics['total_throughput']:.1f} |"
                )
        table_text = "\n".join(table)
        print(table_text)
        write_github_step_summary(
            f"\n### LLaDA2.0-mini --dllm-fdfo vs --no-dllm-fdfo "
            f"({NUM_REPEATS} repeats, one server launch per run)\n\n{table_text}\n"
        )

        mean = {
            mode: {
                metric: statistics.mean(
                    run_info[mode][metric] for run_info in repeats
                )
                for metric in METRICS
            }
            for mode, _ in BENCH_MODES
        }
        print(
            f"mean over {NUM_REPEATS} repeats: fdfo={mean['fdfo']}, "
            f"no-fdfo={mean['no-fdfo']}"
        )

        # FDFO (First-Done-First-Out) scheduling improves performance by prioritizing
        # requests that complete their diffusion steps earlier, reducing waiting time.
        # With FDFO enabled:
        # - TTFT is lower because earlier-completing requests get priority and start generating tokens sooner
        # - Throughput is higher due to better hardware utilization from reduced blocking
        # - P99 TTFT is lower because FDFO prevents a single slow request from blocking others
        # Every repeat has to hold on its own: a single run is noisy enough to flip
        # either way, so the per-repeat assertion is what catches a degraded run.
        # subTest records a failing repeat and keeps checking the rest, so all
        # NUM_REPEATS repeats are reported before the test fails.
        for repeat, run_info in enumerate(repeats, start=1):
            fdfo, no_fdfo = run_info["fdfo"], run_info["no-fdfo"]
            with self.subTest(repeat=repeat):
                assert fdfo["mean_ttft_ms"] < no_fdfo["mean_ttft_ms"], (
                    f"mean TTFT {fdfo['mean_ttft_ms']:.1f}ms is not below "
                    f"no-fdfo {no_fdfo['mean_ttft_ms']:.1f}ms"
                )
                assert fdfo["total_throughput"] > no_fdfo["total_throughput"], (
                    f"throughput {fdfo['total_throughput']:.1f} is not above "
                    f"no-fdfo {no_fdfo['total_throughput']:.1f}"
                )
                assert fdfo["p99_ttft_ms"] < no_fdfo["p99_ttft_ms"], (
                    f"P99 TTFT {fdfo['p99_ttft_ms']:.1f}ms is not below "
                    f"no-fdfo {no_fdfo['p99_ttft_ms']:.1f}ms"
                )


if __name__ == "__main__":
    unittest.main()

```