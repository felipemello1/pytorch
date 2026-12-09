# Owner(s): ["module: inductor"]
import contextlib
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

import torch
import torch._inductor.config as inductor_config
from torch._dynamo.utils import counters
from torch._inductor.runtime.triton_heuristics import CachingAutotuner
from torch._inductor.test_case import run_tests, TestCase
from torch._inductor.utils import fresh_cache
from torch.testing._internal.common_utils import (
    DeterministicGuard,
    instantiate_parametrized_tests,
    IS_FBCODE,
    parametrize,
    skipIfRocm,
)
from torch.testing._internal.inductor_utils import (
    GPU_TYPE,
    HAS_GPU_AND_TRITON,
    IS_BIG_GPU,
)


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent.parent


@instantiate_parametrized_tests
class DeterministicTest(TestCase):
    def setUp(self) -> None:
        super().setUp()
        self._exit_stack = contextlib.ExitStack()
        self._exit_stack.enter_context(fresh_cache())
        # Start both independent settings disabled and restore them after each test.
        self._exit_stack.enter_context(inductor_config.patch(deterministic=False))
        self._exit_stack.enter_context(DeterministicGuard(False))

    def tearDown(self) -> None:
        self._exit_stack.close()
        super().tearDown()

    def test_use_deterministic_algorithsm(self):
        old_val = torch.are_deterministic_algorithms_enabled()
        try:
            for new_val in [True, False, True]:
                torch.use_deterministic_algorithms(new_val, warn_only=True)
                self.assertEqual(inductor_config.deterministic_mode_enabled(), new_val)
        finally:
            torch.use_deterministic_algorithms(old_val, warn_only=True)

    @inductor_config.patch(deterministic=True)
    def test_deterministic_flag_survives_compile(self):
        # Dynamo restores the deterministic-algorithms state after each frame;
        # that must not turn off Inductor's deterministic mode.
        from torch._inductor.utils import run_and_get_code

        x = torch.randn(16, device=GPU_TYPE)
        for fn in (lambda x: x + 1, lambda x: x * 2):
            torch._dynamo.reset()
            _, (code,) = run_and_get_code(torch.compile(fn), x)
            self.assertIn("'deterministic': True", code)
        self.assertTrue(inductor_config.deterministic)

    def test_compile_does_not_leak_deterministic_mode(self):
        def backend(gm, example_inputs):
            torch.use_deterministic_algorithms(True)
            inductor_config.deterministic = True
            return gm.forward

        torch.compile(lambda x: x + 1, backend=backend)(torch.randn(4))
        self.assertFalse(torch.are_deterministic_algorithms_enabled())
        self.assertFalse(inductor_config.deterministic)

    @parametrize("deterministic", [False, True])
    def test_mm_padding(self, deterministic):
        with inductor_config.patch(deterministic=deterministic):

            @torch.compile()
            def foo(x, y):
                return x @ y

            inps = [torch.rand([2049, 2049], device=GPU_TYPE) for _ in range(2)]
            out = foo(*inps)
            self.assertEqual(out, inps[0] @ inps[1])

            if deterministic:
                self.assertTrue(counters["inductor"]["pad_mm_bench"] == 0)
            else:
                self.assertTrue(counters["inductor"]["pad_mm_bench"] > 0)

    @parametrize("deterministic", [False, True])
    @inductor_config.patch(max_autotune=True)
    @unittest.skipIf(not IS_BIG_GPU, "templates require big gpu")
    def test_max_autotune(self, deterministic):
        with inductor_config.patch(deterministic=deterministic):

            @torch.compile()
            def foo(x, y):
                return x @ y

            inps = [torch.rand([2048, 2048], device=GPU_TYPE) for _ in range(2)]
            out = foo(*inps)
            self.assertEqual(out, inps[0] @ inps[1])

            if deterministic:
                self.assertTrue(counters["inductor"]["select_algorithm_autotune"] == 0)
            else:
                self.assertTrue(counters["inductor"]["select_algorithm_autotune"] > 0)

    def test_pointwise_coordesc_tuning(self):
        @torch.compile(mode="max-autotune")
        def f(x):
            return x + 1

        x = torch.randn(2048, device=GPU_TYPE)
        self.assertEqual(f(x), x + 1)

        self.assertTrue(counters["inductor"]["coordesc_tuning_bench"] > 0)

    @parametrize("deterministic", [False, True])
    def test_reduction_coordesc_tuning(self, deterministic):
        with inductor_config.patch(
            deterministic=deterministic, coordinate_descent_tuning=True
        ):

            @torch.compile()
            def foo(x):
                return x.sum(dim=-1)

            inp = torch.rand([2048, 2048], device=GPU_TYPE)

            out = foo(inp)
            self.assertEqual(out, inp.sum(dim=-1))

            if deterministic:
                self.assertTrue(counters["inductor"]["coordesc_tuning_bench"] == 0)
            else:
                self.assertTrue(counters["inductor"]["coordesc_tuning_bench"] > 0)

    @parametrize("fp_fusion", [True, False])
    @parametrize("deterministic", [False, True])
    def test_fp_fusion(self, deterministic, fp_fusion):
        from torch._inductor.utils import run_and_get_code

        with inductor_config.patch(
            {"deterministic": deterministic, "triton.enable_fp_fusion": fp_fusion}
        ):
            x = torch.randn(16, device=GPU_TYPE)
            _, (code,) = run_and_get_code(torch.compile(lambda x: x * 2 + 1), x)
        # Deterministic mode alone keeps FMA contraction.
        self.assertIn(f"'enable_fp_fusion': {fp_fusion}", code)

    @inductor_config.patch({"deterministic": True, "triton.enable_fp_fusion": False})
    def test_pointwise_config_numerics(self):
        # XBLOCK=128 and XBLOCK=256 contract different products into an FMA here.
        def fn(x, buf):
            return x / x.shape[0] * 0.01 + buf * 0.99

        x = torch.randn(16384, device=GPU_TYPE)
        buf = torch.randn(16384, device=GPU_TYPE)
        xblocks, outs = [], []
        # Force opposite timing winners (smallest vs largest XBLOCK).
        for prefer_small in (True, False):
            seen = set()

            def bench(self, launcher, *args, **kwargs):
                xblock = launcher.config.kwargs["XBLOCK"]
                seen.add(xblock)
                return float(xblock) if prefer_small else 1.0 / xblock

            torch._dynamo.reset()
            with (
                fresh_cache(),
                unittest.mock.patch.object(CachingAutotuner, "bench", bench),
            ):
                outs.append(torch.compile(fn, dynamic=True)(x, buf))
            xblocks.append(min(seen) if prefer_small else max(seen))

        self.assertNotEqual(xblocks[0], xblocks[1])
        self.assertEqual(outs[0].view(torch.int32), outs[1].view(torch.int32))

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True)
    def test_persistent_reduction_batch_invariance(self):
        H = 768
        FULL = 1024

        def fn(x, w, b):
            return torch.nn.functional.layer_norm(x, (H,), weight=w, bias=b)

        torch.manual_seed(0)
        w = torch.randn(H, device=GPU_TYPE, dtype=torch.bfloat16)
        b = torch.randn(H, device=GPU_TYPE, dtype=torch.bfloat16)
        x_full = torch.randn(FULL, H, device=GPU_TYPE, dtype=torch.bfloat16)

        compiled = torch.compile(fn)
        torch._dynamo.reset()
        out_full = compiled(x_full, w, b)
        self.assertEqual(out_full, fn(x_full, w, b))

        # Halving sweep, matching what the benchmark harness does.
        size = FULL // 2
        while size >= 1:
            torch._dynamo.reset()
            out = compiled(x_full[:size].contiguous(), w, b)
            ref = out_full[:size].contiguous()
            self.assertTrue(
                torch.equal(ref, out),
                lambda msg: f"{msg}\npersistent reduction diverged at size={size} (FULL={FULL})",
            )
            size //= 2

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True, fx_graph_cache=False)
    def test_non_persistent_reduction_batch_invariance(self):
        # Non-persistent reductions with output dims (inner, outer, dynamic vs
        # static batch) must match bitwise across batch sizes, B=1 fused with
        # scatter_add must not multi-add, and 0-D scalar reductions still split.
        def _bits(t):
            return t.view(torch.int32 if t.dtype == torch.float32 else torch.int16)

        torch.manual_seed(0)
        x_inner = torch.randn(512, 151936, device=GPU_TYPE, dtype=torch.float32)
        for name, fn in [
            ("sum_fp32", lambda x: x.sum(dim=-1)),
            ("sum_r2048_fp32", lambda x: x[:, :2048].sum(dim=-1)),
            ("log_softmax_fp32", lambda x: torch.log_softmax(x, dim=-1)),
            ("softmax_bf16", lambda x: torch.softmax(x.to(torch.bfloat16), dim=-1)),
        ]:
            torch._dynamo.reset()
            compiled = torch.compile(fn)
            ref_full = compiled(x_inner)
            for sz in (1, 16, 256):
                torch._dynamo.reset()
                out = compiled(x_inner[:sz].contiguous())
                self.assertEqual(
                    _bits(ref_full[:sz]),
                    _bits(out),
                    msg=f"{name} diverged at size={sz}",
                )
            # Dynamic batch dim vs static batch dim
            torch._dynamo.reset()
            x_dyn = x_inner[:16].contiguous()
            torch._dynamo.mark_dynamic(x_dyn, 0)
            out_dyn = compiled(x_dyn)
            self.assertEqual(
                _bits(ref_full[:16]),
                _bits(out_dyn),
                msg=f"{name} diverged dynamic-B vs static-B",
            )

        # Outer reduction: [4096, 128, 16].sum(dim=1) crosses x=36864 (x=65536
        # at full batch vs x=16 at B=1), pinning _outer_config_opt.
        x_outer = torch.randn(4096, 128, 16, device=GPU_TYPE, dtype=torch.float32)
        torch._dynamo.reset()
        c_outer = torch.compile(lambda x: x.sum(dim=1))
        ref_outer = c_outer(x_outer)
        for sz in (1, 16, 256):
            torch._dynamo.reset()
            out = c_outer(x_outer[:sz].contiguous())
            self.assertEqual(
                _bits(ref_outer[:sz]),
                _bits(out),
                msg=f"outer sum(dim=1) diverged at size={sz}",
            )

        from torch._inductor.utils import run_and_get_code

        # B=1 (xnumel == 1) non-persistent INNER/OUTER reductions and persistent
        # reductions with XBLOCK > 1 must mask both tl.atomic_add and tl.store
        # with xmask so padding lanes never multi-add or race neutral values.
        idx1 = torch.zeros(1, device=GPU_TYPE, dtype=torch.int64)
        out_buf = torch.zeros(4, device=GPU_TYPE, dtype=torch.float32)
        x_b1_in = torch.ones(1, 2048, device=GPU_TYPE, dtype=torch.float32)
        x_b1_out = torch.ones(1, 2048, 32, device=GPU_TYPE, dtype=torch.float32)

        def b1_inner_atomic(buf, idx, x):
            return buf.scatter_add(0, idx, x.sum(dim=-1))

        def b1_outer_atomic(buf, idx, x):
            return buf.scatter_add(0, idx, x[:, :, :1].sum(dim=1).view(-1))

        for fn_a, x_a in ((b1_inner_atomic, x_b1_in), (b1_outer_atomic, x_b1_out)):
            torch._dynamo.reset()
            got_a, codes_a = run_and_get_code(
                torch.compile(fn_a), out_buf.clone(), idx1, x_a
            )
            ref_a = fn_a(out_buf.clone(), idx1, x_a)
            self.assertEqual(got_a, ref_a)
            atomics = [ln for ln in codes_a[0].splitlines() if "tl.atomic_add(" in ln]
            self.assertTrue(atomics and all("xmask" in ln for ln in atomics))

        for fn_s, x_s in (
            (lambda x: x.sum(dim=-1), x_b1_in),
            (lambda x: x.amax(dim=-1), x_b1_in),
            (lambda x: x[:, :, :1].sum(dim=1), x_b1_out),
            (lambda x: x.amax(dim=-1), torch.ones(1, 256, device=GPU_TYPE)),
        ):
            torch._dynamo.reset()
            got_s, codes_s = run_and_get_code(torch.compile(fn_s), x_s)
            self.assertEqual(got_s, fn_s(x_s))
            stores = [ln for ln in codes_s[0].splitlines() if "tl.store(" in ln]
            self.assertTrue(stores and all("xmask" in ln for ln in stores))

        # Cooperative reductions are disabled under batch_invariant so batch
        # size cannot toggle cooperative vs non-cooperative reduction trees.
        x_coop = torch.randn(64, 131072, device=GPU_TYPE, dtype=torch.float32)
        with inductor_config.patch({"triton.cooperative_reductions": True}):
            torch._dynamo.reset()
            c_coop = torch.compile(lambda x: x.sum(dim=-1))
            ref_coop = c_coop(x_coop)
            for sz in (1, 4, 16):
                torch._dynamo.reset()
                out = c_coop(x_coop[:sz].contiguous())
                self.assertEqual(
                    _bits(ref_coop[:sz]),
                    _bits(out),
                    msg=f"cooperative sum diverged at size={sz}",
                )

        # 0-D scalar reductions have no batch output dim and must keep split
        # reductions so full-tensor losses stay parallel across SMs.
        x_scalar = torch.randn(2048, 4096, device=GPU_TYPE, dtype=torch.float32)
        torch._dynamo.reset()
        _, codes = run_and_get_code(torch.compile(lambda x: x.sum()), x_scalar)
        self.assertGreaterEqual(codes[0].count("def triton_"), 2)

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True, fx_graph_cache=False)
    def test_rms_norm_backward_batch_invariance(self):
        # At T=1 the weight grad's sum over T becomes pointwise and fuses into the
        # per-row dx kernel, so that kernel has more loads than at T=7.
        def fn(x, w):
            return torch.nn.functional.rms_norm(x, (8192,), w, 1e-6)

        torch.manual_seed(0)
        x_full = torch.randn(7, 8192, device=GPU_TYPE)
        w = torch.randn(8192, device=GPU_TYPE)
        grad_out = torch.randn(7, 8192, device=GPU_TYPE)
        grad_x = {}
        for size in (1, 7):
            torch._dynamo.reset()
            x = x_full[:size].clone().requires_grad_()
            torch.compile(fn)(x, w.clone().requires_grad_()).backward(grad_out[:size])
            grad_x[size] = x.grad
        self.assertEqual(grad_x[1].view(torch.int32), grad_x[7][:1].view(torch.int32))

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    @inductor_config.patch(batch_invariant=True)
    @torch.fx.experimental._config.patch(backed_size_oblivious=True)
    def test_batch_invariant_reduction_on_guarded_one_row(self):
        # Lowering unsqueeze on a transposed T=1 input adds the guard T == 1, so the
        # sum's store index x0 folds to 0 while batch_invariant runs XBLOCK > 1.
        def fn(x):
            return x.unsqueeze(-1).sum(1)

        x = torch.randn(8, 1, device=GPU_TYPE).t()
        torch._dynamo.reset()
        self.assertEqual(torch.compile(fn, dynamic=True)(x), fn(x))

    @unittest.skipIf(not HAS_GPU_AND_TRITON, "requires GPU + Triton")
    def test_cumsum_deterministic(self):
        from torch._inductor.utils import run_and_get_code

        x = torch.randn(1_000_003, device=GPU_TYPE, dtype=torch.float32)
        compiled = torch.compile(lambda v: torch.cumsum(v, dim=0))

        torch.use_deterministic_algorithms(True, warn_only=False)
        eager = torch.cumsum(x, dim=0)
        result, (_,) = run_and_get_code(compiled, x)
        for _ in range(5):
            self.assertEqual(result.view(torch.int32), compiled(x).view(torch.int32))
        self.assertEqual(result.view(torch.int32), eager.view(torch.int32))

    def test_reorder_for_locality_preserves_randint_order(self):
        with inductor_config.patch(fallback_random=True):

            def fn():
                torch.manual_seed(0)
                out = torch.randint(0, 100, (4, 1), dtype=torch.int64)
                _ = torch.randint(0, 100, (2, 1), dtype=torch.int64)
                return out

            compiled = torch.compile(fn, backend="inductor")

            torch.manual_seed(0)
            eager = fn()

            torch.manual_seed(0)
            compiled_out = compiled()

            torch.testing.assert_close(eager, compiled_out)

    @skipIfRocm(msg="https://github.com/pytorch/pytorch/issues/180681")
    @unittest.skipIf(IS_FBCODE, "Skipping run2run determinism test in fbcode")
    @parametrize("model_name", ["GoogleFnet", "BertForMaskedLM", "DistillGPT2"])
    @parametrize("training_or_inference", ["training", "inference"])
    @parametrize("precision", ["float32", "bfloat16", "float16", "amp"])
    def test_run2run_determinism(self, model_name, training_or_inference, precision):
        """
        Test run2run determinism for a few huggingface models.

        The test assumes benchmarks/dynamo/huggingface.py can be found from
        the current working directory.
        """

        def _setup_env(env):
            env["TORCHINDUCTOR_FORCE_DISABLE_CACHES"] = "1"  # disable autotune cache
            env["TORCHINDUCTOR_FX_GRAPH_REMOTE_CACHE"] = "0"
            env["TORCHINDUCTOR_FX_GRAPH_CACHE"] = "0"
            if enable_determinism:
                env["TORCHINDUCTOR_DETERMINISTIC"] = "1"

        # set to false if you want to check how the test fails without
        # the deterministic mode
        enable_determinism = True
        with tempfile.TemporaryDirectory() as tmpdir:
            saved_pkl = os.path.join(tmpdir, "saved.pkl")
            cmd = (
                f"{sys.executable} {REPO_ROOT}/benchmarks/dynamo/huggingface.py --inductor"
                + f" --{precision} --accuracy --only {model_name} --{training_or_inference}"
                + f" --disable-cudagraphs --save-model-outputs-to={saved_pkl}"
            )
            print("Command", cmd)
            env = os.environ.copy()
            _setup_env(env)
            out = subprocess.run(cmd.split(), capture_output=True, env=env)

            # We don't check the accuracy against eager here because some
            # of the combination between model and precision can not
            # pass that accuracy test. But it's still valuable to make
            # sure we generate bitwise equivalent result from run to run.
            # self.assertTrue("pass" in out.stdout.decode())

            cmd = (
                f"{sys.executable} {REPO_ROOT}/benchmarks/dynamo/huggingface.py --inductor"
                + f" --{precision} --accuracy --only {model_name} --{training_or_inference}"
                + f" --disable-cudagraphs --compare-model-outputs-with={saved_pkl}"
            )
            print("Command", cmd)

            # distort benchmarking results
            env["TORCHINDUCTOR_DISTORT_BENCHMARKING_RESULT"] = "inverse"
            out = subprocess.run(cmd.split(), capture_output=True, env=env)
            self.assertTrue(
                "The result is bitwise equivalent to the previously saved result"
                in out.stdout.decode(),
                lambda msg: f"{msg}\nstdout: {out.stdout.decode()}, stderr: {out.stderr.decode()}",
            )


if __name__ == "__main__":
    if HAS_GPU_AND_TRITON:
        run_tests()
