# Owner(s): ["module: inductor"]

import torch
import torch._inductor
from torch._dynamo.utils import counters
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.inductor_utils import GPU_TYPE
from torch.testing._internal.triton_utils import requires_gpu_and_triton


try:
    # importing this will register fbgemm lowerings for inductor
    import deeplearning.fbgemm.fbgemm_gpu.fb.inductor_lowerings  # noqa: F401

    has_fbgemm = True
except Exception:
    has_fbgemm = False


class _TestSplitCat(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor):
        cat = torch.ops.aten.cat.default([x, y], 1)
        split = torch.ops.aten.split.Tensor(cat, 32, 1)
        getitem = split[0]
        getitem_1 = split[1]
        getitem_2 = split[2]
        getitem_3 = split[3]
        getitem_4 = split[4]
        getitem_5 = split[5]
        getitem_6 = split[6]
        getitem_7 = split[7]
        cat_1 = torch.ops.aten.cat.default(
            [
                getitem,
                getitem_1,
                getitem_2,
                getitem_3,
                getitem_4,
                getitem_5,
                getitem_6,
                getitem_7,
            ],
            1,
        )
        cat_2 = torch.ops.aten.cat.default([getitem, z], 1)
        return torch.ops.aten.cat.default([cat_1, cat_2], 1)


class _TestSplitCatSingular(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor):
        cat = torch.ops.aten.cat.default([x, y], 1)
        split = torch.ops.aten.split.Tensor(cat, 32, 1)
        getitem = split[0]
        cat_1 = torch.ops.aten.cat.default(
            [getitem],
            1,
        )
        cat_2 = torch.ops.aten.cat.default([getitem, z], 1)
        return torch.ops.aten.cat.default([cat_1, cat_2], 1)


class _TestSplitCatPartial(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self, x1: torch.Tensor, x2: torch.Tensor, y: torch.Tensor, z: torch.Tensor
    ):
        split_with_sizes_1 = torch.ops.aten.split_with_sizes.default(
            x1,
            [
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
                96,
            ],
            1,
        )
        split_with_sizes_2 = torch.ops.aten.split_with_sizes.default(
            x2, [96, 96, 96, 96], 1
        )
        getitem_71 = split_with_sizes_1[0]
        getitem_72 = split_with_sizes_1[1]
        getitem_73 = split_with_sizes_1[2]
        getitem_74 = split_with_sizes_1[3]
        getitem_75 = split_with_sizes_1[4]
        getitem_76 = split_with_sizes_1[5]
        getitem_77 = split_with_sizes_1[10]
        getitem_78 = split_with_sizes_1[11]
        getitem_79 = split_with_sizes_1[12]
        getitem_80 = split_with_sizes_1[13]
        getitem_81 = split_with_sizes_1[14]
        getitem_82 = split_with_sizes_1[15]
        getitem_83 = split_with_sizes_1[16]
        getitem_84 = split_with_sizes_1[17]
        getitem_85 = split_with_sizes_2[0]
        getitem_86 = split_with_sizes_2[1]
        getitem_87 = split_with_sizes_2[2]
        getitem_88 = split_with_sizes_2[3]

        cat = torch.ops.aten.cat.default(
            [
                z,
                getitem_71,
                getitem_72,
                getitem_73,
                getitem_74,
                getitem_75,
                getitem_76,
                getitem_82,
                getitem_83,
                getitem_84,
                y,
                getitem_77,
                getitem_78,
                getitem_79,
                getitem_80,
                getitem_81,
                y,
                getitem_85,
                getitem_86,
                getitem_87,
                getitem_88,
                z,
            ],
            1,
        )
        return cat


class _TestMoveViewAferCat(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor):
        split_with_sizes_1 = torch.ops.aten.split_with_sizes.default(
            x, [1, 1, 1, 1, 1, 1, 1]
        )
        getitem_71 = split_with_sizes_1[0]
        getitem_72 = split_with_sizes_1[1]
        getitem_73 = split_with_sizes_1[2]
        getitem_74 = split_with_sizes_1[3]
        getitem_75 = split_with_sizes_1[4]
        getitem_76 = split_with_sizes_1[5]
        getitem_77 = split_with_sizes_1[6]
        view_1 = torch.ops.aten.view.default(getitem_71, [8, 96])
        view_2 = torch.ops.aten.view.default(getitem_72, [8, 96])
        view_3 = torch.ops.aten.view.default(getitem_73, [8, 96])
        view_4 = torch.ops.aten.view.default(getitem_74, [8, 96])
        view_5 = torch.ops.aten.view.default(getitem_75, [8, 96])
        view_6 = torch.ops.aten.view.default(getitem_76, [8, 96])
        view_7 = torch.ops.aten.view.default(getitem_77, [8, 96])
        clone = torch.ops.aten.clone.default(view_1)

        cat = torch.ops.aten.cat.default(
            [
                view_1,
                view_2,
                view_3,
                view_4,
                view_5,
                view_6,
                view_7,
            ],
            1,
        )
        cat_1 = torch.ops.aten.cat.default([clone, cat], 1)
        return torch.cat([clone, cat_1], 1)


class _TestSelectCat(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        select = torch.ops.aten.select.int(x, 1, 0)
        select_1 = torch.ops.aten.select.int(x, 1, 1)
        select_2 = torch.ops.aten.select.int(x, 1, 2)
        select_3 = torch.ops.aten.select.int(x, 1, 3)
        select_4 = torch.ops.aten.select.int(x, 1, 4)
        select_5 = torch.ops.aten.select.int(x, 1, 5)
        cat = torch.ops.aten.cat.default(
            [select, select_1, select_2, select_3, select_4, select_5], 1
        )
        cat1 = torch.ops.aten.cat.default(
            [select, select_1, select_2, select_3, select_4], 1
        )
        cat2 = torch.ops.aten.cat.default([select, select_2, select_4], 1)
        select_6 = torch.ops.aten.select.int(y, 1, 0)
        select_7 = torch.ops.aten.select.int(y, 1, 1)
        select_8 = torch.ops.aten.select.int(y, 1, 2)
        select_9 = torch.ops.aten.select.int(y, 1, 3)
        select_10 = torch.ops.aten.select.int(y, 1, 4)
        cat3 = torch.ops.aten.cat.default(
            [select_6, select_7, select_8, select_9, select_10], 1
        )
        return cat, cat1, cat2, cat3


class TestSplitCatAten(TestCase):
    def compare_dict_tensors(self, ref_dict, res_dict, rtol=1e-3, atol=1e-3):
        if len(set(ref_dict.keys())) != len(set(res_dict.keys())):
            return False
        for key1 in ref_dict:
            key2 = "_orig_mod." + key1
            if key2 not in res_dict:
                raise AssertionError(f"{key1} does not exist in traced module")
            if not torch.allclose(ref_dict[key1], res_dict[key2], rtol=rtol, atol=atol):
                return False
        return True

    def compare_pred(self, module, traced, input, rtol=1e-3, atol=1e-3):
        ref = module(*input)
        res = traced(*input)
        self.assertEqual(ref, res, rtol=rtol, atol=atol)

    def compare_parameters(self, module, traced, rtol=1e-3, atol=1e-3):
        ref_params = dict(module.named_parameters())
        res_params = dict(traced.named_parameters())
        self.assertTrue(self.compare_dict_tensors(ref_params, res_params, rtol, atol))

    def compare_gradients(self, module, traced, rtol=1e-3, atol=1e-3):
        ref_grad = {key: param.grad for key, param in module.named_parameters()}
        res_grad = {key: param.grad for key, param in traced.named_parameters()}
        self.assertTrue(
            self.compare_dict_tensors(ref_grad, res_grad, rtol=rtol, atol=atol)
        )

    @requires_gpu_and_triton
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
            "split_cat_aten_pass": {"threshold_to_cat": 5},
        },
    )
    def test_split_cat_post_grad(self):
        counters.clear()
        inputs = [
            torch.randn(1024, 128, device=torch.device(device=GPU_TYPE)),
            torch.randn(1024, 128, device=torch.device(device=GPU_TYPE)),
            torch.randn(1024, 32, device=torch.device(device=GPU_TYPE)),
        ]
        module = _TestSplitCat()
        traced = torch.compile(module)
        ref = module(*inputs)
        res = traced(*inputs)
        self.compare_pred(module, traced, inputs)
        self.assertEqual(counters["inductor"]["normalization_aten_pass"], 5)
        self.assertEqual(counters["inductor"]["split_cat_aten_pass"], 1)
        self.assertEqual(ref, res, rtol=1e-8, atol=1e-8)
        self.compare_parameters(module, traced, rtol=1e-8, atol=1e-8)
        counters.clear()

        inputs = [
            torch.randn(1024, 96 * 21, device=torch.device(device=GPU_TYPE)),
            torch.randn(1024, 96 * 4, device=torch.device(device=GPU_TYPE)),
            torch.randn(1024, 96, device=torch.device(device=GPU_TYPE)),
            torch.randn(1024, 96, device=torch.device(device=GPU_TYPE)),
        ]
        module = _TestSplitCatPartial()
        traced = torch.compile(module)
        ref = module(*inputs)
        res = traced(*inputs)
        self.compare_pred(module, traced, inputs)
        self.assertEqual(counters["inductor"]["normalization_aten_pass"], 3)
        self.assertEqual(counters["inductor"]["split_cat_aten_pass"], 1)
        self.assertEqual(ref, res, rtol=1e-8, atol=1e-8)
        self.compare_parameters(module, traced, rtol=1e-8, atol=1e-8)
        counters.clear()

    @requires_gpu_and_triton
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
            "split_cat_aten_pass": {"threshold_to_cat": 5},
        },
    )
    def test_split_cat_post_grad_singular(self):
        counters.clear()
        inputs = [
            torch.randn(1024, 128, device=torch.device(device=GPU_TYPE)),
            torch.randn(1024, 128, device=torch.device(device=GPU_TYPE)),
            torch.randn(1024, 32, device=torch.device(device=GPU_TYPE)),
        ]
        module = _TestSplitCatSingular()
        traced = torch.compile(module)
        ref = module(*inputs)
        res = traced(*inputs)
        self.compare_pred(module, traced, inputs)
        self.assertEqual(counters["inductor"]["normalization_aten_pass"], 4)
        self.assertEqual(counters["inductor"]["split_cat_aten_pass"], 0)
        self.assertEqual(ref, res, rtol=1e-8, atol=1e-8)
        self.compare_parameters(module, traced, rtol=1e-8, atol=1e-8)
        counters.clear()

    @requires_gpu_and_triton
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
            "select_cat_aten_pass": {},
        },
    )
    def test_select_cat_post_grad(self):
        counters.clear()
        inputs = [
            torch.randn(1024, 6, 128, device=torch.device(device=GPU_TYPE)),
            torch.randn(1024, 6, 128, device=torch.device(device=GPU_TYPE)),
        ]
        module = _TestSelectCat()
        traced = torch.compile(module)
        ref = module(*inputs)
        res = traced(*inputs)
        self.compare_pred(module, traced, inputs)
        self.assertEqual(counters["inductor"]["normalization_aten_pass"], 4)
        self.assertEqual(counters["inductor"]["select_cat_aten_pass"], 1)
        self.assertEqual(ref, res, rtol=1e-8, atol=1e-8)
        self.compare_parameters(module, traced, rtol=1e-8, atol=1e-8)
        counters.clear()

    @requires_gpu_and_triton
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
            "move_view_after_cat_aten_pass": {},
        },
    )
    def test_move_view_after_cat_aten(self):
        counters.clear()
        inputs = [
            torch.randn(7, 8, 96, device=torch.device(device=GPU_TYPE)),
        ]
        module = _TestMoveViewAferCat()
        traced = torch.compile(module)
        ref = module(*inputs)
        res = traced(*inputs)
        self.compare_pred(module, traced, inputs)
        self.assertEqual(counters["inductor"]["normalization_aten_pass"], 4)
        self.assertEqual(counters["inductor"]["move_view_after_cat_aten_pass"], 1)
        self.assertEqual(ref, res, rtol=1e-8, atol=1e-8)
        self.compare_parameters(module, traced, rtol=1e-8, atol=1e-8)
        counters.clear()

    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
            "select_cat_aten_pass": {},
        },
    )
    def test_select_cat_post_grad_not_merged(self):
        def mixed_inputs(x, y):
            return torch.cat([x.select(1, 0), x.select(1, 1) * 2.0], dim=1)

        def other_input(x, y):
            cat = torch.cat([x.select(1, 0), y.select(1, 1)], dim=1)
            return cat, x.select(1, 1)

        def negative_index(x, y):
            return torch.cat([x.select(1, -1), x.select(1, 0)], dim=1)

        def non_contiguous(x, y):
            x = x.transpose(0, 2)
            return torch.cat([x.select(1, 0), x.select(1, 1)], dim=1)

        inputs = [torch.randn(4, 2, 4), torch.randn(4, 2, 4)]
        for fn in (mixed_inputs, other_input, negative_index, non_contiguous):
            with self.subTest(fn=fn.__name__):
                counters.clear()
                torch._dynamo.reset()
                self.assertEqual(torch.compile(fn)(*inputs), fn(*inputs))
                self.assertEqual(counters["inductor"]["select_cat_aten_pass"], 0)

    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
            "select_cat_aten_pass": {},
        },
    )
    def test_select_cat_post_grad_merged_negative_dim_and_index(self):
        def fn(x):
            return torch.cat([x.select(-2, i) for i in range(-4, 0)], dim=-1)

        counters.clear()
        x = torch.randn(3, 4, 5)
        self.assertEqual(torch.compile(fn)(x), fn(x))
        self.assertEqual(counters["inductor"]["select_cat_aten_pass"], 1)

    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
            "select_cat_aten_pass": {},
        },
    )
    def test_select_cat_post_grad_does_not_alias(self):
        # the merged cat is a new tensor, not a view of its input
        def input_mutated(x):
            cat = torch.cat([x.select(1, i) for i in range(4)], dim=1)
            x.add_(100)
            return cat

        def output_returned(x):
            return torch.cat([x.select(1, i) for i in range(4)], dim=1)

        for fn in (input_mutated, output_returned):
            with self.subTest(fn=fn.__name__):
                counters.clear()
                torch._dynamo.reset()
                x = torch.randn(3, 4, 5)
                x_ref, x_res = x.clone(), x.clone()
                ref, res = fn(x_ref), torch.compile(fn)(x_res)
                self.assertEqual(res, ref)
                self.assertEqual(x_res, x_ref)
                self.assertEqual(counters["inductor"]["select_cat_aten_pass"], 1)
                res.add_(1)
                self.assertEqual(x_res, x_ref)


class TestSplitCatAtenNormalizationPasses(TestCase):
    @torch._inductor.config.patch(
        pre_grad_fusion_options={},
        post_grad_fusion_options={
            "normalization_aten_pass": {},
        },
    )
    def test_split_aten_normalization(self):
        def arg_only_size_same(x):
            return torch.ops.aten.split.Tensor(x, 300, 1)

        def arg_only_size_different(x):
            return torch.ops.aten.split.Tensor(x, 320, 1)

        args = [
            torch.randn(4096, 300),
        ]
        for fn, expected_split_norm_count in [
            (arg_only_size_same, 1),
            (arg_only_size_different, 1),
        ]:
            expected = fn(*args)
            actual = torch.compile(fn)(*args)

            torch.testing.assert_close(actual, expected)
            self.assertEqual(
                counters["inductor"]["normalization_aten_pass"],
                expected_split_norm_count,
                msg=lambda msg: f"{msg}\nfor {fn}",
            )
            counters.clear()


class TestSimplifyUniformSplitCat(TestCase):
    def test_simplify_uniform_split_cat_cpu_same_dim_only(self):
        x = torch.randn(2, 64, 32, dtype=torch.bfloat16)

        def same_dim(t):
            return torch.cat(t.split(8, dim=1)[1:5], dim=1)

        def cross_dim(t):
            return torch.cat(t.split(8, dim=1), dim=0)

        # On CPU only the same-dim slice + clone rewrite runs.
        for fn, expected_count in ((same_dim, 1), (cross_dim, 0)):
            torch._dynamo.reset()
            counters.clear()
            out = torch.compile(fn, fullgraph=True)(x)
            self.assertEqual(out, fn(x), atol=0, rtol=0)
            self.assertEqual(
                counters["inductor"]["simplify_uniform_split_cat"], expected_count
            )

    @requires_gpu_and_triton
    def test_simplify_uniform_split_cat_gpu_and_edges(self):
        """Verify split/slice->cat rewrite (incl. strides, channels_last, chains,
        backward, dynamic and unbacked dims, and negative controls)."""
        x = torch.randn(2, 64, 32, dtype=torch.bfloat16, device=GPU_TYPE)

        def cross_dim(t):
            return torch.cat(t.split(8, dim=1), dim=0)

        def cross_dim_pointwise(t):
            return torch.cat((t * 2.0 + 1.0).split(8, dim=1), dim=0)

        def partial_range(t):
            chunks = t.split(8, dim=1)
            return torch.cat(chunks[2:6], dim=0)

        def same_dim(t):
            chunks = t.split(8, dim=1)
            return torch.cat(chunks[1:5], dim=1)

        def split_with_sizes_equal(t):
            chunks = torch.ops.aten.split_with_sizes.default(t, [16, 16, 16, 16], 1)
            return torch.cat(chunks, dim=-1)

        def explicit_slices(t):
            return torch.cat([t[:, i : i + 8, :] for i in range(0, 64, 8)], dim=0)

        for fn in (
            cross_dim,
            cross_dim_pointwise,
            partial_range,
            same_dim,
            split_with_sizes_equal,
            explicit_slices,
        ):
            torch._dynamo.reset()
            counters.clear()
            ref = fn(x)
            out = torch.compile(fn, fullgraph=True)(x)
            self.assertEqual(out, ref, atol=0, rtol=0)
            self.assertEqual(out.stride(), ref.stride())
            self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

        # Chained split-cats must match twice.
        def chained(t):
            y = torch.cat(t.split(8, dim=1), dim=0)
            return torch.cat(y.split(4, dim=0), dim=1)

        torch._dynamo.reset()
        counters.clear()
        self.assertEqual(torch.compile(chained, fullgraph=True)(x), chained(x))
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 2)

        # Backward (exercises decomposed aten.slice.Tensor chains too).
        xb = x.float().clone().requires_grad_(True)
        xr = x.float().clone().requires_grad_(True)
        torch._dynamo.mark_dynamic(xb, 0)
        torch._dynamo.reset()
        counters.clear()
        torch.compile(cross_dim, fullgraph=True)(xb).sum().backward()
        cross_dim(xr).sum().backward()
        self.assertEqual(xb.grad, xr.grad)
        self.assertGreaterEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

        # Stride contract: transposed, 4D channels_last (incl. size-1 C and H=W=1),
        # and 5D channels_last_3d (D=H=W=1) must preserve exact aten.cat strides.
        def fn_same_view(t):
            return torch.cat(t.split(8, dim=1), dim=1).view(torch.float32)

        def fn_cross1_view(t):
            return torch.cat(t.split(8, dim=1), dim=0).view(torch.float32)

        def fn_cl_view(t):
            return (
                torch.cat(t.split(4, dim=1), dim=0)
                .permute(0, 2, 3, 1)
                .view(torch.float32)
            )

        def fn_cl_c1_view(t):
            return (
                torch.cat(t.split(1, dim=1), dim=0)
                .permute(0, 2, 3, 1)
                .view(torch.int16)
            )

        def fn_cl3d_view(t):
            return (
                torch.cat(t.split(4, dim=1), dim=0)
                .permute(0, 2, 3, 4, 1)
                .view(torch.float32)
            )

        stride_cases = [
            (
                fn_same_view,
                torch.randn(32, 64, 2, dtype=torch.bfloat16, device=GPU_TYPE).permute(
                    2, 1, 0
                ),
            ),
            (
                fn_cross1_view,
                torch.randn(32, 64, 1, dtype=torch.bfloat16, device=GPU_TYPE).permute(
                    2, 1, 0
                ),
            ),
            (
                fn_cl_view,
                torch.randn(2, 16, 4, 4, dtype=torch.bfloat16, device=GPU_TYPE).to(
                    memory_format=torch.channels_last
                ),
            ),
            (
                fn_cl_view,
                torch.randn(2, 16, 1, 1, dtype=torch.bfloat16, device=GPU_TYPE).to(
                    memory_format=torch.channels_last
                ),
            ),
            (
                fn_cl_c1_view,
                torch.randn(2, 4, 6, 4, device=GPU_TYPE).to(
                    memory_format=torch.channels_last
                ),
            ),
            (
                fn_cl3d_view,
                torch.randn(2, 16, 1, 1, 1, dtype=torch.bfloat16, device=GPU_TYPE).to(
                    memory_format=torch.channels_last_3d
                ),
            ),
        ]
        for stride_fn, stride_in in stride_cases:
            torch._dynamo.reset()
            counters.clear()
            self.assertEqual(
                torch.compile(stride_fn, fullgraph=True)(stride_in),
                stride_fn(stride_in),
            )
            self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

        # Negative split dim and 4D non-adjacent (split_dim=-1, cat_dim=0).
        x4d = torch.randn(2, 3, 4, 16, dtype=torch.bfloat16, device=GPU_TYPE)

        def non_adj_neg(t):
            return torch.cat(t.split(4, dim=-1), dim=0)

        torch._dynamo.reset()
        counters.clear()
        self.assertEqual(
            torch.compile(non_adj_neg, fullgraph=True)(x4d),
            non_adj_neg(x4d),
            atol=0,
            rtol=0,
        )
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

        # One or two dynamic dims, and dynamic=True on 3D and channels_last 4D, fire.
        xd = torch.randn(4, 64, 32, dtype=torch.bfloat16, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(xd, 0)
        torch._dynamo.reset()
        counters.clear()
        self.assertEqual(torch.compile(cross_dim, fullgraph=True)(xd), cross_dim(xd))
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

        xd2 = torch.randn(4, 64, 32, dtype=torch.bfloat16, device=GPU_TYPE)
        torch._dynamo.mark_dynamic(xd2, 0)
        torch._dynamo.mark_dynamic(xd2, 2)
        torch._dynamo.reset()
        counters.clear()
        self.assertEqual(torch.compile(cross_dim, fullgraph=True)(xd2), cross_dim(xd2))
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

        def cross_dim_cl(t):
            return torch.cat(t.split(4, dim=1), dim=0)

        for fn, shapes, memory_format in (
            (cross_dim, ((4, 64, 32), (6, 64, 20)), torch.contiguous_format),
            (cross_dim_cl, ((2, 16, 4, 4), (3, 16, 5, 6)), torch.channels_last),
        ):
            torch._dynamo.reset()
            counters.clear()
            compiled = torch.compile(fn, dynamic=True, fullgraph=True)
            for shape in shapes:
                xs = torch.randn(*shape, dtype=torch.bfloat16, device=GPU_TYPE)
                xs = xs.to(memory_format=memory_format)
                out, ref = compiled(xs), fn(xs)
                self.assertEqual(out, ref, atol=0, rtol=0)
                self.assertEqual(out.stride(), ref.stride())
            self.assertGreaterEqual(
                counters["inductor"]["simplify_uniform_split_cat"], 1
            )

        # Unbacked outer dim from a data-dependent row selection.
        def select_rows_then_cross_dim(t, mask):
            rows = t.index_select(0, mask.nonzero().squeeze(1))
            return torch.cat(rows.split(8, dim=1), dim=0)

        xu = torch.randn(6, 64, 32, device=GPU_TYPE)
        mask = torch.tensor([1, 0, 1, 1, 0, 1], dtype=torch.bool, device=GPU_TYPE)
        torch._dynamo.reset()
        counters.clear()
        with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
            out = torch.compile(select_rows_then_cross_dim, fullgraph=True)(xu, mask)
        self.assertEqual(out, select_rows_then_cross_dim(xu, mask), atol=0, rtol=0)
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

        # Aliasing safety when cat_dim size is 1.
        x1 = torch.randn(1, 32, 16, device=GPU_TYPE)
        x1_orig = x1.clone()
        torch._dynamo.reset()
        counters.clear()
        out1 = torch.compile(cross_dim, fullgraph=True)(x1)
        out1.zero_()
        self.assertEqual(x1, x1_orig)
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

        # Negative controls: shuffled, gap, unequal sizes, strided slice, zero-size.
        def shuffled(t):
            c = t.split(8, dim=1)
            return torch.cat([c[1], c[0], c[2]], dim=0)

        def with_gap(t):
            c = t.split(8, dim=1)
            return torch.cat([c[0], c[2]], dim=0)

        def unequal_sizes(t):
            c = torch.ops.aten.split_with_sizes.default(t, [8, 16, 40], 1)
            return torch.cat([c[0], c[1]], dim=1)

        def strided_slice(t):
            return torch.cat([t[:, 0:16:2, :], t[:, 16:32:2, :]], dim=0)

        for fn in (shuffled, with_gap, unequal_sizes, strided_slice):
            torch._dynamo.reset()
            counters.clear()
            ref = fn(x)
            out = torch.compile(fn, fullgraph=True)(x)
            self.assertEqual(out, ref)
            self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 0)

        # Concrete zero-size dim.
        x0 = torch.randn(0, 64, 32, dtype=torch.bfloat16, device=GPU_TYPE)
        torch._dynamo.reset()
        counters.clear()
        self.assertEqual(torch.compile(cross_dim, fullgraph=True)(x0), cross_dim(x0))
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

        # Direct FX test for kwarg step=2 / step=True rejection and split kwarg form.
        from torch._inductor.fx_passes.post_grad import simplify_uniform_split_cat_pass

        for bad_step in (2, True):
            g = torch.fx.Graph()
            px = g.placeholder("x")
            px.meta["val"] = torch.empty(2, 32, 16, device=GPU_TYPE)
            s0 = g.call_function(
                torch.ops.aten.slice.Tensor, (px, 1, 0, 16), {"step": bad_step}
            )
            s0.meta["val"] = torch.empty(2, 8, 16, device=GPU_TYPE)
            s1 = g.call_function(
                torch.ops.aten.slice.Tensor, (px, 1, 16, 32), {"step": bad_step}
            )
            s1.meta["val"] = torch.empty(2, 8, 16, device=GPU_TYPE)
            cat_n = g.call_function(torch.ops.aten.cat.default, ([s0, s1], 0))
            cat_n.meta["val"] = torch.empty(4, 8, 16, device=GPU_TYPE)
            g.output(cat_n)
            counters.clear()
            simplify_uniform_split_cat_pass(g)
            self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 0)

        # Direct FX test for kwarg-form aten.split.Tensor (must not raise IndexError).
        import operator

        g_kw = torch.fx.Graph()
        px_kw = g_kw.placeholder("x")
        px_kw.meta["val"] = torch.empty(2, 16, 8, device=GPU_TYPE)
        sp_kw = g_kw.call_function(
            torch.ops.aten.split.Tensor, (px_kw,), {"split_size": 8, "dim": 1}
        )
        gi0 = g_kw.call_function(operator.getitem, (sp_kw, 0))
        gi0.meta["val"] = torch.empty(2, 8, 8, device=GPU_TYPE)
        gi1 = g_kw.call_function(operator.getitem, (sp_kw, 1))
        gi1.meta["val"] = torch.empty(2, 8, 8, device=GPU_TYPE)
        cat_kw = g_kw.call_function(torch.ops.aten.cat.default, ([gi0, gi1], 0))
        cat_kw.meta["val"] = torch.empty(4, 8, 8, device=GPU_TYPE)
        g_kw.output(cat_kw)
        counters.clear()
        simplify_uniform_split_cat_pass(g_kw)
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

        # Direct FX test for aten.slice.Tensor with dim omitted (defaults to 0).
        g_nodim = torch.fx.Graph()
        px_nodim = g_nodim.placeholder("x")
        px_nodim.meta["val"] = torch.empty(16, 8, device=GPU_TYPE)
        slices = []
        for start in (0, 8):
            sl = g_nodim.call_function(
                torch.ops.aten.slice.Tensor,
                (px_nodim,),
                {"start": start, "end": start + 8},
            )
            sl.meta["val"] = torch.empty(8, 8, device=GPU_TYPE)
            slices.append(sl)
        cat_nodim = g_nodim.call_function(torch.ops.aten.cat.default, (slices, 1))
        cat_nodim.meta["val"] = torch.empty(8, 16, device=GPU_TYPE)
        g_nodim.output(cat_nodim)
        counters.clear()
        simplify_uniform_split_cat_pass(g_nodim)
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

    @requires_gpu_and_triton
    def test_simplify_uniform_split_cat_gpu_and_constructor_mover(self):
        # Regression guards for move_constructors_to_gpu + FakeTensorUpdater ordering.
        x = torch.randn(16, 8, 4, device=GPU_TYPE)
        v = torch.randn(2, 64, 4, device=GPU_TYPE)

        def index_put_with_cpu_arange(a, b):
            out = a + 1
            out[torch.arange(16)] = torch.cat(b.split(8, dim=1), dim=0)
            return out

        torch._dynamo.reset()
        counters.clear()
        ref = index_put_with_cpu_arange(x.clone(), v)
        out = torch.compile(index_put_with_cpu_arange, fullgraph=True)(x.clone(), v)
        self.assertEqual(out, ref)
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)

        # CPU same-dim split-cat + CPU ones copied into GPU buffer.
        v_cpu = torch.randn(2, 64, 4)
        gpu_dst = torch.empty(2, 16, 4, device=GPU_TYPE)

        def cpu_split_cat_plus_ones(src_cpu, dst_gpu):
            c = torch.cat(src_cpu.split(8, dim=1)[2:4], dim=1)
            added = c + torch.ones(2, 16, 4)
            return dst_gpu.copy_(added)

        torch._dynamo.reset()
        counters.clear()
        ref2 = cpu_split_cat_plus_ones(v_cpu, gpu_dst.clone())
        out2 = torch.compile(cpu_split_cat_plus_ones, fullgraph=True)(
            v_cpu, gpu_dst.clone()
        )
        self.assertEqual(out2, ref2)
        self.assertEqual(counters["inductor"]["simplify_uniform_split_cat"], 1)


if __name__ == "__main__":
    run_tests()
