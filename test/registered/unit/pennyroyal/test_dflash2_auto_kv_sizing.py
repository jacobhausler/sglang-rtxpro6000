"""CPU-only checks for DFLASH2 lazy-provision accounting in auto KV sizing.

``Width.provision_probs`` retains a dense fp32 ``(capacity, width - 1, vocab)``
tensor for every routed width. Auto KV sizing runs before any sampled round,
so it has to subtract that planned provision (plus the engine's post-ready
kernel-load floor) from the pool budget or the first sampled round OOMs on a
high static fraction.

These tests pin the arithmetic, the launch capacity mirror, the target-vocab
source (a token map never shrinks it), the boot-log figure, and the gating that
keeps non-selector DFLASH untouched.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache import kv_cache_configurator as kc
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

REPO = Path(__file__).resolve().parents[4]
DFLASH2_POLICY = REPO / "configs" / "pennyroyal" / "adaptive-dflash2.json"


class TestDFlashLazySizingArithmetic(CustomTestCase):
    def test_shipped_policy_lists_both_routed_widths(self):
        widths = kc.dflash_probs_widths(
            speculative_adaptive=True,
            speculative_adaptive_config=str(DFLASH2_POLICY),
            speculative_num_draft_tokens=6,
        )
        self.assertEqual(widths, (4, 6))

    def test_fixed_width_uses_draft_token_count_and_ignores_trivial_width(self):
        self.assertEqual(
            kc.dflash_probs_widths(
                speculative_adaptive=False,
                speculative_adaptive_config=None,
                speculative_num_draft_tokens=6,
            ),
            (6,),
        )
        self.assertEqual(
            kc.dflash_probs_widths(
                speculative_adaptive=False,
                speculative_adaptive_config=None,
                speculative_num_draft_tokens=1,
            ),
            (),
        )

    def test_launch_capacity_takes_the_decode_ceiling(self):
        # Mirrors DFlashWorkerV2._launch_buffer_capacity: graph max_bs can
        # dominate admission concurrency (the 256 incident config).
        self.assertEqual(kc.dflash_launch_buffer_capacity(6, 256), 256)
        self.assertEqual(kc.dflash_launch_buffer_capacity(8, 6), 8)
        self.assertEqual(kc.dflash_launch_buffer_capacity(1, None, [1, 256]), 256)
        self.assertEqual(kc.dflash_launch_buffer_capacity(0, None), 1)

    def test_reservation_plan_is_exact_per_width_fp32_bytes(self):
        cap, vocab = 256, 248320
        plan = kc.dflash_lazy_spec_reservation_plan(
            widths=(6, 4),
            capacity=cap,
            vocab=vocab,
            kernel_preload_bytes=1 << 30,
        )
        self.assertEqual(plan["widths"], [4, 6])
        self.assertEqual(plan["per_width_bytes"][6], cap * 5 * vocab * 4)
        self.assertEqual(plan["per_width_bytes"][4], cap * 3 * vocab * 4)
        self.assertEqual(
            plan["draft_probs_bytes"], cap * (5 + 3) * vocab * 4
        )
        self.assertEqual(
            plan["total_bytes"], plan["draft_probs_bytes"] + (1 << 30)
        )

    def test_token_map_does_not_shrink_the_reservation_vocab(self):
        # The FR-Spec map only reduces the draft candidate projection; the
        # dense proposal-probability scratch is sized from the target verify
        # logits width (248320 on the shipped Flash-Next DFlash2 profile), with
        # a 65,536-row map installed, not its shortlist length.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frspec64k.pt"
            torch.save(torch.arange(65536, dtype=torch.int64), path)
            plan = _reservation(
                SimpleNamespace(
                    is_draft_worker=False,
                    spec_algorithm=SpeculativeAlgorithm.DFLASH,
                    model_config=SimpleNamespace(vocab_size=248320),
                ),
                spec=dict(
                    speculative_adaptive=True,
                    speculative_adaptive_config=str(DFLASH2_POLICY),
                    speculative_token_map=str(path),
                    speculative_num_draft_tokens=6,
                ),
            )
        self.assertEqual(plan["vocab"], 248320)
        self.assertEqual(plan["capacity"], 256)
        self.assertEqual(plan["widths"], [4, 6])
        self.assertEqual(plan["draft_probs_bytes"], 256 * (5 + 3) * 248320 * 4)
        self.assertEqual(plan["draft_probs_bytes"], 2034237440)


def _reservation(fake, *, spec, max_running=6, decode_max_bs=256):
    cuda_cfg = SimpleNamespace(
        decode=SimpleNamespace(max_bs=decode_max_bs)
    )
    with (
        patch.object(kc, "get_spec", return_value=SimpleNamespace(**spec)),
        patch.object(
            kc,
            "get_exec",
            return_value=SimpleNamespace(
                graph=SimpleNamespace(cuda_graph_config=cuda_cfg)
            ),
        ),
        patch.object(
            kc,
            "get_schedule",
            return_value=SimpleNamespace(max_running_requests=max_running),
        ),
        patch.object(
            kc.envs.SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB,
            "get",
            return_value=1.0,
        ),
    ):
        return kc.KVCacheConfigurator._dflash_lazy_spec_reservation(fake)


class TestDFlashLazySizingGate(CustomTestCase):
    def _cfg(self, *, algorithm=SpeculativeAlgorithm.DFLASH, is_draft=False, vocab=128):
        return SimpleNamespace(
            is_draft_worker=is_draft,
            spec_algorithm=algorithm,
            model_config=SimpleNamespace(vocab_size=vocab),
        )

    def test_adaptive_dflash_plans_both_widths_and_kernel_floor(self):
        fake = self._cfg()
        plan = _reservation(
            fake,
            spec=dict(
                speculative_adaptive=True,
                speculative_adaptive_config=str(DFLASH2_POLICY),
                speculative_token_map=None,
                speculative_num_draft_tokens=6,
            ),
        )
        self.assertIsNotNone(plan)
        self.assertEqual(plan["widths"], [4, 6])
        self.assertEqual(plan["capacity"], 256)
        self.assertEqual(plan["vocab"], 128)
        self.assertEqual(plan["kernel_preload_bytes"], 1 << 30)

    def test_selector_with_token_map_without_routing_still_reserves(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frspec.pt"
            torch.save(torch.arange(17, dtype=torch.int64), path)
            plan = _reservation(
                self._cfg(vocab=151936),
                spec=dict(
                    speculative_adaptive=False,
                    speculative_adaptive_config=None,
                    speculative_token_map=str(path),
                    speculative_num_draft_tokens=6,
                ),
            )
        self.assertIsNotNone(plan)
        self.assertEqual(plan["widths"], [6])
        self.assertEqual(plan["vocab"], 151936)

    def test_non_selector_and_draft_and_non_dflash_are_untouched(self):
        no_selector = _reservation(
            self._cfg(),
            spec=dict(
                speculative_adaptive=False,
                speculative_adaptive_config=None,
                speculative_token_map=None,
                speculative_num_draft_tokens=6,
            ),
        )
        self.assertIsNone(no_selector)
        draft_worker = _reservation(
            self._cfg(is_draft=True),
            spec=dict(
                speculative_adaptive=True,
                speculative_adaptive_config=str(DFLASH2_POLICY),
                speculative_token_map=None,
                speculative_num_draft_tokens=6,
            ),
        )
        self.assertIsNone(draft_worker)
        eagle = _reservation(
            self._cfg(algorithm=SpeculativeAlgorithm.EAGLE),
            spec=dict(
                speculative_adaptive=True,
                speculative_adaptive_config=str(DFLASH2_POLICY),
                speculative_token_map=None,
                speculative_num_draft_tokens=6,
            ),
        )
        self.assertIsNone(eagle)


class TestDFlashLazySizingPoolBudget(CustomTestCase):
    def _profile(self, reservation, *, logs=None):
        fake = SimpleNamespace(
            device="cpu",
            gpu_id=0,
            mambaish_config=None,
            post_capture_kv_active=False,
            model_config=SimpleNamespace(is_multimodal=False),
            _dflash_lazy_spec_reservation=lambda: reservation,
        )
        with (
            patch.object(kc, "get_available_gpu_memory", return_value=10.0),
            patch.object(
                kc,
                "get_world_group",
                return_value=SimpleNamespace(world_size=1, cpu_group=None),
            ),
            patch.object(
                kc,
                "get_schedule",
                return_value=SimpleNamespace(mem_fraction_static=0.95),
            ),
            patch.object(
                kc,
                "get_mm",
                return_value=SimpleNamespace(mm_feature_transport=None),
            ),
        ):
            if logs is None:
                return kc.KVCacheConfigurator._profile_available_bytes(fake, 80)
            with self.assertLogs(kc.logger, level="INFO") as captured:
                got = kc.KVCacheConfigurator._profile_available_bytes(fake, 80)
            logs.extend(captured.output)
            return got

    def test_pool_budget_is_reduced_by_the_plan_and_logged(self):
        plan = kc.dflash_lazy_spec_reservation_plan(
            widths=(4, 6),
            capacity=256,
            vocab=248320,
            kernel_preload_bytes=1 << 30,
        )
        logs = []
        got = self._profile(plan, logs=logs)
        baseline = self._profile(None)
        self.assertLessEqual(abs(baseline - 6 * (1 << 30)), 2)
        expected = int(
            (6.0 - plan["total_bytes"] / float(1 << 30)) * (1 << 30)
        )
        self.assertLessEqual(abs(got - expected), 2)
        joined = "\n".join(logs)
        self.assertIn("KV pool lazy-spec reservation", joined)
        self.assertIn("cap=256", joined)
        self.assertIn("widths=[4, 6]", joined)
        self.assertIn("vocab=248320", joined)


if __name__ == "__main__":
    unittest.main()
