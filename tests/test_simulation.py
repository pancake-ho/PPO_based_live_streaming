import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from proposed.config.scenario import DATA, DATASETS, RATES, TRAIN_REWARD
from proposed.environment.dash import load_video, nearest_rep
from proposed.environment.simulator import StreamingEnv
from proposed.run.manifest import convert
from proposed.training.ppo import PPO
from proposed.transport.messages import (
    Decision,
    MessageType,
    Role,
    WireMsg,
    encode_decision_udp,
    make_wire,
    parse_any_decision,
)
from proposed.transport.metrics import Metrics


class SimulationTests(unittest.TestCase):
    def test_original_trace(self):
        """Decision states and rewards recorded at revision 34f5316."""
        np.random.seed(2026)
        env = StreamingEnv(num_chunks=6, **TRAIN_REWARD)
        actions = [(20, 1, 0), (15, 2, 0), (1, 0, 1), (1, 0, 0), (20, 1, 1), (16, 2, 0)]
        expected = [
            [4.945010185, 2.0, 20.0],
            [4.945010185, 2.452477455, 20.0],
            [4.945010185, 0.763192117, -20.0],
            [4.945010185, 0.985414326, -3.456349431],
            [5.959596157, 0.0, -20.0],
            [8.984700203, 1.818181872, 20.0],
        ]
        for i, action in enumerate(actions):
            state, reward, done, _ = env.step(action)
            np.testing.assert_allclose([*state, reward], expected[i], atol=1e-6)
            self.assertEqual(done, i == 5)
        self.assertEqual(env.get_skip_statistics(), (2, 4))
        self.assertAlmostEqual(env.get_total_stall_time(), 4.98470027135)
        env.reset()
        self.assertEqual(env.get_skip_statistics(), (0, 0))

    def test_all_video_ladders(self):
        for name in DATASETS:
            rates = load_video(name).rates
            for level, target in RATES.items():
                with self.subTest(name=name, level=level):
                    self.assertAlmostEqual(
                        abs(rates[nearest_rep(level, rates)] - target),
                        min(abs(rate - target) for rate in rates.values()),
                    )

    def test_sparse_ties(self):
        self.assertEqual(nearest_rep(1, {88: 0.055, 42: 0.035}), 42)
        self.assertEqual(nearest_rep(1, {8: 0.045, 0: 0.045}), 0)

    def test_missing_chunk(self):
        with TemporaryDirectory() as d:
            file = Path(d) / "gap.csv"
            file.write_text(
                "chunk_idx,rep_idx,bitrate_kbps,duration_sec\n1,0,80,2\n3,0,80,2\n"
            )
            with self.assertRaises(ValueError):
                load_video(str(file))

    def test_all_skipped(self):
        env = StreamingEnv(num_chunks=3, rates={0: 1.0})
        with self.assertRaises(ValueError):
            env.step((1, 0, 0))
        for _ in range(3):
            env.step((0, 1, 1))
        self.assertEqual(env.mean_bitrate(), 0.0)
        np.testing.assert_array_equal(env.l_i, [0.0] * 3)

    def test_paired_channel(self):
        def capacity(first):
            np.random.seed(37)
            env = StreamingEnv(paired=True)
            env._get_capacity_for_interval(first)
            return env._get_capacity_for_interval(8)

        self.assertEqual(capacity(2), capacity(7))

    def test_policy_heads(self):
        for mode in ("proposed", "bitrate", "skip"):
            agent = PPO(mode)
            heads = agent.actor(torch.zeros(5, 2))
            self.assertEqual([tuple(h.shape) for h in heads], [(5, 20), (5, 3), (5, 2)])
            for h in heads:
                torch.testing.assert_close(h.sum(dim=1), torch.ones(5))
            action, lq, lv, lx, value = agent.select_action([4.0, 0.0])
            self.assertTrue(np.isfinite([lq, lv, lx, value]).all())
            if mode != "proposed":
                self.assertEqual(action[1], 1)
            if mode == "bitrate":
                self.assertEqual(action[2], 0)

    def test_wire_formats(self):
        msg = make_wire(
            MessageType.DECISION,
            Role.PLAYBACK,
            "s",
            Decision(2, 2, 1200, 1.0, False),
            seq=2,
        )
        self.assertEqual(WireMsg.from_bytes(msg.to_bytes()).payload, msg.payload)
        self.assertEqual(parse_any_decision(msg.to_bytes()).bitrate_kbps, 1200)
        self.assertTrue(parse_any_decision(encode_decision_udp(1, 1.0, True)).skip)

    def test_skips_do_not_add_stalls(self):
        metrics = Metrics()
        metrics.record_decision_time(1, 10.0)
        metrics.record_play_start(1, 10.0, None, True, 1.0)
        self.assertEqual(metrics.get_total_stall_time(), 0)

    def test_bundled_manifests(self):
        with TemporaryDirectory() as d:
            rebuilt = set()
            for manifest in DATA.glob("*.mpd"):
                dest = Path(d) / manifest.with_suffix(".csv").name
                convert(manifest, dest)
                rebuilt.add(dest.read_bytes())
            self.assertEqual(len(rebuilt), len(DATASETS))
            for name in DATASETS.values():
                self.assertTrue((DATA / name).read_bytes() in rebuilt, name)
