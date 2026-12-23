import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from baseline.models.tclivi import TargetBufferActor
from baseline.run.__main__ import main as baseline
from baseline.run.__main__ import policy
from proposed.environment.simulator import StreamingEnv
from proposed.evaluation.policy import PPOPolicy
from proposed.run.__main__ import main as proposed
from proposed.transport.agent import ActorNetworkCombined, ReceiverPolicy


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.file = self.root / "actor.pth"

    def test_training_and_comparison(self):
        run = self.root / "train"
        out = self.root / "comparison"
        command = ["train", "--episodes", "1", "--chunks", "12", "--out", str(run)]
        proposed(command)
        with self.assertRaises(FileExistsError):
            proposed(command)
        baseline(
            [
                "compare",
                "--proposed",
                str(run / "actor.pth"),
                "--datasets",
                "tears",
                "--paired",
                "--out",
                str(out),
            ]
        )
        with (out / "metrics.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([row["method"] for row in rows], ["proposed", "buffer"])
        self.assertTrue((out / "sweep_1.png").is_file())

    def test_missing_checkpoint(self):
        with self.assertRaises(FileNotFoundError):
            PPOPolicy(self.file, "cpu")

    def test_target_actor(self):
        torch.save({"actor": TargetBufferActor().state_dict()}, self.file)
        actor = policy("target", self.file, "cpu")
        actor.reset()
        env = StreamingEnv()
        self.assertEqual(actor.act(env.reset(), env)[2], 0)
        with self.assertRaises(RuntimeError):
            policy("tclivi", self.file, "cpu")

    def test_receiver_actor(self):
        torch.save(ActorNetworkCombined().state_dict(), self.file)
        quality, speed, skip = ReceiverPolicy(self.file).decide(4.0, 0.0)
        self.assertIn(quality, range(1, 5))
        self.assertIn(speed, range(3))
        self.assertIn(skip, range(2))
        with self.assertRaises(RuntimeError):
            PPOPolicy(self.file, "cpu")
