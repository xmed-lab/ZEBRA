"""Exercise shell launchers without importing ML packages or starting GPU jobs."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
LAUNCH_ENV = {
    "EXP", "STAGE", "SUBJ", "CKPT", "DATA_DIR", "OUTPUT_TAG", "TRAIN_ENTRY",
    "RESUME_FROM_CKPT", "RECON_PRECISION", "MASTER_PORT", "ZEBRA_ROOT",
    "STAGE1_CKPT", "ALLOW_DATA_RELOCATION", "SETUP_COMMAND", "WANDB_ROOT",
    "CUDA_VISIBLE_DEVICES", "SLURM_SUBMIT_DIR", "SLURM_GPUS_ON_NODE",
    "SLURM_JOB_GPUS", "SLURM_JOB_NUM_NODES", "SLURM_NNODES",
}


def option(argv, name):
    return argv[argv.index(name) + 1]


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="zebra launcher ")
        self.addCleanup(self.temp.cleanup)
        self.tmp = Path(self.temp.name).resolve()
        self.repo = self.tmp / "repository with spaces"
        self.repo.mkdir()
        for script in ("run.sh", "run_slurm.sh"):
            shutil.copy2(ROOT / script, self.repo / script)
        (self.repo / "train_zebra.py").touch()
        self.bin = self.tmp / "bin"
        self.bin.mkdir()
        self.record = self.tmp / "calls.jsonl"
        mock = "#!" + sys.executable + "\n" + '''import json, os, sys
from pathlib import Path
call = {"tool": Path(sys.argv[0]).name, "argv": sys.argv[1:],
        "cwd": os.getcwd(), "cuda": os.environ.get("CUDA_VISIBLE_DEVICES")}
with open(os.environ["ZEBRA_TEST_CALLS"], "a") as f:
    f.write(json.dumps(call) + "\\n")
needle = os.environ.get("ZEBRA_TEST_FAIL", "")
sys.exit(17 if needle and needle in " ".join(sys.argv[1:]) else 0)
'''
        for tool in ("accelerate", "python"):
            path = self.bin / tool
            path.write_text(mock)
            path.chmod(0o755)
        self.env = {k: v for k, v in os.environ.items() if k not in LAUNCH_ENV}
        self.env.update(PATH=str(self.bin) + os.pathsep + os.environ["PATH"],
                        ZEBRA_TEST_CALLS=str(self.record), MASTER_PORT="29517")

    def invoke(self, name="run.sh", args=None, env=None, script_path=None):
        run_env = self.env.copy()
        run_env.update(env or {})
        return subprocess.run(
            ["bash", str(script_path or self.repo / name), *(args or [])],
            cwd=self.tmp, env=run_env, text=True, capture_output=True, timeout=10,
        )

    def calls(self):
        if not self.record.exists():
            return []
        return [json.loads(line) for line in self.record.read_text().splitlines()]

    def test_help_without_arguments_or_training(self):
        for name in ("run.sh", "run_slurm.sh"):
            result = self.invoke(name, ["--help"])
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Usage:", result.stdout)
        self.assertEqual(self.calls(), [])

    def test_single_gpu_and_multiple_gpu_training(self):
        for gpu, count in (("0", "1"), ("1,3", "2")):
            with self.subTest(gpu=gpu):
                self.record.unlink(missing_ok=True)
                result = self.invoke(args=[gpu, "zebra", "12", "1", "last"])
                self.assertEqual(result.returncode, 0, result.stderr)
                calls = self.calls()
                self.assertEqual(len(calls), 2)
                for call in calls:
                    args = call["argv"]
                    self.assertEqual(call["tool"], "accelerate")
                    self.assertEqual(option(args, "--num_processes"), count)
                    self.assertEqual("--multi_gpu" in args, count != "1")
                    self.assertEqual(option(args, "--max_lr"), "1e-4")
                    self.assertEqual(option(args, "--batch_size"), "16")
                    self.assertEqual(option(args, "--num_epochs"), "50")
                    self.assertEqual(call["cwd"], str(self.repo))
                    self.assertEqual(call["cuda"], gpu)
                self.assertIn("--pretrain", calls[0]["argv"])
                self.assertNotIn("--pretrain", calls[1]["argv"])
                self.assertEqual(option(calls[1]["argv"], "--stage1_ckpt"), "brain_model")
                self.assertNotIn("--allow_data_relocation", calls[1]["argv"])

    def test_output_tag_is_distinct_from_checkpoint_selection(self):
        result = self.invoke(args=["0", "zebra", "34567", "2", "last"],
                             env={"OUTPUT_TAG": "review-v1", "DATA_DIR": "data with spaces"})
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 5)
        self.assertEqual([c["argv"][1] for c in calls], [
            "eval/recon.py", "eval/run_metrics.py", "eval/caption_keyframe.py",
            "eval/recon_enhance.py", "eval/run_metrics.py",
        ])
        self.assertEqual(option(calls[0]["argv"], "--ckpt"), "last")
        self.assertEqual(option(calls[0]["argv"], "--output_tag"), "review-v1")
        self.assertEqual(option(calls[0]["argv"], "--data_dir"), "data with spaces")
        for call in calls[1:]:
            self.assertEqual(option(call["argv"], "--ckpt"), "review-v1")
        self.assertEqual(option(calls[-1]["argv"], "--mode"), "enhance")

    def test_resume_and_relocation_are_forwarded_only_to_stage2(self):
        common = {"ALLOW_DATA_RELOCATION": "1", "STAGE1_CKPT": "brain_model_last"}
        result = self.invoke(args=["0", "zebra", "12", "1", "last"], env=common)
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertNotIn("--allow_data_relocation", calls[0]["argv"])
        self.assertIn("--allow_data_relocation", calls[1]["argv"])
        self.assertEqual(option(calls[1]["argv"], "--stage1_ckpt"), "brain_model_last")
        self.record.unlink()
        result = self.invoke(args=["0", "zebra", "2", "1", "last"],
                             env={**common, "RESUME_FROM_CKPT": "weights/prior with spaces.pth"})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(option(self.calls()[0]["argv"], "--resume_from_ckpt"),
                         "weights/prior with spaces.pth")

    def test_invalid_arguments_fail_before_running_commands(self):
        invalid = [[], ["0", "zebra", "1", "1", "last", "extra"],
                   ["x", "zebra", "1", "1", "last"],
                   ["0", "zebra", "8", "1", "last"],
                   ["0", "zebra", "1", "3", "last"],
                   ["0", "zebra", "1", "1", "1"],
                   ["0", "../zebra", "1", "1", "last"]]
        for args in invalid:
            with self.subTest(args=args):
                result = self.invoke(args=args)
                self.assertEqual(result.returncode, 2)
        self.assertEqual(self.calls(), [])
        self.assertFalse((self.repo / "EXP").exists())

    def test_training_failure_propagates_through_tee_and_stops_pipeline(self):
        result = self.invoke(args=["0", "zebra", "1234", "1", "last"],
                             env={"ZEBRA_TEST_FAIL": "--pretrain"})
        self.assertEqual(result.returncode, 17, result.stderr)
        self.assertEqual(len(self.calls()), 1)

    def test_slurm_spool_copy_uses_submit_directory_and_allocation(self):
        spool = self.tmp / "slurm spool"
        spool.mkdir()
        script = spool / "slurm_script"
        shutil.copy2(self.repo / "run_slurm.sh", script)
        result = self.invoke("run_slurm.sh", script_path=script, env={
            "SLURM_SUBMIT_DIR": str(self.repo), "SLURM_GPUS_ON_NODE": "2",
            "CUDA_VISIBLE_DEVICES": "5,7", "STAGE": "1234567", "OUTPUT_TAG": "slurm-check",
            "ALLOW_DATA_RELOCATION": "1",
        })
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.calls()
        self.assertEqual(len(calls), 7)
        for call in calls:
            self.assertEqual(call["cwd"], str(self.repo))
            self.assertEqual(call["cuda"], "5,7")
        for call in calls[:2]:
            self.assertIn("--multi_gpu", call["argv"])
            self.assertEqual(option(call["argv"], "--num_processes"), "2")
            self.assertEqual(option(call["argv"], "--max_lr"), "5e-5")
        self.assertNotIn("--allow_data_relocation", calls[0]["argv"])
        self.assertIn("--allow_data_relocation", calls[1]["argv"])
        self.assertEqual(option(calls[2]["argv"], "--ckpt"), "last")
        for call in calls[3:]:
            self.assertEqual(option(call["argv"], "--ckpt"), "slurm-check")
        self.assertFalse((spool / "EXP").exists())

    def test_slurm_explicit_root_and_single_gpu(self):
        result = self.invoke("run_slurm.sh", env={
            "ZEBRA_ROOT": str(self.repo), "SLURM_SUBMIT_DIR": str(self.tmp),
            "SLURM_GPUS_ON_NODE": "1", "STAGE": "1",
        })
        self.assertEqual(result.returncode, 0, result.stderr)
        args = self.calls()[0]["argv"]
        self.assertNotIn("--multi_gpu", args)
        self.assertEqual(option(args, "--num_processes"), "1")

    def test_slurm_invalid_root_fails_without_launch(self):
        result = self.invoke("run_slurm.sh", env={"SLURM_SUBMIT_DIR": str(self.tmp)})
        self.assertEqual(result.returncode, 2)
        self.assertIn("ZEBRA_ROOT", result.stderr)
        self.assertEqual(self.calls(), [])


if __name__ == "__main__":
    unittest.main()
