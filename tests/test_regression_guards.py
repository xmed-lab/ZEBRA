import ast
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]


class CorrectedBaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = (ROOT / "train_zebra.py").read_text()
        cls.model = (ROOT / "model" / "ZEBRA_Model.py").read_text()
        cls.utils = (ROOT / "utils.py").read_text()
        cls.dataset = (ROOT / "data_loader" / "dataset.py").read_text()
        cls.recon = (ROOT / "eval" / "recon.py").read_text()

    def test_training_uses_outer_model_for_ddp(self):
        self.assertIn("DistributedDataParallelKwargs(find_unused_parameters=True)", self.train)
        self.assertIn("mode='pretrain'", self.train)
        self.assertIn("mode='prior'", self.train)
        self.assertIn("accelerator.unwrap_model(model)", self.train)
        self.assertNotIn("model = model.module", self.train)

    def test_stage1_condition_supervision_and_gradient_layout(self):
        self.assertIn("loss_clip_vision_i", self.train)
        self.assertIn("args.invariant_clip_scale * loss_clip_vision_i", self.train)
        self.assertIn("invariant_source = brain_embed", self.model)
        self.assertIn("invariant_residual = brain_embed_i", self.model)
        self.assertNotIn("brain_embed.detach()", self.model)
        self.assertNotIn("brain_embed_i.detach()", self.model)
        self.assertIn("return_condition=False", self.model)
        self.assertIn("'clip_embed_i': clip_embed_i", self.model)

    def test_stage2_objective_and_freeze_contract(self):
        for component in (
            "loss_prior * 30",
            "loss_clip_vision * 0.5",
            "loss_clip_vision_s",
            "loss_image_cls_all * 0.5",
            "loss_image_cls",
            "loss_image_dis",
            "loss_clip_txt * 0.25",
            "loss_blurry * 0.5",
        ):
            self.assertIn(component, self.train)
        for module in (
            "model.backbone.fmri_encoder",
            "model.backbone.invariant_feature_blocks",
            "model.backbone.norm_i",
            "model.backbone.subj_classifier",
            "model.backbone.subj_discriminator",
            "model.backbone.decoder",
        ):
            self.assertIn(module, self.train)

    def test_validation_keeps_stage1_condition_metric_and_stage2_v454_metric(self):
        self.assertIn("condition_fwd_percent_correct", self.train)
        self.assertIn("condition_bwd_percent_correct", self.train)
        self.assertIn("condition_text_fwd_percent_correct", self.train)
        self.assertIn("np.mean(test_fwd_percent_correct)", self.train)
        self.assertIn("np.mean(test_bwd_percent_correct)", self.train)
        self.assertIn("np.mean(text_fwd_percent_correct)", self.train)
        self.assertNotIn("args.sample_eval_max", self.train)
        self.assertNotIn("sample_generator", self.train)
        self.assertNotIn("sample_fwd + sample_bwd", self.train)

    def test_bf16_and_data_contract(self):
        self.assertIn("data_type = torch.bfloat16", self.train)
        self.assertIn('mixed_precision="bf16"', self.train)
        self.assertIn("default='./NSD_fsLR'", self.train)
        self.assertIn("root_dir_nsd='./NSD_fsLR'", self.dataset)
        self.assertIn("torch.cuda.amp.autocast(dtype=torch.bfloat16)", self.recon)

    def test_checkpoint_and_resume_contract(self):
        self.assertIn("'compatibility': compatibility", self.train)
        self.assertIn("stage1_condition_supervision", self.train)
        self.assertIn('"--stage1_ckpt", type=str, default="brain_model"', self.train)
        self.assertIn('"--allow_untagged_stage1"', self.train)
        self.assertIn('"--resume_from_ckpt", type=str, default=None', self.train)
        self.assertIn("checkpoint['epoch'] + 1", self.train)
        for launcher in (ROOT / "run.sh", ROOT / "run_slurm.sh"):
            source = launcher.read_text()
            self.assertIn('RESUME_FROM_CKPT=${RESUME_FROM_CKPT:-""}', source)
            self.assertIn('resume_args=(--resume_from_ckpt "$RESUME_FROM_CKPT")', source)

    def test_source_hygiene(self):
        self.assertNotIn("wandb.login(" + "key=", self.train)
        self.assertIn("action=argparse.BooleanOptionalAction, default=False", self.train)
        cjk = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
        for path in ROOT.rglob("*"):
            if path.suffix in {".py", ".sh"}:
                self.assertIsNone(cjk.search(path.read_text()), str(path))

    def test_diagnostics_and_dataset_ids(self):
        self.assertIn("check_finite_tensors", self.train)
        self.assertIn("clip_grad_norm_or_raise", self.train)
        self.assertIn("retain_gradients", self.train)
        for key in ("dataset_index", "image_idx", "fmri_idx", "subject_idx"):
            self.assertIn(f'"{key}"', self.dataset)
        self.assertIn("Non-finite PixCorr", self.utils)

    def test_reconstruction_uses_local_model_and_bf16(self):
        self.assertIn("from model.ZEBRA_Model import", self.recon)
        self.assertIn("--data_dir", self.recon)
        self.assertIn("torch.cuda.amp.autocast(dtype=torch.bfloat16)", self.recon)
        self.assertNotIn("model_variants", self.recon)
        self.assertIn("prepare_blurry_autoencoder", self.recon)
        self.assertIn("all_blurryrecons", self.recon)
        self.assertIn("--blurry_recon", self.recon)

    def test_metrics_blends_saved_blurry_reconstruction(self):
        metrics = (ROOT / "eval" / "run_metrics.py").read_text()
        self.assertIn("all_blurryrecons", metrics)
        self.assertIn("all_recons * 0.7 + all_blurryrecons * 0.3", metrics)
        self.assertIn('"--use_blur"', metrics)

    def test_ddim_restores_v454_global_rng_path(self):
        ddim = self.model.split("def p_sample_loop_ddim", 1)[1].split("def p_sample_loop_ddpm", 1)[0]
        self.assertIn("def p_sample_loop_ddim(self, shape, text_cond, *, timesteps, eta=1., cond_scale=1.)", self.model)
        self.assertNotIn("generator", ddim)
        self.assertNotIn("generator=", self.recon)

    def test_public_release_paths_are_portable(self):
        self.assertIn("./pretrained_weights/fMRI2fMRI_UKB", self.model)
        self.assertNotIn("/" + "project/", self.model)
        for launcher in (ROOT / "run.sh", ROOT / "run_slurm.sh"):
            source = launcher.read_text()
            self.assertIn('DATA_DIR=${DATA_DIR:-"./NSD_fsLR"}', source)
            self.assertNotIn("explain" + "mllm", source)


class SyntaxTests(unittest.TestCase):
    def test_python_sources_parse(self):
        for path in (
            ROOT / "train_zebra.py",
            ROOT / "model" / "ZEBRA_Model.py",
            ROOT / "utils.py",
            ROOT / "data_loader" / "dataset.py",
            ROOT / "eval" / "recon.py",
        ):
            ast.parse(path.read_text())


if __name__ == "__main__":
    unittest.main()
