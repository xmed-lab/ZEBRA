"""Exercise checkpoint provenance checks without importing the GPU stack."""

import argparse
import ast
import os
from pathlib import Path
import unittest
import warnings


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "train_zebra.py"
TREE = ast.parse(SOURCE.read_text())


def load_metadata_validator():
    """Execute the actual stdlib-only helper, isolated from CUDA imports."""
    node = next(
        node for node in TREE.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "validate_stage1_metadata"
    )
    namespace = {"os": os, "warnings": warnings}
    module = ast.Module(body=[node], type_ignores=[])
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return namespace["validate_stage1_metadata"]


class CheckpointCompatibilityTests(unittest.TestCase):
    def setUp(self):
        self.validate = load_metadata_validator()
        self.current = str(ROOT / "NSD_fsLR")
        self.previous = "/previous/dataset-mount/NSD_fsLR"
        self.metadata = {
            "stage1_condition_supervision": "mixco_nce_v1",
            "data_dir": self.current,
        }

    def test_same_dataset_path_needs_no_opt_in(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.validate(self.metadata, self.current)
        self.assertEqual(caught, [])

    def test_relative_current_path_resolves_to_stored_absolute_path(self):
        self.validate(self.metadata, os.path.relpath(self.current))

    def test_changed_path_is_rejected_by_default_with_actionable_message(self):
        self.metadata["data_dir"] = self.previous
        with self.assertRaises(RuntimeError) as caught:
            self.validate(self.metadata, self.current)
        message = str(caught.exception)
        self.assertIn(self.previous, message)
        self.assertIn(self.current, message)
        self.assertIn("--allow_data_relocation", message)

    def test_explicit_relocation_reports_old_and_new_paths(self):
        self.metadata["data_dir"] = self.previous
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.validate(self.metadata, self.current, allow_data_relocation=True)
        self.assertEqual(len(caught), 1)
        self.assertIs(caught[0].category, RuntimeWarning)
        self.assertIn(self.previous, str(caught[0].message))
        self.assertIn(self.current, str(caught[0].message))

    def test_relocation_does_not_bypass_condition_supervision_check(self):
        self.metadata.pop("stage1_condition_supervision")
        self.metadata["data_dir"] = self.previous
        with self.assertRaisesRegex(RuntimeError, "condition supervision"):
            self.validate(self.metadata, self.current, allow_data_relocation=True)

    def test_legacy_opt_in_does_not_bypass_changed_path_check(self):
        self.metadata.pop("stage1_condition_supervision")
        self.metadata["data_dir"] = self.previous
        with self.assertRaisesRegex(RuntimeError, "data_dir"):
            self.validate(self.metadata, self.current, allow_untagged=True)

    def test_verified_legacy_checkpoint_without_metadata_remains_supported(self):
        self.validate({}, self.current, allow_untagged=True)

    def test_relocation_cli_requires_explicit_opt_in(self):
        argument = next(
            node for node in ast.walk(TREE)
            if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr == "add_argument"
            and node.value.args
            and isinstance(node.value.args[0], ast.Constant)
            and node.value.args[0].value == "--allow_data_relocation"
        )
        parser = argparse.ArgumentParser()
        module = ast.Module(body=[argument], type_ignores=[])
        exec(compile(module, str(SOURCE), "exec"), {"argparse": argparse, "parser": parser})
        self.assertFalse(parser.parse_args([]).allow_data_relocation)
        self.assertTrue(parser.parse_args(["--allow_data_relocation"]).allow_data_relocation)
        self.assertFalse(parser.parse_args(["--no-allow_data_relocation"]).allow_data_relocation)


if __name__ == "__main__":
    unittest.main()
