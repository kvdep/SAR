import os
import sys
import json
import tempfile
import unittest
from pathlib import Path

CODE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "HTML Визуализация", "код"
)
EXPERIMENT_DIR = os.path.join(CODE_DIR, "experiments")
sys.path.insert(0, CODE_DIR)
sys.path.insert(0, EXPERIMENT_DIR)
import run_filter_ablation


class MerlinSourceValidationTests(unittest.TestCase):
    def _complete_rows(self):
        configs = run_filter_ablation._merlin_configs()
        return [
            {
                "scene_id": scene_id, "run_id": "source-1", "git_commit": "abc123",
                "scope": scope, "patch_size_requested": patch,
                "overlap_requested": overlap, "crop_px": crop, "run_status": "OK",
            }
            for scene_id in run_filter_ablation.SCENE_IDS
            for scope, patch, overlap, crop, _ in configs
        ]

    def test_complete_source_rows_keep_original_provenance(self):
        metadata = run_filter_ablation._validate_merlin_source_rows(self._complete_rows())
        self.assertEqual(metadata["run_id"], "source-1")
        self.assertEqual(metadata["git_commit"], "abc123")
        self.assertEqual(metadata["provenance"], [{"run_id": "source-1", "git_commit": "abc123"}])

    def test_mixed_provenance_and_skipped_rows_are_rejected(self):
        rows = self._complete_rows()
        rows[0]["run_id"] = "other-run"
        with self.assertRaises(ValueError):
            run_filter_ablation._validate_merlin_source_rows(rows)

        rows = self._complete_rows()
        rows[0]["run_status"] = "SKIPPED_TILE_LIMIT"
        with self.assertRaises(ValueError):
            run_filter_ablation._validate_merlin_source_rows(rows)

    def test_incomplete_or_mixed_commit_rows_are_rejected(self):
        rows = self._complete_rows()
        with self.assertRaises(ValueError):
            run_filter_ablation._validate_merlin_source_rows(rows[:-1])
        rows[-1]["git_commit"] = "different"
        with self.assertRaises(ValueError):
            run_filter_ablation._validate_merlin_source_rows(rows)

    def test_run_manifest_is_archived_and_latest_pointer_is_updated(self):
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "run"
            output_dir.mkdir()
            latest = Path(directory) / "latest_run.json"
            manifest = {"run_id": "run-1", "status": "complete"}
            run_filter_ablation._persist_manifest(str(output_dir), str(latest), manifest)
            self.assertEqual(json.loads((output_dir / "manifest.json").read_text(encoding="utf-8")), manifest)
            self.assertEqual(json.loads(latest.read_text(encoding="utf-8")), manifest)


if __name__ == "__main__":
    unittest.main()
