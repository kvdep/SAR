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
        configs = [
            ("micro_crop_32px", patch, 0, run_filter_ablation.MICRO_CROP_SIZE)
            for patch in run_filter_ablation.MERLIN_MICRO_PATCHES
        ]
        configs += [
            ("small_crop_128px", patch, 0, run_filter_ablation.SMALL_CROP_SIZE)
            for patch in run_filter_ablation.MERLIN_SMALL_PATCHES
        ]
        configs += [
            ("full_scene", patch, int(patch * 0.125), 0)
            for patch in run_filter_ablation.MERLIN_FULL_PATCHES
        ]
        configs += [
            ("overlap_crop_512px", 256, overlap, run_filter_ablation.OVERLAP_CROP_SIZE)
            for overlap in run_filter_ablation.MERLIN_OVERLAPS
        ]
        return [
            {
                "scene_id": scene_id, "run_id": "source-1", "git_commit": "abc123",
                "scope": scope, "patch_size_requested": patch,
                "overlap_requested": overlap, "crop_px": crop,
            }
            for scene_id in run_filter_ablation.SCENE_IDS
            for scope, patch, overlap, crop in configs
        ]

    def test_complete_source_rows_keep_original_provenance(self):
        metadata = run_filter_ablation._validate_merlin_source_rows(self._complete_rows())
        self.assertEqual(metadata["run_id"], "source-1")
        self.assertEqual(metadata["git_commit"], "abc123")
        self.assertEqual(metadata["provenance"], [{"run_id": "source-1", "git_commit": "abc123"}])

    def test_legacy_sweep_and_multi_run_provenance_are_valid(self):
        rows = self._complete_rows()
        legacy_rows = [row for row in rows if row["scope"] != "micro_crop_32px"]
        legacy = run_filter_ablation._validate_merlin_source_rows(legacy_rows)
        self.assertEqual(legacy["provenance"], [{"run_id": "source-1", "git_commit": "abc123"}])

        for row in rows:
            if row["scope"] == "micro_crop_32px":
                row["run_id"] = "micro-run"
                row["git_commit"] = "def456"
        merged = run_filter_ablation._validate_merlin_source_rows(rows)
        self.assertEqual(merged["provenance"], [
            {"run_id": "micro-run", "git_commit": "def456"},
            {"run_id": "source-1", "git_commit": "abc123"},
        ])

    def test_incomplete_or_mixed_source_rows_are_rejected(self):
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
