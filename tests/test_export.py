"""Path checks for the ONNX export. No cluster and no PyTorch."""

import tempfile
import unittest
from pathlib import Path

import export_onnx


class ExportLayoutTest(unittest.TestCase):
    def test_shard_dir_follows_the_manifest_name_when_data_is_remounted(self):
        root = Path(tempfile.mkdtemp())
        recorded = root / "shards" / "test"
        recorded.mkdir(parents=True)
        self.assertEqual(export_onnx.local_shard_dir(root, recorded), recorded)

        other = Path(tempfile.mkdtemp())
        moved = other / "shards" / "test"
        moved.mkdir(parents=True)
        self.assertEqual(
            export_onnx.local_shard_dir(other, "/data/shards/test"),
            moved,
        )

    def test_served_directory_is_not_the_checkpoint_directory(self):
        root = Path("/data")
        served = export_onnx.model_directory(root)
        self.assertEqual(served, Path("/data/models/rareplanes-resnet50"))
        self.assertNotEqual(served, Path("/data/models"))
        self.assertEqual(
            export_onnx.sample_directory(root),
            Path("/data/models/rareplanes-samples"),
        )


if __name__ == "__main__":
    unittest.main()
