"""Checks that do not need a GPU, a cluster, or the training image."""

import json
import tempfile
import unittest
from pathlib import Path

import gpu_sample
import prepare_rareplanes
import submit_trainjob
from rareplanes_classes import CLASSES, aircraft_taxonomy, classify_make, interior_box, makes_by_class


class GpuMetricsTest(unittest.TestCase):
    def test_parse_nvidia_smi_line(self):
        row = gpu_sample.parse_line("0, 87, 4096", 1000)
        self.assertEqual(row["gpu"], 0)
        self.assertEqual(row["utilization_percentage"], 87.0)
        self.assertEqual(row["memory_usage_megabytes"], round(4096 * 1024 * 1024 / 1e6, 1))
        self.assertIsNone(gpu_sample.parse_line("0, [N/A], 10", 1000))

    def test_metric_names_match_mlflow_system_metrics(self):
        root = Path(tempfile.mkdtemp())
        (root / "gpu-train-node-0.jsonl").write_text(
            json.dumps(
                {
                    "timestamp": 111,
                    "gpu": 0,
                    "utilization_percentage": 99.0,
                    "memory_usage_megabytes": 7043.3,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        (root / "gpu-eval-node-0.jsonl").write_text(
            json.dumps(
                {
                    "timestamp": 222,
                    "gpu": 0,
                    "utilization_percentage": 1.0,
                    "memory_usage_megabytes": 1.0,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        rows = submit_trainjob.gpu_metric_batch(root, "train")
        self.assertEqual(
            [row[0] for row in rows],
            [
                "system/node_0/gpu_0_utilization_percentage",
                "system/node_0/gpu_0_memory_usage_megabytes",
            ],
        )
        self.assertEqual(submit_trainjob.gpu_metric_batch(root, "eval")[0][1], 1.0)


class RarePlanesClassTest(unittest.TestCase):
    def test_known_makes_cover_the_seven_classes(self):
        self.assertEqual(classify_make("Cessna_172"), "small_single_prop")
        self.assertEqual(classify_make("Cessna_310"), "small_multi_prop")
        self.assertEqual(classify_make("Bombardier_Learjet"), "small_jet")
        self.assertEqual(classify_make("ATR_ATR-72"), "medium_prop")
        self.assertEqual(classify_make("Boeing_737"), "medium_twin_jet")
        self.assertEqual(classify_make("Boeing_777-300"), "large_twin_jet")
        self.assertEqual(classify_make("Airbus_A380"), "large_quad_jet")
        self.assertEqual(classify_make("Boeing_727"), "excluded")
        self.assertEqual(classify_make("Not_A_Plane"), "unknown")
        self.assertEqual(len(CLASSES), 7)

    def test_border_and_tiny_boxes_are_rejected(self):
        self.assertTrue(interior_box(10, 10, 40, 40, 100, 100))
        self.assertFalse(interior_box(0, 10, 40, 40, 100, 100))
        self.assertFalse(interior_box(10, 10, 99, 40, 100, 100))
        self.assertFalse(interior_box(10, 10, 17, 40, 100, 100))

    def test_crops_from_one_image_stay_in_one_split(self):
        images = []
        for class_id in range(2):
            for index in range(6):
                images.append(
                    {
                        "stem": f"class-{class_id}-{index}",
                        "boxes": [
                            {
                                "class_id": class_id,
                                "xmin": 10,
                                "ymin": 10,
                                "xmax": 40,
                                "ymax": 40,
                            }
                        ]
                        * 2,
                    }
                )
        images.append(
            {
                "stem": "shared",
                "boxes": [
                    {"class_id": 0, "xmin": 10, "ymin": 10, "xmax": 40, "ymax": 40},
                    {"class_id": 1, "xmin": 12, "ymin": 12, "xmax": 42, "ymax": 42},
                ],
            }
        )
        train, test = prepare_rareplanes.select_splits(images, 2, 2, 1, 17, ["a", "b"])
        train_stems = {sample["stem"] for sample in train}
        test_stems = {sample["stem"] for sample in test}
        self.assertTrue(train_stems.isdisjoint(test_stems))
        for class_id in range(2):
            self.assertEqual(sum(sample["class_id"] == class_id for sample in train), 2)
            self.assertEqual(sum(sample["class_id"] == class_id for sample in test), 1)

    def test_shard_layout_gives_each_gpu_the_same_count(self):
        per_shard, n_shards, kept = prepare_rareplanes.even_shard_layout(35000, 2000)
        self.assertEqual(per_shard * n_shards, kept)
        self.assertEqual(n_shards % 2, 0)
        self.assertLessEqual(per_shard, 2000)
        per_shard, n_shards, kept = prepare_rareplanes.even_shard_layout(3500, 2000)
        self.assertEqual(per_shard * n_shards, kept)
        self.assertEqual(n_shards % 2, 0)

    def test_short_class_refuses_to_prepare(self):
        with self.assertRaises(SystemExit):
            prepare_rareplanes.require_kept({"small_single_prop": 10}, 5500)

    def test_stamp_skips_a_second_prepare(self):
        root = Path(tempfile.mkdtemp())
        shard_dir = root / "shards"
        work_dir = root / "work"
        weights = root / "resnet50-imagenet.pth"
        weights.write_bytes(b"weights")
        for split in ("train", "test"):
            folder = shard_dir / split
            folder.mkdir(parents=True)
            (folder / "shard-000000.tar").write_bytes(b"tar")
            (folder / "shard-000001.tar").write_bytes(b"tar")
        manifest = {
            "classes": list(CLASSES),
            "num_classes": 7,
            "image_count": 4,
            "train": {
                "shard_dir": str(shard_dir / "train"),
                "shards": ["shard-000000.tar", "shard-000001.tar"],
                "image_count": 2,
                "shard_count": 2,
            },
            "test": {
                "shard_dir": str(shard_dir / "test"),
                "shards": ["shard-000000.tar", "shard-000001.tar"],
                "image_count": 2,
                "shard_count": 2,
            },
        }
        (shard_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        config = {
            "shard_dir": str(shard_dir),
            "work_dir": str(work_dir),
            "weights": str(weights),
            "manifest": str(root / "artifact.json"),
            "train_per_class": 5000,
            "test_per_class": 500,
            "minimum_kept": 5500,
            "seed": 17,
            "images_per_shard": 2000,
        }
        prepare_rareplanes.write_json(
            work_dir / "stamp.json",
            {
                "rules": prepare_rareplanes.RULES,
                "seed": 17,
                "train_per_class": 5000,
                "test_per_class": 500,
                "classes": list(CLASSES),
                "shard_dir": str(shard_dir),
                "weights": str(weights),
            },
        )
        previous_minimum = prepare_rareplanes.WEIGHT_BYTES
        prepare_rareplanes.WEIGHT_BYTES = 4

        def fail_download(*_args, **_kwargs):
            raise AssertionError("prepare tried to download")

        previous_list = prepare_rareplanes.list_keys
        prepare_rareplanes.list_keys = fail_download
        try:
            first = prepare_rareplanes.prepare(config)
            second = prepare_rareplanes.prepare(config)
        finally:
            prepare_rareplanes.WEIGHT_BYTES = previous_minimum
            prepare_rareplanes.list_keys = previous_list
        self.assertEqual(first["image_count"], 4)
        self.assertEqual(second["image_count"], 4)
        self.assertTrue((root / "artifact.json").is_file())
        self.assertFalse(prepare_rareplanes.stamp_matches(prepare_rareplanes.read_stamp(work_dir / "stamp.json"), {**config, "seed": 99}))


class AircraftTaxonomyTest(unittest.TestCase):
    def test_every_make_is_predicted_or_excluded(self):
        grouped, excluded = makes_by_class()
        assigned = [make for names in grouped.values() for make in names]
        self.assertEqual(sorted(assigned + excluded), sorted(rareplanes_makes()))
        self.assertIn("Cessna_172", grouped["small_single_prop"])
        self.assertIn("Cessna_310", grouped["small_multi_prop"])
        self.assertIn("LockheedCorp_L-1011-TriStar", excluded)
        self.assertNotIn("LockheedCorp_L-1011-TriStar", assigned)

    def test_catalog_matches_the_class_rules(self):
        catalog = aircraft_taxonomy()
        self.assertEqual([row["class"] for row in catalog["classes"]], list(CLASSES))
        small_jet = next(row for row in catalog["classes"] if row["class"] == "small_jet")
        self.assertEqual(small_jet["attributes"]["propulsion"], "jet")
        self.assertEqual(small_jet["attributes"]["faa_wingspan_class"], "1")
        self.assertIn("Bombardier_Learjet", small_jet["possible_makes"])


def rareplanes_makes():
    from rareplanes_classes import MAKES

    return list(MAKES)


if __name__ == "__main__":
    unittest.main()
