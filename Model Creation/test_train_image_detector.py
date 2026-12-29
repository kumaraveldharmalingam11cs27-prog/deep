from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from train_image_detector import (
    FAKE_LABEL,
    REAL_LABEL,
    SplitImageDataset,
    binary_metrics,
)


class ImageDetectorTrainingTests(unittest.TestCase):
    def test_binary_metrics_exposes_fake_as_real_misses(self):
        metrics = binary_metrics(
            [REAL_LABEL, REAL_LABEL, FAKE_LABEL, FAKE_LABEL],
            [REAL_LABEL, FAKE_LABEL, REAL_LABEL, FAKE_LABEL],
        )

        self.assertEqual(metrics["false_real_count"], 1)
        self.assertEqual(metrics["false_fake_count"], 1)
        self.assertEqual(metrics["fake_recall"], 0.5)
        self.assertEqual(metrics["fake_f1"], 0.5)

    def test_dataset_reads_real_and_both_fake_categories(self):
        with TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory) / "train"
            samples = [
                ("real", "phone", "real.png"),
                ("fake", "ai_generated", "diffusion", "generated.png"),
                ("fake", "face_manipulated", "faceswap", "swapped.png"),
            ]
            for parts in samples:
                image_path = root.joinpath(*parts)
                image_path.parent.mkdir(parents=True, exist_ok=True)
                Image.new("RGB", (8, 8), color=(20, 40, 60)).save(image_path)

            dataset = SplitImageDataset(root)
            observed = {
                (label, fake_type, fake_source)
                for _path, label, fake_type, fake_source in dataset.records
            }

        self.assertEqual(
            observed,
            {
                (REAL_LABEL, "unspecified", "unspecified"),
                (FAKE_LABEL, "ai_generated", "diffusion"),
                (FAKE_LABEL, "face_manipulated", "faceswap"),
            },
        )


if __name__ == "__main__":
    unittest.main()
