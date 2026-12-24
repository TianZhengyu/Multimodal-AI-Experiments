import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from main import destination
from encoder import Encoder


class Tests(unittest.TestCase):
    def test_destination(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            source = root / "p.pdf"
            first = destination(root, "CV", source)
            first.parent.mkdir()
            first.touch()
            self.assertEqual(destination(root, "CV", first), first)
            self.assertEqual(destination(root, "CV", source).name, "p_1.pdf")
            with self.assertRaises(ValueError):
                destination(root, "..", source)

    def test_text(self):
        vectors = Encoder("paper").texts(["图像分类", "image classification", "playing the piano"])
        self.assertGreater(vectors[0] @ vectors[1], vectors[0] @ vectors[2])

    def test_clip(self):
        vectors = Encoder("prompt").texts(["猫", "cat"])
        self.assertEqual(vectors.shape, (2, 512))
        self.assertGreater(vectors[0] @ vectors[1], 0.99)


if __name__ == "__main__":
    unittest.main()
