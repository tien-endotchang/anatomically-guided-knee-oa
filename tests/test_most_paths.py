"""Baseline MOST inputs with explicit paths, legacy paths and existing caches."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from test_tiulpin2018 import write_dicom

from kneeoa.data.most_paths import most_sources
from kneeoa.methods.densenet_drs import preprocessing as dense
from kneeoa.methods.hcgn import preprocessing as hcgn
from kneeoa.methods.tiulpin2018 import preprocessing as t18
from kneeoa.methods.tiulpin2020 import preprocessing as t20


class MostSources(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.images = self.root / "scan files"
        self.points = self.root / "point files"
        self.images.mkdir()
        self.points.mkdir()
        self.direct = dict(MOST_IMAGES=str(self.images), MOST_POINTS=str(self.points))
        self.legacy = dict(MOST_ROOT=str(self.root))
        (self.root / "preprocess_Knee_Radiographs").symlink_to(self.images, target_is_directory=True)
        (self.root / "preprocess_Points_Knee_Radiographs").symlink_to(self.points, target_is_directory=True)

    def test_priority_and_partial_overrides(self):
        with patch.dict(os.environ, dict(self.direct, MOST_ROOT="unused"), clear=True):
            self.assertEqual(most_sources(), (self.images, self.points))
        for key in self.direct:
            with self.subTest(key=key), patch.dict(os.environ, self.legacy, clear=True):
                os.environ[key] = self.direct[key]
                with self.assertRaisesRegex(ValueError, "both MOST_IMAGES and MOST_POINTS"):
                    most_sources()
                os.environ.update(self.direct)
                os.environ[key] = str(self.root / "missing")
                with self.assertRaisesRegex(FileNotFoundError, key):
                    most_sources()
        with patch.dict(os.environ, {}, clear=True):
            pair = most_sources(default_root=self.root)
            self.assertEqual(tuple(p.resolve() for p in pair), (self.images, self.points))

    def test_same_rois_and_cache_validation_for_all_methods(self):
        rel = Path("M0001_VISIT/00001/PA10")
        for folder in (self.images, self.points):
            (folder / rel).mkdir(parents=True)
        write_dicom(self.images / rel / "study.dcm")
        for side, x in (("L", 300), ("R", 100)):
            xy = np.full((74, 2), (x, 100), dtype=float)
            xy[[12, 24, 47, 63]] += [[-30, -8], [30, -8], [-30, 8], [30, 8]]
            np.savetxt(self.points / rel / f"study_{side}.pts", xy, header="{", footer="}", comments="")
        data = ({"M0001_L": 3, "M0001_R": 1}, {"00001": "study"})
        for method in (hcgn, dense, t18, t20):
            with self.subTest(method=method.__name__):
                root = self.root / method.__name__
                old, new = root / "legacy", root / "explicit"
                with patch.dict(os.environ, self.legacy, clear=True):
                    original = method.ensure_cache(old, "most", *most_sources(old), *data)
                with patch.dict(os.environ, self.direct, clear=True):
                    current = method.ensure_cache(new, "most", *most_sources(new), *data)
                self.assertEqual(original, current)
                for name in ("manifest.json", "roi/M0001_L.png", "roi/M0001_R.png"):
                    self.assertEqual((old / name).read_bytes(), (new / name).read_bytes())
                # Rechecking complete caches needs no mounted raw directory.
                with patch.dict(os.environ, {"MOST_ROOT": str(root / "unmounted")}, clear=True):
                    self.assertEqual(method.ensure_cache(new, "most", *most_sources(new), *data), current)
                    (new / "roi/M0001_L.png").write_bytes(b"damaged")
                    with self.assertRaises(ValueError):
                        method.ensure_cache(new, "most", *most_sources(new), *data)
