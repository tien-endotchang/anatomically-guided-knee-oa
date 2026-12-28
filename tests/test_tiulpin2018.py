import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import h5py
import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from kneeoa.methods.tiulpin2018.preprocessing import ensure_cache, prepare, validate
from kneeoa.methods.tiulpin2018.roi import bilateral, extract, orientation, patch_pair, read_xray
from kneeoa.methods.tiulpin2018.sources import cohort


def write_dicom(path):
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    meta.MediaStorageSOPInstanceUID = generate_uid()
    meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds = FileDataset(str(path), {}, file_meta=meta, preamble=bytes(128))
    ds.Rows, ds.Columns = 200, 400
    ds.ImagerPixelSpacing = [1, 1]
    ds.PixelSpacing = [.5, .5]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = 'MONOCHROME1'
    ds.BitsStored = ds.BitsAllocated = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = np.tile(np.arange(400, dtype='<u2'), (200, 1)).tobytes()
    ds.save_as(path)


def write_points(path, centers):
    rows = [f'{x+i%2} {100+i%2}' for x in centers for i in range(74)]
    path.write_text('{\n' + '\n'.join(rows) + '\n}\n')


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.images = self.root/'images'
        self.points = self.root/'points'
        self.out = self.root/'cache'
        self.images.mkdir()
        self.points.mkdir()

    def test_pair_and_training_geometry(self):
        roi = np.tile(np.arange(350, dtype=np.uint16)*150, (350, 1))
        pair = patch_pair(roi)
        self.assertEqual(pair.shape, (2, 128, 128))
        self.assertEqual(pair.dtype, np.uint8)
        expected = np.uint8(255*(roi.astype(float)/65535))
        np.testing.assert_array_equal(pair[0], expected[125:253, 25:153])
        np.testing.assert_array_equal(pair[1], expected[125:253, 197:325][:, ::-1])
        np.testing.assert_array_equal(patch_pair(roi, random.Random(42)), patch_pair(roi, random.Random(42)))
        with self.assertRaises(ValueError):
            patch_pair(np.zeros((310, 310), dtype=np.uint8))

    def test_display_direction_padding_and_spacing(self):
        path = self.images/'a.dcm'
        write_dicom(path)
        image, source = read_xray(path)
        self.assertEqual(source['spacing_tag'], 'ImagerPixelSpacing')
        self.assertGreater(image[100, 50], image[100, 350])
        xy = np.array([[28, 90], [32, 110]])
        right, geometry = extract(image, xy, [1, 1], 'R')
        left, _ = extract(image, xy, [1, 1], 'L')
        self.assertEqual(geometry['pad_ltrb'], [40, 0, 0, 0])
        np.testing.assert_array_equal(left, right[:, ::-1])

    def test_malformed_imager_spacing(self):
        ds = unittest.mock.MagicMock()
        ds.PhotometricInterpretation = 'MONOCHROME2'
        ds.pixel_array = np.arange(100).reshape(10, 10)
        tags = {'ImagerPixelSpacing': '0.102 0.102', 'PixelSpacing': [.102, .102]}
        ds.get.side_effect = tags.get
        with patch('pydicom.dcmread', return_value=ds):
            _, source = read_xray('sample')
            self.assertEqual(source['spacing_tag'], 'PixelSpacing')
            self.assertEqual(source['spacing_mm'], [.102, .102])
            del tags['PixelSpacing']
            with self.assertRaisesRegex(ValueError, 'spacing'):
                read_xray('sample')

    def test_oai_fail_closed(self):
        labels = {'123_L': 1, '123_R': 2}
        write_points(self.points/'123.pts', [300, 100])
        with self.assertRaisesRegex(ValueError, 'source errors'):
            prepare(self.out, 'oai', self.images, self.points, labels, None)
        self.assertFalse((self.out/'verified.json').exists())
        write_dicom(self.images/'123.dcm')
        out = self.root/'sample'
        prepare(out, 'oai', self.images, self.points, labels, None, sample=True)
        with self.assertRaises(ValueError):
            validate(out, 'oai', labels)
        with self.assertRaises(FileExistsError):
            prepare(out, 'oai', self.images, self.points, labels, None)
        (out/'roi/123_L.png').write_bytes((out/'roi/123_R.png').read_bytes())
        with self.assertRaisesRegex(ValueError, 'Corrupt ROI'):
            validate(out, 'oai', labels, sample=True)

    def test_retry_legacy_incomplete_cache(self):
        args = self.out, 'oai', self.images, self.points, {'123_L': 1}, None
        self.out.mkdir()
        (self.out/'failures.json').write_text('{"123": "earlier error"}')
        with self.assertRaisesRegex(ValueError, 'incomplete cache'):
            ensure_cache(*args, allow_build=False)
        with self.assertRaisesRegex(ValueError, 'source errors'):
            ensure_cache(*args)
        self.assertFalse(self.out.exists())
        old = next(self.root.glob('cache-incomplete-*/cache/failures.json'))
        self.assertIn('earlier error', old.read_text())
        failed = next(self.root.glob('cache-build-*/cache/failures.json'))
        self.assertIn('found 0', failed.read_text())
        write_points(self.points/'123.pts', [300, 100])
        write_dicom(self.images/'123.dcm')
        report = ensure_cache(*args)
        self.assertEqual(report['knees'], 1)
        self.assertTrue((self.out/'verified.json').exists())
        with patch('kneeoa.methods.tiulpin2018.preprocessing.prepare', side_effect=AssertionError):
            self.assertEqual(ensure_cache(*args, allow_build=False), report)
            (self.out/'manifest.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                ensure_cache(*args)
            (self.out/'summary.json').unlink()
            with self.assertRaisesRegex(ValueError, 'damaged'):
                ensure_cache(*args)

    def test_interrupted_build_is_not_published(self):
        args = self.out, 'most', self.images, self.points, {'123_L': 1}, None
        write_points(self.points/'123.pts', [300, 100])
        write_dicom(self.images/'123.dcm')
        with patch('kneeoa.methods.tiulpin2018.preprocessing.read_xray', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                ensure_cache(*args)
        self.assertFalse(self.out.exists())
        self.assertEqual(ensure_cache(*args)['knees'], 1)

    def test_landmark_conflict(self):
        write_points(self.points/'123.pts', [100, 300])
        self.assertEqual(orientation(bilateral(self.points/'123')), 'reversed_x')
        write_points(self.points/'123_L.pts', [300])
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            bilateral(self.points/'123')

    def test_most_h5_and_view_selection(self):
        h5 = self.root/'reference.h5'
        with h5py.File(h5, 'w') as h:
            h['subject_ids'] = ['00001']
            h['image_ids'] = ['123_clean']
            h.create_group('M0001_L')['kl_grade'] = [4]
            h.create_group('M0001_R')['kl_grade'] = [-999]
        with self.assertRaisesRegex(ValueError, 'frozen cohort'):
            cohort('most', h5)
        with patch('kneeoa.methods.tiulpin2018.sources.verify'):
            labels, records = cohort('most', h5)
        for view in ('PA05', 'PA10'):
            rel = Path('M0001_VISIT/00001')/view
            (self.points/rel).mkdir(parents=True)
            (self.images/rel).mkdir(parents=True)
            for side, x in [('L', 300), ('R', 100)]:
                write_points(self.points/rel/f'123_clean_{side}.pts', [x])
        write_dicom(self.images/rel/'123_clean.dcm')
        result = prepare(self.out, 'most', self.images, self.points, labels, records)
        self.assertEqual(result['knees'], 1)
        row = json.loads((self.out/'manifest.json').read_text())['M0001_L']
        self.assertIn('PA10', row['source'])
        self.assertTrue(row['flipped'])
        self.assertEqual(row['kl'], 4)
        self.assertEqual(cv2.imread(str(self.out/'roi/M0001_L.png'), -1).dtype, np.uint16)

    def test_inventory(self):
        from kneeoa.methods.tiulpin2018.inventory import legacy_pngs, oai_landmarks
        for folder in ['0', 'other']:
            (self.images/folder).mkdir()
            cv2.imwrite(str(self.images/folder/'M0001_A_00_R.png'), np.zeros((310, 310), np.uint8))
        summary, issues = legacy_pngs(self.images, 'most', {'M0001_R': 0, 'M0001_L': 3})
        self.assertEqual(summary['formats']['(310, 310) uint8'], 2)
        self.assertEqual(issues['missing'], ['M0001_L'])
        self.assertEqual(issues['duplicate'], ['M0001_R'])
        self.assertEqual(len(issues['wrong_folder']), 1)
        write_points(self.points/'123.pts', [100, 100])
        summary, issues = oai_landmarks(self.points, {'123_R': 1, '123_L': 2})
        self.assertEqual(summary['subjects'], 1)
        self.assertEqual(issues['123'], 'overlap_x')
