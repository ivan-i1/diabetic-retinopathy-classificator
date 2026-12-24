import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest

from gan_utils import denormalize, manifest_to_filename, normalize, save_image_grid

ROOT = os.path.dirname(os.path.abspath(__file__))


def test_normalize_covers_generator_tanh_range():
    pixels = np.array([0.0, 127.5, 255.0])
    np.testing.assert_allclose(normalize(pixels), [-1.0, 0.0, 1.0])


def test_denormalize_inverts_normalize_to_unit_range():
    pixels = np.array([0.0, 51.0, 255.0])
    np.testing.assert_allclose(denormalize(normalize(pixels)), pixels / 255.0)


@pytest.mark.parametrize('channels', [1, 3])
def test_saved_grid_shows_mid_gray_not_white(tmp_path, channels):
    # 0.0 in tanh space is mid gray.
    path = tmp_path / 'out' / 'grid.png'
    save_image_grid(np.zeros((1, 8, 8, channels), dtype='float32'), str(path))
    rendered = plt.imread(path)
    h, w = rendered.shape[:2]
    np.testing.assert_allclose(rendered[h // 2, w // 2, :3], 0.5, atol=0.01)


def test_manifest_names_all_resolve_to_images():
    with open(os.path.join(ROOT, 'MLImages/All64/metadata.csv')) as f:
        names = [row['Image name'] for row in csv.DictReader(f)]
    available = set(os.listdir(os.path.join(ROOT, 'MLImages/All64')))
    missing = [n for n in names if manifest_to_filename(n) not in available]
    assert names and not missing


def test_manifest_name_swaps_only_the_extension():
    assert manifest_to_filename('a_png.rf.123.jpg') == 'a_png.rf.123.jpg'
    assert manifest_to_filename('20051019_38557_0100_PP.tif') == '20051019_38557_0100_PP.jpg'
