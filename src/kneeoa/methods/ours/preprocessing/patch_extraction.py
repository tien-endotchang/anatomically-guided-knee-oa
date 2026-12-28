"""Shared V00/M00 image processing from Joint-KneeOA-Grading."""
import argparse
from pathlib import Path

import cv2
import numpy as np

PATCH_POINT_INDICES = np.concatenate([np.arange(9, 27), np.arange(44, 67)])
TARGET_PATCH_SIZE = (16, 16)
PATCH_AREA_PX = 100 * 100


def process_xray(img, cut_min=5, cut_max=99, multiplier=255):
    img = img.copy().astype(np.float64)
    lim1, lim2 = np.percentile(img, [cut_min, cut_max])
    img = np.clip(img, lim1, lim2)
    img -= lim1
    img /= img.max() if img.max() != 0 else 1.0
    img *= multiplier
    return img

def patchFromPoint(point, size):
    '''
    point : the landmark
    size  : half of the length of the box (square)
    '''
    topLeft = (int(point[0] - size), int(point[1] - size))
    botRight = (int(point[0] + size), int(point[1] + size))
    return topLeft, botRight

def crop_patch(image, topLeft, botRight):
    x1, y1 = topLeft[0], topLeft[1]
    x2, y2 = botRight[0], botRight[1]
    patch = image[y1:y2, x1:x2]  # Note: (y, x) order for slicing
    return patch

def create_patches_for_knee(processed_image, shapes, point_indices_to_use,
                            patch_half_width, target_size, horizontally_flip=False):
    """Create resized patches for one knee."""
    patches_collected = []
    successful_indices = []
    for point_i in point_indices_to_use:
        if point_i >= len(shapes):
            continue
        center = shapes[point_i]
        topLeft, botRight = patchFromPoint(center, size=patch_half_width)
        patch_raw = crop_patch(processed_image, topLeft, botRight)

        if patch_raw is not None and patch_raw.size > 0:
            resized_patch = cv2.resize(patch_raw, target_size, interpolation=cv2.INTER_AREA)
            if horizontally_flip:
                resized_patch = np.fliplr(resized_patch)
            patches_collected.append(resized_patch)
            successful_indices.append(point_i)
    return patches_collected, successful_indices


def parse_paths():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--images', required=True)
    parser.add_argument('--points', required=True)
    parser.add_argument('--labels', required=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    return args
