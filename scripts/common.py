"""
Shared helpers for the scripts in this folder (ROS-free: numpy, PIL, yaml).

    load_map(yaml_path)        -> dict with occupied points (meters), free-cell
                                  points, image, resolution, origin
    BallTreeNN(points)         -> sklearn BallTree with the same interface as
                                  KDTree / BruteForceNN (nearest_batch)
    make_nn(name, points)      -> build any of the structures by name
    scan_points_for_pose(...)  -> a scan as (N, 2) points in the base frame
"""

import os
import sys

import numpy as np
import yaml
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# the package uses flat imports (from icp import ...), so put its folder on the
# path. this lets the scripts run with plain python3, no colcon build needed.
sys.path.insert(0, os.path.join(REPO, "robot_localization"))

from kd_tree import KDTree                      # noqa: E402
from brute_force_nn import BruteForceNN         # noqa: E402
from map_utils import scan_to_points            # noqa: E402
from icp import make_transform, transform_points  # noqa: E402


def load_map(yaml_path):
    """
    reads a nav2 map yaml and its image.

    returns a dict:
        points       (M, 2) occupied cell centers in meters (map frame)
        free_points  (F, 2) free cell centers in meters
        image        the (H, W) image flipped so row 0 is the BOTTOM of the map
        resolution, origin (x, y)
    """

    with open(yaml_path) as f:
        meta = yaml.safe_load(f)

    image_path = meta["image"]
    if not os.path.isabs(image_path):
        image_path = os.path.join(os.path.dirname(os.path.abspath(yaml_path)),
                                  image_path)

    img = np.array(Image.open(image_path).convert("L"), dtype=float)

    # image row 0 is the TOP of the map but grid row 0 is the BOTTOM -> flip
    img = np.flipud(img)

    # probability of being occupied (negate: 0 means dark = occupied)
    if meta.get("negate", 0):
        occ = img / 255.0
    else:
        occ = (255.0 - img) / 255.0

    res = float(meta["resolution"])
    ox, oy = float(meta["origin"][0]), float(meta["origin"][1])

    def cells_to_points(mask):
        rows, cols = np.nonzero(mask)
        return np.column_stack([ox + (cols + 0.5) * res,
                                oy + (rows + 0.5) * res])

    occupied = occ > float(meta.get("occupied_thresh", 0.65))
    free = occ < float(meta.get("free_thresh", 0.25))

    return {"points": cells_to_points(occupied),
            "free_points": cells_to_points(free),
            "image": img, "resolution": res, "origin": (ox, oy)}


class BallTreeNN:
    """scikit-learn BallTree with the same interface as our KDTree."""

    def __init__(self, points):
        from sklearn.neighbors import BallTree
        self.points = np.asarray(points)
        self.tree = BallTree(self.points)

    def nearest_batch(self, queries):
        dist, idx = self.tree.query(np.asarray(queries), k=1)
        return idx[:, 0], dist[:, 0]


NN_STRUCTURES = {
    "kdtree": KDTree,
    "brute": BruteForceNN,
    "balltree": BallTreeNN,
}


def make_nn(name, points):
    return NN_STRUCTURES[name](points)


def scan_points_for_pose(ranges, data, step=1):
    """
    one scan as (N, 2) points in the BASE frame: converts the ranges to x y in
    the laser frame, then applies the laser mounting offset from the bag.
    """

    pts = scan_to_points(ranges, float(data["scan_angle_min"]),
                         float(data["scan_angle_increment"]),
                         float(data["scan_range_min"]),
                         float(data["scan_range_max"]), step=step)
    T_base_laser = make_transform(*data["laser_offset"])
    return transform_points(pts, T_base_laser)