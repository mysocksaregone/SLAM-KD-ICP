"""Lets the tests use the package's flat imports (import icp, import kd_tree)."""

import os
import sys

PACKAGE_DIR = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "robot_localization")

if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)