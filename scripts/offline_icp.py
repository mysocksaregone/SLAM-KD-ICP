"""
Run ICP offline on extracted bag data -- tune parameters without ROS.
    python3 scripts/offline_icp.py data/take1.npz maps/mac_1st_floor_final.yaml

WHAT TO WRITE
    - Load the map: read the yaml (resolution, origin, image), load the .pgm
      with matplotlib/PIL, convert to occupied points in meters. Careful: the
      image's row 0 is the TOP of the map, while the OccupancyGrid's row 0 is
      the BOTTOM -- flip vertically (np.flipud) before converting.
    - Build your KDTree on the map points.
    - Load the .npz from extract_bag.py.
    - Pick an initial pose for the first scan (find it by hand once, e.g.
      read it off RViz after using 2D Pose Estimate).
    - For each scan: initial guess = last correction applied to the odom
      pose, run icp(), store the result.
    - Plots (save to results/):
        * one scan before vs after alignment, overlaid on the map
        * odom-only path vs ICP path over the map
        * ICP mean error / iterations per scan (spikes = failure cases)
    - Expose params (max_corr_dist, max_iters, tol, downsampling) at the
      top so they're easy to tune.
"""
"""
Run ICP offline on extracted bag data -- tune parameters without ROS.

    python3 scripts/offline_icp.py data/take1.npz maps/mac_1st_floor_final.yaml
    python3 scripts/offline_icp.py data/take1.npz maps/mac_1st_floor_final.yaml \
        --init 12.3 -4.5 1.57          # start pose (x y theta) in the map

The bag does not start at the map origin, so ICP needs a starting pose.
Live, you give it with RViz "2D Pose Estimate". Here, pass --init, or leave it
out and find_start_pose() will search the map for it.

Outputs, saved in results/ (<name> is the npz file name, e.g. take1):
    <name>_paths.png        odometry-only path vs ICP path over the map
    <name>_scan.png         one scan before and after ICP
    <name>_diagnostics.png  error, iterations, time per scan
    <name>_run.npz          per-scan results (used by benchmark.py)
"""

import argparse
import os
import time

import numpy as np

import matplotlib
matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402

from common import REPO, load_map, make_nn, scan_points_for_pose  # noqa: E402
from icp import (icp, make_transform, transform_points,  # noqa: E402
                 transform_to_xytheta)

STEP = 3                 # use every 3rd laser beam (faster, a bit less exact)
MAX_ITERS = 30           # most ICP iterations per scan
TOL = 1e-4               # ICP stops when a step is smaller than this
MAX_CORR_DIST = 0.5      # meters; farther matches are ignored as outliers
MIN_INLIERS = 10         # need at least this many matches to trust a result
MAX_ACCEPT_ERROR = 0.10  # meters; only used with --accept error


def find_start_pose(map_data, scan_points, nn):
    """
    Searches the map for where the first scan fits best.

    Step 1: try many candidate poses (x, y, heading) in the map's open space.
            Score each one by counting how many scan points land within 10 cm
            of a wall.
    Step 2: take the best few candidates and polish them with ICP.
    Step 3: keep the one with the most matches and the lowest error.
    """

    from scipy.spatial import cKDTree
    wall_tree = cKDTree(map_data["points"])   # fast lookup, used only here

    # candidate positions: open cells, keeping about one per 0.4 m x 0.4 m
    cells = map_data["free_points"]
    squares = np.floor(cells / 0.4).astype(int)
    _, keep = np.unique(squares, axis=0, return_index=True)
    candidates = cells[keep]

    # use about 60 scan points so the search stays quick
    few_points = scan_points[::max(1, len(scan_points) // 60)]

    headings = np.linspace(-np.pi, np.pi, 36, endpoint=False)
    scores = np.zeros((len(candidates), len(headings)))

    for h, heading in enumerate(headings):
        # rotate the scan points to this heading
        c, s = np.cos(heading), np.sin(heading)
        rotated = few_points @ np.array([[c, -s], [s, c]]).T

        # put the rotated scan at every candidate position at once
        # shape: (num candidates, num scan points, 2)
        placed = candidates[:, None, :] + rotated[None, :, :]

        # distance from each placed point to its closest wall (max 0.1 m)
        dist, _ = wall_tree.query(placed.reshape(-1, 2),
                                  distance_upper_bound=0.1)

        # count the points that found a wall within 10 cm
        close = (dist < 0.1).reshape(len(candidates), len(few_points))
        scores[:, h] = close.sum(axis=1)

    # indices of the 5 highest scores
    best_five = np.argsort(scores.ravel())[::-1][:5]

    best_quality = -1.0
    best_pose = None
    for flat_index in best_five:
        i, h = np.unravel_index(flat_index, scores.shape)
        start = make_transform(candidates[i, 0], candidates[i, 1], headings[h])

        T, info = icp(scan_points, nn, map_data["points"], start,
                      MAX_ITERS, TOL, MAX_CORR_DIST)
        if info["mean_error"] is None:
            continue

        # many matches and a small error is good
        quality = info["num_inliers"] / (info["mean_error"] + 0.02)
        if quality > best_quality:
            best_quality = quality
            best_pose = transform_to_xytheta(T)

    if best_pose is None:
        raise RuntimeError("could not find a start pose; pass --init x y theta")

    x, y, theta = best_pose
    print("start pose found: x=%.2f y=%.2f theta=%.2f" % (x, y, theta))
    return best_pose


def accept_result(info, mode):

    if info["num_inliers"] < MIN_INLIERS:
        return False

    if mode == "converged":      # same rule as the live node
        return bool(info["converged"])

    # mode == "error": accept whenever the match is close enough
    return info["mean_error"] is not None and \
        info["mean_error"] <= MAX_ACCEPT_ERROR


def run_icp_over_bag(data, map_data, nn, start_pose, accept_mode, max_scans):
    """
    Goes through the scans one by one, like the live node does.

    Odometry gives a pose in the "odom" frame. T_map_odom is the
    correction that turns it into a pose in the "map" frame. After each good
    ICP result we update that correction, so drift gets fixed over time.
    """

    num_scans = len(data["scan_times"])
    if max_scans:
        num_scans = min(num_scans, max_scans)

    odom = data["scan_odom_xytheta"]   # odometry pose at each scan time

    # first correction: makes the first odometry pose land on the start pose
    T_odom_base_first = make_transform(*odom[0])
    T_map_odom = make_transform(*start_pose) @ np.linalg.inv(T_odom_base_first)
    T_map_odom_first = T_map_odom.copy()   # the "odometry only" path keeps it

    # one list per thing we record; one entry is added per scan
    results = {name: [] for name in [
        "guess", "icp", "odom_only", "accepted", "converged",
        "iterations", "mean_error", "inliers", "time_ms"]}

    for s in range(num_scans):
        T_odom_base = make_transform(*odom[s])

        # where odometry (plus the current correction) says the robot is
        guess = T_map_odom @ T_odom_base

        # this scan as points in the robot's frame
        points = scan_points_for_pose(data["scan_ranges"][s], data, step=STEP)

        # run ICP and time it
        t0 = time.perf_counter()
        T_icp, info = icp(points, nn, map_data["points"], guess,
                          MAX_ITERS, TOL, MAX_CORR_DIST)
        time_ms = (time.perf_counter() - t0) * 1000.0

        accepted = accept_result(info, accept_mode)
        if accepted:
            # trust ICP: update the correction so it carries to later scans
            T_map_odom = T_icp @ np.linalg.inv(T_odom_base)
            pose = T_icp
        else:
            # don't trust it: keep the old correction and the odometry guess
            pose = guess

        results["guess"].append(guess)
        results["icp"].append(pose)
        results["odom_only"].append(T_map_odom_first @ T_odom_base)
        results["accepted"].append(accepted)
        results["converged"].append(info["converged"])
        results["iterations"].append(info["iterations"])
        results["mean_error"].append(
            np.nan if info["mean_error"] is None else info["mean_error"])
        results["inliers"].append(info["num_inliers"])
        results["time_ms"].append(time_ms)

        if s % 50 == 0:
            print("scan %d of %d: %d iterations, %d matches, %.0f ms"
                  % (s, num_scans, info["iterations"], info["num_inliers"],
                     time_ms))

    # turn each list into a numpy array so it can be saved and plotted
    return {name: np.array(values) for name, values in results.items()}


def draw_map(ax, map_data, xlim=None, ylim=None):
    """draws the map image with axes in meters."""

    height, width = map_data["image"].shape
    res = map_data["resolution"]
    x0, y0 = map_data["origin"]

    ax.imshow(map_data["image"], cmap="gray", origin="lower", vmin=0, vmax=255,
              extent=[x0, x0 + width * res, y0, y0 + height * res])
    if xlim:
        ax.set_xlim(*xlim)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")


def plot_paths(results, map_data, path, name):
    """odometry-only path vs ICP path, drawn on the map."""

    # a pose matrix T has x in T[0, 2] and y in T[1, 2]
    odom_x, odom_y = results["odom_only"][:, 0, 2], results["odom_only"][:, 1, 2]
    icp_x, icp_y = results["icp"][:, 0, 2], results["icp"][:, 1, 2]

    # zoom the plot to where the robot went, plus 5 m around it
    all_x = np.concatenate([odom_x, icp_x])
    all_y = np.concatenate([odom_y, icp_y])
    xlim = (all_x.min() - 5, all_x.max() + 5)
    ylim = (all_y.min() - 5, all_y.max() + 5)

    fig, ax = plt.subplots(figsize=(8, 8))
    draw_map(ax, map_data, xlim, ylim)
    ax.plot(odom_x, odom_y, color="tab:red", label="odometry only")
    ax.plot(icp_x, icp_y, color="tab:green", label="ICP corrected")
    ax.plot(icp_x[0], icp_y[0], "o", color="tab:blue", label="start")
    ax.set_title("%s: odometry vs ICP path" % name)
    ax.legend(loc="upper right")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_one_scan(results, data, map_data, path, name):
    """one scan drawn on the map before and after ICP."""

    # pick the scan where ICP changed the position the most
    moved = np.linalg.norm(
        results["icp"][:, :2, 2] - results["guess"][:, :2, 2], axis=1)
    s = int(np.argmax(moved))

    points = scan_points_for_pose(data["scan_ranges"][s], data, step=1)
    before = transform_points(points, results["guess"][s])
    after = transform_points(points, results["icp"][s])

    # center the view on the robot, 8 m in each direction
    cx, cy = results["icp"][s][0, 2], results["icp"][s][1, 2]
    xlim, ylim = (cx - 8, cx + 8), (cy - 8, cy + 8)

    # map points that are inside the view
    walls = map_data["points"]
    inside = (np.abs(walls[:, 0] - cx) < 8) & (np.abs(walls[:, 1] - cy) < 8)
    walls = walls[inside]

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, scan, title in [(axes[0], before, "before ICP"),
                            (axes[1], after, "after ICP")]:
        draw_map(ax, map_data, xlim, ylim)
        ax.plot(walls[:, 0], walls[:, 1], ".", color="tab:blue", ms=1.5,
                label="map walls")
        ax.plot(scan[:, 0], scan[:, 1], ".", color="tab:red", ms=3,
                label="scan")
        ax.set_title("%s, scan %d: %s" % (name, s, title))
        ax.legend(loc="upper right")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_diagnostics(results, path, name):
    """error, iterations and time for every scan. spikes = trouble spots."""

    scan_number = np.arange(len(results["time_ms"]))

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(scan_number, results["mean_error"])
    axes[0].set_ylabel("mean error (m)")
    axes[1].plot(scan_number, results["iterations"])
    axes[1].set_ylabel("iterations")
    axes[2].plot(scan_number, results["time_ms"])
    axes[2].set_ylabel("ICP time (ms)")
    axes[2].set_xlabel("scan number")
    axes[0].set_title("%s: ICP diagnostics" % name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Run ICP on extracted bag data")
    parser.add_argument("npz", help="data file from extract_bag.py")
    parser.add_argument("map_yaml", help="the map's .yaml file")
    parser.add_argument("--init", nargs=3, type=float, metavar=("X", "Y", "TH"),
                        help="start pose in the map: meters, meters, radians")
    parser.add_argument("--nn", default="kdtree",
                        choices=["kdtree", "balltree", "brute"],
                        help="nearest-neighbor structure to use")
    parser.add_argument("--accept", default="converged",
                        choices=["converged", "error"],
                        help="rule for trusting an ICP result")
    parser.add_argument("--max-scans", type=int, default=0,
                        help="only use the first N scans (0 = all)")
    parser.add_argument("--out", default=os.path.join(REPO, "results"),
                        help="folder for the plots and results")
    args = parser.parse_args()

    name = os.path.splitext(os.path.basename(args.npz))[0]   # "take1"
    os.makedirs(args.out, exist_ok=True)

    data = dict(np.load(args.npz))
    map_data = load_map(args.map_yaml)
    print("map has %d wall points" % len(map_data["points"]))

    # build the nearest-neighbor structure for the map's wall points
    t0 = time.perf_counter()
    nn = make_nn(args.nn, map_data["points"])
    print("built %s in %.2f s" % (args.nn, time.perf_counter() - t0))

    # start pose: given, or searched for
    if args.init:
        start_pose = tuple(args.init)
    else:
        first_scan = scan_points_for_pose(data["scan_ranges"][0], data, step=1)
        start_pose = find_start_pose(map_data, first_scan, nn)

    results = run_icp_over_bag(data, map_data, nn, start_pose, args.accept,
                               args.max_scans)

    print("\nscans: %d" % len(results["time_ms"]))
    print("converged: %.0f%%" % (100 * results["converged"].mean()))
    print("accepted: %.0f%%" % (100 * results["accepted"].mean()))
    print("median time per scan: %.0f ms" % np.median(results["time_ms"]))
    print("median error: %.3f m" % np.nanmedian(results["mean_error"]))

    # save everything
    np.savez(os.path.join(args.out, name + "_run.npz"),
             init_pose=np.array(start_pose), **results)
    plot_paths(results, map_data, os.path.join(args.out, name + "_paths.png"),
               name)
    plot_one_scan(results, data, map_data,
                  os.path.join(args.out, name + "_scan.png"), name)
    plot_diagnostics(results,
                     os.path.join(args.out, name + "_diagnostics.png"), name)
    print("saved results in", args.out)


if __name__ == "__main__":
    main()