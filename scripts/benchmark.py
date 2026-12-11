"""
Benchmarks: brute force vs our KDTree vs scikit-learn BallTree (12/7).
    python3 scripts/benchmark.py      -> saves plots to results/

WHAT TO WRITE
    - Map sizes M: e.g. [1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5] random 2D points
      (and also the real MAC map points as one data point).
    - Queries: a fixed number of query points (e.g. 360, like one scan).
    - For each structure and each M, measure with time.perf_counter
      (repeat a few times, take the median):
        * build time
        * total query time for the batch
    - Also record KDTree depth vs M (compare to log2 M).
    - ICP time per scan using each structure on real scans (from the .npz).
    - Plots (log-log axes make the complexity slopes visible):
        * build time vs M        (expect ~M log M for trees, ~0 for brute)
        * query time vs M        (expect ~log M for trees, ~M for brute)
        * tree depth vs M with a log2(M) reference line
        * bar chart of ICP time per scan
    - sklearn: sklearn.neighbors.BallTree(points).query(queries, k=1)
      (and optionally sklearn's KDTree too -- it's C-backed).
    - Discuss in the README: sklearn will be much faster in absolute terms
      (compiled C vs Python) -- compare SLOPES/growth, not raw seconds.
    - Verify correctness while benchmarking: all three must return the same
      distances.
"""

import argparse 
import os 
import time 
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import REPO, load_map, make_nn, scan_points_for_pose
from icp import icp 

NUM_QUERIES = 360
PYTHON_BRUTE_MAX_M = 10_000

def median_time(fn, repeats):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)

    return float(np.median(times))

def random_points(m, rng):
    return rng.random((m,2)) * 30.0

def run_scaling(sizes, rng, repeats):
    names = ["kdtree", "brute", "balltree"]
    res= {n: {"build" : [], "query": []} for n in names}
    res["depth"] = []
    res["kdtree_knn"] = []
    res["kdtree_radius"] = []
    res["sizes"] = []

    # one-time setup cost to get rid of 
    make_nn("balltree", random_points(50, rng)).nearest_batch(random_points(5, rng))

    for m in sizes: 
      points = random_points(m, rng)
      queries = random_points(NUM_QUERIES, rng)
      print("M = %d" % m)
      res["sizes"].append(m)

      # reference distances 
      truth = make_nn("balltree", points).nearest_batch(queries)[1]

      for name in names: 
        if name == "brute" and m > PYTHON_BRUTE_MAX_M: 
          res[name]["build"].append(np.nan)
          res[name]["query"].append(np.nan)
          continue

        reps = 1 if name == "brute" else repeats 
        structure = []

        def build(): 
          structure.append(make_nn(name, points))

        build_t = median_time(build, reps)
        nn = structure[-1]
        query_t = median_time(lambda: nn.nearest_batch(queries), reps)

        # every structure must give the same distances
        dists = nn.nearest_batch(queries)[1]
        assert np.allclose(dists, truth), name + " disagrees with sklearn"

        res[name]["build"].append(build_t)
        res[name]["query"].append(query_t)
        print("  %-12s build %.4f s   query(%d) %.4f s" % (name, build_t, NUM_QUERIES, query_t))

        if name == "kdtree":
           res["depth"].append(nn.depth())

           # k nearest and radius search
           res["kdtree_knn"].append(median_time(lambda: [nn.k_nearest(q, 5) for q in queries], reps))
           res["kdtree_radius"].append(median_time(lambda: [nn.radius_search(q, 0.5) for q in queries], reps))

    return res

def plot_scaling(res, real_m, outdir):
    sizes = np.array(res["sizes"], dtype=float)
    style = {"kdtree": ("our KDTree", "o-"),
             "brute": ("brute force (Python)", "s-"),
             "balltree": ("sklearn BallTree", "d--")}

    for key, title, fname in [("build", "Build time", "build_time.png"), ("query", "Query time for %d queries" % NUM_QUERIES, "query_time.png")]:
        fig, ax = plt.subplots(figsize=(7, 5))
        for name, (label, fmt) in style.items():
            ax.loglog(sizes, res[name][key], fmt, label=label)
        ax.axvline(real_m, color="gray", ls=":", label="MAC map (M=%d)" % real_m)
        ax.set_xlabel("map points M")
        ax.set_ylabel("time (s)")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend()
        fig.savefig(os.path.join(outdir, fname), dpi=150, bbox_inches="tight")
        plt.close(fig)

    # depth vs log2(M)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.semilogx(sizes, res["depth"], "o-", label="KDTree depth")
    ax.semilogx(sizes, np.log2(sizes) + 1, "k--", label="log2(M) + 1")
    ax.set_xlabel("map points M")
    ax.set_ylabel("depth")
    ax.set_title("KD-tree depth stays logarithmic")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.savefig(os.path.join(outdir, "kdtree_depth.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)

    # k nearest / radius
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.loglog(sizes, res["kdtree"]["query"], "o-",
              label="nearest")
    ax.loglog(sizes, res["kdtree_knn"], "s-", label="k_nearest (k=5)")
    ax.loglog(sizes, res["kdtree_radius"], "^-", label="radius_search (r=0.5)")
    ax.set_xlabel("map points M")
    ax.set_ylabel("time for %d queries (s)" % NUM_QUERIES)
    ax.set_title("Our KDTree: query types")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.savefig(os.path.join(outdir, "kdtree_query_types.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)

def icp_time_per_scan(run_npz, map_yaml, scans_npz, outdir, num_scans = 20, brute_scans = 2): 
   """
   times icp with each structure on real scans with offline_icp, 
   only first few scans
   """

   run = np.load(run_npz)
   data = dict(np.load(scans_npz))
   map_data = load_map(map_yaml)
   guesses = run["guess"][:num_scans]

   results = {}

   for name in ["kdtree", "balltree", "brute"]:
      nn = make_nn(name, map_data["points"])
      count = brute_scans if name == "brute" else num_scans
      per_scan = []

      for s, guess in enumerate(guesses[:count]):
         pts = scan_points_for_pose(data["scan_ranges"][s], data, step=3)
         start = time.perf_counter()
         icp(pts, nn, map_data["points"], guess)
         per_scan.append((time.perf_counter() - start) * 1000.0)

      results[name] = float(np.median(per_scan))
      print("ICP per scan, %-8s median %.1f ms (%d scans)" % (name, results[name], count))

   labels = {"kdtree": "our KDTree", "balltree": "sklearn BallTree",
              "brute": "brute force (Python)"}
   fig, ax = plt.subplots(figsize=(7, 5))
   ax.bar([labels[k] for k in results], list(results.values()), color=["tab:blue", "tab:orange", "tab:gray"])
   ax.set_yscale("log")
   ax.set_ylabel("median ICP time per scan (ms, log scale)")
   ax.set_title("ICP on real scans (M = %d map points)"% len(map_data["points"]))
   fig.savefig(os.path.join(outdir, "icp_time_per_scan.png"), dpi=150, bbox_inches="tight")
   plt.close(fig)
   return results

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--run", help="results/<name>_run.npz from offline_icp")
    parser.add_argument("--map", help="map yaml (for the real map point + ICP)")
    parser.add_argument("--scans", help="data/<name>.npz from extract_bag")
    parser.add_argument("--out", default=os.path.join(REPO, "results"))
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)

    if args.quick:
        sizes, repeats = [100, 300, 1000, 3000], 2
    else:
        sizes, repeats = [100, 300, 1000, 3000, 10_000, 30_000, 100_000], 3

    map_yaml = args.map or os.path.join(REPO, "maps", "mac_1st_floor_final.yaml")
    real_m = len(load_map(map_yaml)["points"])

    res = run_scaling(sizes, rng, repeats)
    plot_scaling(res, real_m, args.out)

    flat = {"sizes": np.array(res["sizes"]), "depth": np.array(res["depth"]),
            "kdtree_knn": np.array(res["kdtree_knn"]), "kdtree_radius": np.array(res["kdtree_radius"])}
    for n in ["kdtree", "brute", "balltree"]:
        flat[n + "_build"] = np.array(res[n]["build"])
        flat[n + "_query"] = np.array(res[n]["query"])

    if args.run and args.scans:
        icp_res = icp_time_per_scan(args.run, map_yaml, args.scans, args.out)
        for k, v in icp_res.items():
            flat["icp_ms_" + k] = v

    np.savez(os.path.join(args.out, "benchmark.npz"), **flat)
    print("saved results in", args.out)


if __name__ == "__main__":
    main()
