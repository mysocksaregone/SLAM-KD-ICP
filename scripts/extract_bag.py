"""
Extract scans and odometry from a rosbag2 into numpy arrays for offline work
(11/19 deliverable). Run after sourcing ROS:
    python3 scripts/extract_bag.py bags/macfirst_floor_take_1 data/take1.npz

The MAC bags contain: /scan (LaserScan, ~716 msgs), /odom (Odometry, ~1849),
/tf, /tf_static, /cmd_vel, /robot_description.

WHAT TO WRITE
    - Open the bag with rosbag2_py:
        SequentialReader, StorageOptions(uri=..., storage_id='sqlite3'),
        ConverterOptions('cdr', 'cdr')
    - Loop reader.has_next() / read_next() -> (topic, raw bytes, timestamp).
      Deserialize with rclpy.serialization.deserialize_message and
      rosidl_runtime_py.utilities.get_message(type_string).
    - For /scan: save timestamp, ranges (as an array), and angle_min,
      angle_increment, range_min, range_max (same every scan -- save once).
    - For /odom: save timestamp and (x, y, yaw) from pose.pose
      (yaw from the quaternion, see angle_helpers.py).
    - np.savez the arrays: scan_times, scan_ranges (S, num_beams),
      odom_times, odom_xytheta (K, 3), plus the scan metadata.
    - Bonus: for each scan, also store the odom pose with the closest
      timestamp (np.searchsorted) so offline ICP has its initial guess ready.
"""

import argparse 
import glob
import os 
import sqlite3
import struct
import numpy as np
import yaml

class CDR: 
    # minimal little-endian ROS 2 CDR reader
    def __init__(self, data):
        # first 4 are encapsulation header
        self.buf = bytes(data)[4:]
        self.off = 0
    def _align(self, n):
        self.off += (-self.off) % n

    def _read(self, fmt, n):
        self._align(n)
        value = struct.unpack_from("<" + fmt, self.buf, self.off)[0]
        self.off += n
        return value 
    
    def int32(self):
        return self._read("i", 4)
    def uint32(self):
        return self._read("I", 4)
    def float32(self):
        return self._read("f", 4)
    def float64(self):
        return self._read("d", 8)

    def string(self):
      length = self.uint32()
      s = self.buf[self.off:self.off + length - 1].decode("utf-8")
      self.off += length
      return s

    def float32_array(self):
        count = self.uint32()
        self._align(4)
        arr = np.frombuffer(self.buf, dtype="<f4", count=count,
                            offset=self.off).copy()
        self.off += 4 * count
        return arr

    def float64_array(self, count):
        self._align(8)
        arr = np.frombuffer(self.buf, dtype="<f8", count=count,
                            offset=self.off).copy()
        self.off += 8 * count
        return arr

    def header(self):
        sec = self.int32()
        nsec = self.uint32()
        frame_id = self.string()
        return sec + nsec * 1e-9, frame_id


    def parse_laser_scan(data):
        r = CDR(data)
        stamp, frame_id = r.header()
        angle_min = r.float32()
        angle_max = r.float32()
        angle_increment = r.float32()
        r.float32()  # time_increment
        r.float32()  # scan_time
        range_min = r.float32()
        range_max = r.float32()
        ranges = r.float32_array()
        return {"stamp": stamp, "frame_id": frame_id, "angle_min": angle_min,
                "angle_max": angle_max, "angle_increment": angle_increment,
                "range_min": range_min, "range_max": range_max, "ranges": ranges}


def yaw_from_quaternion(x, y, z, w):
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def parse_odometry(data):
    r = CDR(data)
    stamp, frame_id = r.header()
    child = r.string()
    px, py, pz = r.float64(), r.float64(), r.float64()
    qx, qy, qz, qw = r.float64(), r.float64(), r.float64(), r.float64()
    return {"stamp": stamp, "frame_id": frame_id, "child": child,
            "x": px, "y": py, "yaw": yaw_from_quaternion(qx, qy, qz, qw)}

def parse_tf_message(data):
    r = CDR(data)
    count = r.uint32()
    transforms = []
    for _ in range(count):
        _, parent = r.header()
        child = r.string()
        tx, ty, tz = r.float64(), r.float64(), r.float64()
        qx, qy, qz, qw = r.float64(), r.float64(), r.float64(), r.float64()
        transforms.append((parent, child, tx, ty,
                           yaw_from_quaternion(qx, qy, qz, qw)))
    return transforms

def read_raw_messages(bag_dir, wanted):
    """yields (topic, bytes) for the wanted topics."""

    try:
        import rosbag2_py

        storage = "sqlite3"
        if glob.glob(os.path.join(bag_dir, "*.mcap")):
            storage = "mcap"
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=bag_dir, storage_id=storage),
                    rosbag2_py.ConverterOptions("cdr", "cdr"))
        while reader.has_next():
            topic, data, _ = reader.read_next()
            if topic in wanted:
                yield topic, data
        return
    except ImportError:
        pass

    db_files = sorted(glob.glob(os.path.join(bag_dir, "*.db3")))
    if not db_files:
        raise FileNotFoundError("no .db3 file in " + bag_dir
                                + " (mcap bags need rosbag2_py / ROS sourced)")

    for db in db_files:
        con = sqlite3.connect(db)
        topics = dict(con.execute("SELECT id, name FROM topics"))
        for topic_id, data in con.execute(
                "SELECT topic_id, data FROM messages ORDER BY timestamp"):
            if topics[topic_id] in wanted:
                yield topics[topic_id], data
        con.close()

def static_offset(tf_static, base_frame, laser_frame):
  """x, y, yaw of the laser in the base frame by walking the static tree."""

  parent_of = {}
  for parent, child, x, y, yaw in tf_static:
      parent_of[child] = (parent, x, y, yaw)

  # compose child -> parent -> ... until we reach base_frame
  # in this bag the tree stops at base_link; /tf shows odom->base_link and
  # odom->base_footprint are the same pose, so base_link counts as the base
  stop_frames = {base_frame, "base_link"}

  T = np.eye(3)
  frame = laser_frame
  while frame not in stop_frames:
      if frame not in parent_of:
          return None
      parent, x, y, yaw = parent_of[frame]
      c, s = np.cos(yaw), np.sin(yaw)
      T = np.array([[c, -s, x], [s, c, y], [0, 0, 1.0]]) @ T
      frame = parent

  return np.array([T[0, 2], T[1, 2], np.arctan2(T[1, 0], T[0, 0])])


def interpolate_poses(odom_times, odom_xytheta, query_times):
    """linearly interpolates x, y and (unwrapped) yaw at the query times."""

    yaw = np.unwrap(odom_xytheta[:, 2])
    x = np.interp(query_times, odom_times, odom_xytheta[:, 0])
    y = np.interp(query_times, odom_times, odom_xytheta[:, 1])
    th = np.interp(query_times, odom_times, yaw)
    th = (th + np.pi) % (2 * np.pi) - np.pi
    return np.column_stack([x, y, th])

def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("bag_dir")
    parser.add_argument("out_npz")
    parser.add_argument("--base-frame", default="base_footprint")
    args = parser.parse_args()

    scans, odoms, tf_static = [], [], []
    wanted = {"/scan", "/odom", "/tf_static"}

    for topic, data in read_raw_messages(args.bag_dir, wanted):
        if topic == "/scan":
            scans.append(parse_laser_scan(data))
        elif topic == "/odom":
            odoms.append(parse_odometry(data))
        else:
            tf_static.extend(parse_tf_message(data))

    if not scans or not odoms:
        raise SystemExit("bag has no /scan or /odom messages")
    first = scans[0]
    num_beams = len(first["ranges"])
    scans = [s for s in scans if len(s["ranges"]) == num_beams]

    scan_times = np.array([s["stamp"] for s in scans])
    scan_ranges = np.stack([s["ranges"] for s in scans])
    odom_times = np.array([o["stamp"] for o in odoms])
    odom_xytheta = np.array([[o["x"], o["y"], o["yaw"]] for o in odoms])

    order = np.argsort(odom_times)
    odom_times, odom_xytheta = odom_times[order], odom_xytheta[order]

    offset = static_offset(tf_static, args.base_frame, first["frame_id"])
    if offset is None:
        print("WARNING: no static transform %s -> %s in the bag, assuming the "
              "laser sits at the base origin" % (args.base_frame,
                                                 first["frame_id"]))
        offset = np.zeros(3)

    scan_odom = interpolate_poses(odom_times, odom_xytheta, scan_times)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_npz)), exist_ok=True)
    np.savez(args.out_npz,
             scan_times=scan_times, scan_ranges=scan_ranges,
             scan_angle_min=first["angle_min"],
             scan_angle_increment=first["angle_increment"],
             scan_range_min=first["range_min"],
             scan_range_max=first["range_max"],
             scan_frame=first["frame_id"], laser_offset=offset,
             odom_times=odom_times, odom_xytheta=odom_xytheta,
             scan_odom_xytheta=scan_odom)

    print("scans: %d x %d beams (%s), odom: %d msgs, duration: %.1f s"
          % (len(scans), num_beams, first["frame_id"], len(odoms),
             scan_times[-1] - scan_times[0]))
    print("laser offset in %s (x, y, yaw): %s" % (args.base_frame,
                                                  np.round(offset, 3)))
    print("saved", args.out_npz)

if __name__ == "__main__":
    main()