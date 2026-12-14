"""
MELD drive planning (pure numpy, no Isaac Sim imports).

Everything that decides WHAT to render lives here so it can be unit-tested without the simulator:
  - sun direction and how it moves between two passes over the same ground
  - rover paths that stay inside a small square map and never look at the map edge from close up
  - camera pose matrices in the USD camera convention (+X right, +Y up, -Z forward)

The simulator-side code (meld_drive.py) only applies these plans and records what happened.

Design sources (see docs/DATA_DESIGN.md for the full argument):
  sun elevation   POLAR Traverse paper (arXiv 2403.12194): "~1.5 deg elevation at the south pole",
                  lights at ~2-3 deg; POLAR Stereo README: apparent elevation ~8 deg
  camera height   POLAR Traverse 0.65 / 1.3 m; POLAR Stereo mast 1.85 m
  camera pitch    POLAR Traverse 14 / 25 / 35 deg; POLAR Stereo ~23 deg
  field of view   POLAR Stereo 12 mm lens (~51 deg), POLAR Traverse 8 mm lens (~70 deg), LuSNAR 80 deg
  sun motion      one synodic day = 29.53 Earth days -> 360 deg / 708.7 h = 0.508 deg per hour
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

SYNODIC_DAY_HOURS = 29.530589 * 24.0
SUN_AZIMUTH_RATE_DEG_PER_HOUR = 360.0 / SYNODIC_DAY_HOURS  # 0.508 deg / hour


# --------------------------------------------------------------------------------------------- config
@dataclass
class DriveConfig:
    # map
    map_size_m: float = 20.0
    edge_margin_m: float = 1.5          # the camera never gets closer than this to the map edge
    min_ahead_m: float = 5.0            # start steering away when the edge is this close in the view direction
    hard_min_ahead_m: float = 3.5       # a leg is cut where the edge is closer than this in the view direction
    # motion
    step_min_m: float = 0.03
    step_max_m: float = 0.15
    frames_per_leg: int = 100
    min_frames_per_leg: int = 40
    max_curvature_per_m: float = 0.35   # rad per metre (turn radius >= ~2.9 m)
    stop_probability: float = 0.01      # chance per frame to start a short stop
    stop_frames: Tuple[int, int] = (3, 6)
    # sun
    sun_elev_bins_deg: Tuple[Tuple[float, float], ...] = ((1.5, 4.0), (4.0, 8.0), (8.0, 15.0))
    revisit_gap_hours: Tuple[float, float] = (6.0, 168.0)   # time between two passes (log-uniform)
    sun_elev_drift_sigma_deg: float = 1.0
    # camera
    cam_height_m: Tuple[float, float] = (0.65, 1.85)
    cam_pitch_down_deg: Tuple[float, float] = (14.0, 35.0)
    hfov_deg: Tuple[float, float] = (50.0, 86.0)
    yaw_jitter_deg: float = 2.0
    att_jitter_deg: float = 0.5
    height_jitter_m: float = 0.01
    wheelbase_m: float = 0.6
    track_m: float = 0.5
    attitude_smooth_frames: int = 9
    # exposure (applied as a sun intensity factor; 1.0 = lit flat ground exposed like the default scene)
    exposure_log2_range: Tuple[float, float] = (-1.0, 1.0)
    # drive types
    p_single: float = 0.34
    p_out_and_back: float = 0.33
    p_repeat: float = 0.33
    repeat_lateral_sigma_m: float = 0.15
    drives_per_world: int = 2

    def validate(self) -> None:
        assert self.map_size_m > 2 * (self.edge_margin_m + 2.0), "map too small for the margins"
        assert 0 < self.step_min_m <= self.step_max_m
        assert abs(self.p_single + self.p_out_and_back + self.p_repeat - 1.0) < 1e-6
        assert self.hard_min_ahead_m <= self.min_ahead_m


@dataclass
class Leg:
    xy: np.ndarray            # [n, 2] rover position on the map (metres)
    heading: np.ndarray       # [n] rover heading (rad, 0 = +X, counter-clockwise)
    sun_elev_deg: float
    sun_az_deg: float
    hours_since_first_leg: float = 0.0

    def __len__(self) -> int:
        return len(self.xy)


@dataclass
class DrivePlan:
    world_seed: int
    world_index: int
    drive_index: int
    kind: str                 # "single" | "out_and_back" | "repeat"
    cam_height_m: float
    cam_pitch_down_deg: float
    hfov_deg: float
    exposure_factor: float
    legs: List[Leg] = field(default_factory=list)

    @property
    def n_frames(self) -> int:
        return sum(len(l) for l in self.legs)

    def summary(self) -> Dict:
        d = {k: v for k, v in dataclasses.asdict(self).items() if k != "legs"}
        d["legs"] = [dict(n=len(l), sun_elev_deg=l.sun_elev_deg, sun_az_deg=l.sun_az_deg,
                          hours_since_first_leg=l.hours_since_first_leg) for l in self.legs]
        return d


# ------------------------------------------------------------------------------------------- geometry
def wrap_pi(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def sun_direction(elev_deg: float, az_deg: float) -> np.ndarray:
    """Unit vector pointing FROM the ground TO the sun. Azimuth 0 = +X, 90 = +Y; Z is up."""
    e, a = math.radians(elev_deg), math.radians(az_deg)
    return np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])


def sun_angles(to_sun: np.ndarray) -> Tuple[float, float]:
    v = np.asarray(to_sun, dtype=np.float64)
    v = v / np.linalg.norm(v)
    return math.degrees(math.asin(np.clip(v[2], -1, 1))), math.degrees(math.atan2(v[1], v[0])) % 360.0


def rotation_with_z(z_axis: np.ndarray) -> np.ndarray:
    """A right-handed rotation matrix whose third column is z_axis."""
    z = np.asarray(z_axis, dtype=np.float64)
    z = z / np.linalg.norm(z)
    helper = np.array([0.0, 0.0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def camera_rotation_usd(yaw: float, pitch_down: float, roll: float = 0.0) -> np.ndarray:
    """
    World-from-camera rotation for a USD camera (+X right, +Y up, -Z forward). World Z is up.
    yaw: heading of the optical axis in the XY plane (rad). pitch_down: positive looks at the ground (rad).
    roll: rotation about the optical axis (rad).
    """
    cp, sp = math.cos(pitch_down), math.sin(pitch_down)
    f = np.array([math.cos(yaw) * cp, math.sin(yaw) * cp, -sp])         # forward
    r0 = np.array([math.sin(yaw), -math.cos(yaw), 0.0])                 # right, level
    u0 = np.cross(r0, f)                                                # up
    c, s = math.cos(roll), math.sin(roll)
    r = c * r0 + s * u0
    u = -s * r0 + c * u0
    return np.stack([r, u, -f], axis=1)


USD_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


def usd_to_opencv_pose(T_wc_usd: np.ndarray) -> np.ndarray:
    """Camera-to-world 4x4 with USD camera axes -> same pose with OpenCV axes (+X right, +Y down, +Z forward)."""
    T = np.array(T_wc_usd, dtype=np.float64, copy=True)
    T[..., :3, :3] = T[..., :3, :3] @ USD_TO_OPENCV
    return T


def pose_matrix(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def intrinsics_from_fov(hfov_deg: float, width: int, height: int) -> np.ndarray:
    """Pinhole K with square pixels and the principal point at the image centre (pixel centres at +0.5)."""
    fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
    return np.array([[fx, 0.0, width / 2.0], [0.0, fx, height / 2.0], [0.0, 0.0, 1.0]])


def focal_length_for_fov(hfov_deg: float, horizontal_aperture: float) -> float:
    """USD focalLength (same unit as the aperture) that gives the requested horizontal field of view."""
    return (horizontal_aperture / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def distance_to_edge(xy: np.ndarray, heading: float, cfg: DriveConfig) -> float:
    """Distance from xy to the map boundary along the heading direction."""
    d = np.array([math.cos(heading), math.sin(heading)])
    best = np.inf
    for axis in (0, 1):
        if abs(d[axis]) < 1e-9:
            continue
        bound = cfg.map_size_m if d[axis] > 0 else 0.0
        best = min(best, (bound - xy[axis]) / d[axis])
    return float(max(best, 0.0))


def inside(xy: np.ndarray, cfg: DriveConfig) -> bool:
    m = cfg.edge_margin_m
    return bool(m <= xy[0] <= cfg.map_size_m - m and m <= xy[1] <= cfg.map_size_m - m)


# ----------------------------------------------------------------------------------------------- paths
def plan_path(rng: np.random.Generator, cfg: DriveConfig, n_frames: int) -> Tuple[np.ndarray, np.ndarray]:
    """A smooth rover path. Returns (xy [n,2], heading [n]); n can be shorter than n_frames."""
    L, c = cfg.map_size_m, cfg.map_size_m / 2.0
    for _ in range(200):
        lo, hi = cfg.edge_margin_m + 1.0, L - cfg.edge_margin_m - 1.0
        start = rng.uniform(lo, hi, size=2)
        if np.linalg.norm(start - c) < 0.2 * L:
            continue
        target = np.array([c, c]) + rng.uniform(-0.15 * L, 0.15 * L, size=2) + 0.35 * (np.array([c, c]) - start)
        yaw = math.atan2(target[1] - start[1], target[0] - start[0]) + rng.normal(0, math.radians(10))
        xy, step = start.copy(), rng.uniform(cfg.step_min_m, cfg.step_max_m)
        kappa, stop_left = 0.0, 0
        pts, yaws = [], []
        for _i in range(n_frames):
            if not inside(xy, cfg) or distance_to_edge(xy, yaw, cfg) < cfg.hard_min_ahead_m:
                break
            pts.append(xy.copy())
            yaws.append(yaw)
            if stop_left > 0:                       # rover is stopped: same pose again
                stop_left -= 1
                continue
            if rng.random() < cfg.stop_probability:
                stop_left = int(rng.integers(cfg.stop_frames[0], cfg.stop_frames[1] + 1))
            # steering: smooth random curvature, plus a pull to the map centre when the edge gets close
            kappa = 0.92 * kappa + rng.normal(0, 0.035)
            ahead = distance_to_edge(xy, yaw, cfg)
            if ahead < cfg.min_ahead_m + 2.0:
                to_centre = math.atan2(c - xy[1], c - xy[0])
                kappa += 0.25 * float(wrap_pi(to_centre - yaw)) * (1.0 - ahead / (cfg.min_ahead_m + 2.0))
            kappa = float(np.clip(kappa, -cfg.max_curvature_per_m, cfg.max_curvature_per_m))
            step = float(np.clip(step * math.exp(rng.normal(0, 0.06)), cfg.step_min_m, cfg.step_max_m))
            yaw = yaw + kappa * step
            xy = xy + step * np.array([math.cos(yaw), math.sin(yaw)])
        if len(pts) >= cfg.min_frames_per_leg:
            return np.array(pts), np.array(yaws)
    raise RuntimeError("could not plan a path; check the map size and margins")


def reverse_leg(xy: np.ndarray, heading: np.ndarray, cfg: DriveConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Drive the same track back. Cut where the camera would look at the map edge from too close."""
    rxy, ryaw = xy[::-1].copy(), wrap_pi(heading[::-1] + np.pi)
    keep = len(rxy)
    for i in range(len(rxy)):
        if distance_to_edge(rxy[i], float(ryaw[i]), cfg) < cfg.hard_min_ahead_m:
            keep = i
            break
    return rxy[:keep], np.asarray(ryaw[:keep])


def offset_leg(rng, xy: np.ndarray, heading: np.ndarray, cfg: DriveConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Drive the same route again with a small sideways offset (a rover never retraces exactly)."""
    off = rng.normal(0, cfg.repeat_lateral_sigma_m)
    normal = np.stack([-np.sin(heading), np.cos(heading)], axis=1)
    nxy = xy + off * normal
    ok = np.array([inside(p, cfg) for p in nxy])
    keep = len(nxy) if ok.all() else int(np.argmin(ok))
    return nxy[:keep], heading[:keep].copy()


# ----------------------------------------------------------------------------------------- world plan
def sample_sun_elevation(rng, cfg: DriveConfig, stratum: int) -> float:
    lo, hi = cfg.sun_elev_bins_deg[stratum % len(cfg.sun_elev_bins_deg)]
    return float(rng.uniform(lo, hi))


def plan_world(world_seed: int, world_index: int, cfg: Optional[DriveConfig] = None) -> List[DrivePlan]:
    """
    All drives for one world (one terrain + rock layout). Deterministic in (world_seed, world_index).
    The sun elevation bin cycles with the drive counter so the three bins get equal numbers of drives.
    """
    cfg = cfg or DriveConfig()
    cfg.validate()
    rng = np.random.default_rng([int(world_seed), int(world_index), 7919])
    plans: List[DrivePlan] = []
    for d in range(cfg.drives_per_world):
        kind = str(rng.choice(["single", "out_and_back", "repeat"],
                              p=[cfg.p_single, cfg.p_out_and_back, cfg.p_repeat]))
        elev = sample_sun_elevation(rng, cfg, stratum=world_index * cfg.drives_per_world + d + int(world_seed))
        az = float(rng.uniform(0, 360))
        plan = DrivePlan(
            world_seed=int(world_seed), world_index=int(world_index), drive_index=d, kind=kind,
            cam_height_m=float(rng.uniform(*cfg.cam_height_m)),
            cam_pitch_down_deg=float(rng.uniform(*cfg.cam_pitch_down_deg)),
            hfov_deg=float(rng.uniform(*cfg.hfov_deg)),
            exposure_factor=float(2.0 ** rng.uniform(*cfg.exposure_log2_range)),
        )
        n1 = cfg.frames_per_leg * (2 if kind == "single" else 1)
        xy, yaw = plan_path(rng, cfg, n1)
        plan.legs.append(Leg(xy, yaw, elev, az, 0.0))
        if kind != "single":
            xy2, yaw2 = reverse_leg(xy, yaw, cfg) if kind == "out_and_back" else offset_leg(rng, xy, yaw, cfg)
            if len(xy2) >= cfg.min_frames_per_leg:
                gap = float(np.exp(rng.uniform(np.log(cfg.revisit_gap_hours[0]), np.log(cfg.revisit_gap_hours[1]))))
                az2 = (az + SUN_AZIMUTH_RATE_DEG_PER_HOUR * gap) % 360.0
                lo, hi = cfg.sun_elev_bins_deg[0][0], cfg.sun_elev_bins_deg[-1][1]
                elev2 = float(np.clip(elev + rng.normal(0, cfg.sun_elev_drift_sigma_deg), lo, hi))
                plan.legs.append(Leg(xy2, yaw2, elev2, az2, gap))
            else:
                plan.kind = "single"
        plans.append(plan)
    return plans


# --------------------------------------------------------------------------------- per-frame camera poses
def leg_camera_poses(leg: Leg, plan: DrivePlan, cfg: DriveConfig, height_fn: Callable[[float, float], float],
                     rng: np.random.Generator) -> np.ndarray:
    """
    Camera-to-world matrices [n,4,4] in the USD camera convention for one leg.
    height_fn(x, y) returns the terrain height. The camera follows the ground: its height is the mean ground
    height under the rover plus the mast height, and it pitches / rolls with the local slope (smoothed).
    """
    n = len(leg)
    hw, ht = cfg.wheelbase_m / 2.0, cfg.track_m / 2.0
    ground, slope_pitch, slope_roll = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        x, y, yaw = leg.xy[i, 0], leg.xy[i, 1], leg.heading[i]
        c, s = math.cos(yaw), math.sin(yaw)
        hf, hb = height_fn(x + hw * c, y + hw * s), height_fn(x - hw * c, y - hw * s)
        hl, hr = height_fn(x - ht * s, y + ht * c), height_fn(x + ht * s, y - ht * c)
        ground[i] = 0.25 * (hf + hb + hl + hr)
        slope_pitch[i] = math.atan2(hf - hb, cfg.wheelbase_m)      # positive = nose up
        slope_roll[i] = math.atan2(hl - hr, cfg.track_m)           # positive = left side up
    k = max(1, min(cfg.attitude_smooth_frames, n))
    if k > 1:
        kernel = np.ones(k) / k
        pad = k // 2
        smooth = lambda a: np.convolve(np.pad(a, pad, mode="edge"), kernel, mode="valid")[:n]
        ground, slope_pitch, slope_roll = smooth(ground), smooth(slope_pitch), smooth(slope_roll)
    T = np.zeros((n, 4, 4))
    jit = math.radians(cfg.att_jitter_deg)
    for i in range(n):
        yaw = leg.heading[i] + rng.normal(0, math.radians(cfg.yaw_jitter_deg)) * 0.25
        pitch = math.radians(plan.cam_pitch_down_deg) - slope_pitch[i] + rng.normal(0, jit)
        # left side up tilts the camera clockwise as seen from behind -> negative roll about the forward axis
        roll = -slope_roll[i] + rng.normal(0, jit)
        z = ground[i] + plan.cam_height_m + rng.normal(0, cfg.height_jitter_m)
        T[i] = pose_matrix(camera_rotation_usd(yaw, pitch, roll), np.array([leg.xy[i, 0], leg.xy[i, 1], z]))
    return T


def sun_intensity(base_intensity: float, base_elev_deg: float, elev_deg: float, exposure_factor: float,
                  max_gain: float = 40.0) -> float:
    """
    Sun intensity that keeps level, lit ground at the same image brightness as the default scene.
    Irradiance on level ground scales with sin(elevation); scaling the light is the same as scaling exposure
    time for a linear sensor. Sun-facing rock faces then saturate, as in real low-sun images.
    """
    gain = math.sin(math.radians(base_elev_deg)) / max(math.sin(math.radians(elev_deg)), 1e-3)
    return float(base_intensity * min(gain, max_gain) * exposure_factor)
