"""
MELD drive mode for OmniLRS (runs INSIDE Isaac Sim; installed by install_meld_drive.py).

What it changes compared with OmniLRS's default SDG mode (which teleports the camera and re-randomizes the
sun on every frame):
  - one terrain + rock layout ("world") is kept fixed while the camera DRIVES over it
  - the sun is fixed during a pass and moves between two passes over the same ground
  - camera height, pitch and field of view follow real rover / analog camera rigs
  - every frame's true camera pose, intrinsics and sun direction are read back from the USD stage and saved

RGB and depth are written by OmniLRS's own AutonomousLabeling writers (the ones the default SDG mode uses).
This file adds `meld_frames.npz` (one row per frame) and one height map per world next to them.

NOT TESTED BY THE AUTHOR INSIDE ISAAC SIM. Every convention this file relies on is checked at run time by
reading the result back from USD (camera axes, sun direction, pose matrix layout); a failed check stops the
run with a message instead of silently writing wrong labels. After the first run, `verify_drive.py`
checks poses, intrinsics, depth and frame timing against each other.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List

import numpy as np
import omni
from isaacsim.core.api.world import World
from pxr import Gf, Usd, UsdGeom
from scipy.spatial.transform import Rotation as SSTR
from WorldBuilders.pxr_utils import setDefaultOps

from src.environments_wrappers.sdg import meld_drive_plan as mdp
from src.environments_wrappers.sdg.lunaryard_sdg import SDG_Lunaryard
from src.labeling.auto_label import AutonomousLabeling
from src.terrain_management.large_scale_terrain.pxr_utils import set_xform_ops


def _gf_to_numpy(M: Gf.Matrix4d) -> np.ndarray:
    """Gf matrices use the row-vector convention (translation in the last ROW). Return the usual
    column-vector 4x4 (translation in the last COLUMN)."""
    rows = np.array([[M.GetRow(i)[j] for j in range(4)] for i in range(4)], dtype=np.float64)
    return rows.T


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))


class MELD_LunaryardDrive(SDG_Lunaryard):
    """Lunaryard whose camera and sun are driven by a plan instead of being randomized every frame."""

    # ------------------------------------------------------------------ camera
    def prepare_camera(self, width: int, height: int) -> None:
        self._img_w, self._img_h = int(width), int(height)
        cam_prim = self._camera.GetPrim()
        # the camera prim carries no local offset: the parent Xform holds the full camera pose
        setDefaultOps(UsdGeom.Xformable(cam_prim), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
        self._h_aperture = float(self._camera.GetHorizontalApertureAttr().Get())
        self._camera.GetVerticalApertureAttr().Set(self._h_aperture * self._img_h / self._img_w)

    def set_fov(self, hfov_deg: float) -> np.ndarray:
        f = mdp.focal_length_for_fov(hfov_deg, self._h_aperture)
        self._camera.GetFocalLengthAttr().Set(float(f))
        f_read = float(self._camera.GetFocalLengthAttr().Get())
        fx = self._img_w * f_read / self._h_aperture
        return np.array([[fx, 0.0, self._img_w / 2.0], [0.0, fx, self._img_h / 2.0], [0.0, 0.0, 1.0]])

    def set_camera_pose(self, T_wc_usd: np.ndarray) -> None:
        quat_xyzw = SSTR.from_matrix(T_wc_usd[:3, :3]).as_quat()
        setDefaultOps(UsdGeom.Xformable(self._camera_prim), T_wc_usd[:3, 3], quat_xyzw, (1.0, 1.0, 1.0))

    def read_camera_pose(self) -> np.ndarray:
        M = UsdGeom.Xformable(self._camera.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        T = _gf_to_numpy(M)
        t = M.ExtractTranslation()
        if not np.allclose(T[:3, 3], [t[0], t[1], t[2]], atol=1e-6):
            raise RuntimeError("MELD: pose matrix layout check failed (translation is not in the last column).")
        return T

    def check_camera_pose(self, T_wc_usd: np.ndarray) -> None:
        """Stop if USD does not hold the pose we asked for (wrong axis or quaternion convention)."""
        M = UsdGeom.Xformable(self._camera.GetPrim()).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        fwd = np.array(M.TransformDir(Gf.Vec3d(0, 0, -1)))
        up = np.array(M.TransformDir(Gf.Vec3d(0, 1, 0)))
        pos = np.array(M.ExtractTranslation())
        e_f, e_u = _angle_deg(fwd, -T_wc_usd[:3, 2]), _angle_deg(up, T_wc_usd[:3, 1])
        e_p = float(np.linalg.norm(pos - T_wc_usd[:3, 3]))
        if e_f > 0.2 or e_u > 0.2 or e_p > 2e-3:
            raise RuntimeError(
                f"MELD: camera pose read-back mismatch (forward {e_f:.2f} deg, up {e_u:.2f} deg, position "
                f"{e_p * 1000:.1f} mm). The camera or its parents use a transform this script does not expect."
            )

    # --------------------------------------------------------------------- sun
    def aim_sun(self, elev_deg: float, az_deg: float) -> np.ndarray:
        """Point the distant light so that light arrives FROM (elev, az). Returns the measured to-sun vector."""
        to_sun = mdp.sun_direction(elev_deg, az_deg)
        light_prim = self._sun_lux.GetPrim()
        # a UsdLux.DistantLight emits along its local -Z, so its local +Z must point at the sun
        C = _gf_to_numpy(UsdGeom.Xformable(light_prim).GetLocalTransformation())[:3, :3]
        W = mdp.rotation_with_z(to_sun)
        candidates = [W @ C.T, (W @ C.T).T, C.T @ W, (C.T @ W).T]
        best = None
        for P in candidates:
            x, y, z, w = SSTR.from_matrix(P).as_quat()
            set_xform_ops(self._sun_prim, Gf.Vec3d(0, 0, 0), Gf.Quatd(float(w), Gf.Vec3d(float(x), float(y), float(z))),
                          Gf.Vec3d(1, 1, 1))
            Mw = UsdGeom.Xformable(light_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            measured = np.array(Mw.TransformDir(Gf.Vec3d(0, 0, 1)))
            err = _angle_deg(measured, to_sun)
            if best is None or err < best[0]:
                best = (err, measured)
            if err < 0.3:
                return measured / np.linalg.norm(measured)
        raise RuntimeError(f"MELD: could not aim the sun (best error {best[0]:.2f} deg). Sun prim layout changed?")

    def set_exposure(self, elev_deg: float, exposure_factor: float, exposure_scale: float) -> float:
        base_i, base_e = float(self._sun_settings.intensity), float(self._sun_settings.elevation)
        value = mdp.sun_intensity(base_i, base_e, elev_deg, exposure_factor * exposure_scale)
        self._sun_lux.GetIntensityAttr().Set(value)
        return value

    # ------------------------------------------------------------------- world
    def new_world(self) -> np.ndarray:
        """New random terrain and rocks. Returns the height map H[yi, xi] (world z at x = xi*res, y = yi*res)."""
        self.switch_terrain(-1)
        return np.flip(np.asarray(self.dem), 0).astype(np.float32).copy()

    def height(self, x: float, y: float) -> float:
        return float(self.get_terrain_height((float(x), float(y))))

    def randomize(self) -> None:  # the default per-frame randomization must never run in drive mode
        raise RuntimeError("MELD drive mode does not use randomize().")


class MELD_DriveSimulationManager:
    """Replaces SDG_SimulationManager when the mode config contains a `meld_drive` section."""

    def __init__(self, cfg, simulation_app) -> None:
        self.simulation_app = simulation_app
        self.generation_settings = cfg["mode"]["generation_settings"]
        self.opts: Dict = dict(cfg["mode"]["meld_drive"])
        self.env_seed = int(cfg["environment"].get("seed", 0))
        self.timeline = omni.timeline.get_timeline_interface()
        self.world = World(stage_units_in_meters=1.0)
        self.physics_ctx = self.world.get_physics_context()
        self.physics_ctx.set_solver_type("PGS")
        self.world.reset()

        self.LC = MELD_LunaryardDrive(
            **cfg["environment"],
            flares_settings=cfg["rendering"]["lens_flares"],
            camera_settings=cfg["mode"]["camera_settings"],
        )
        self.LC.load()
        for _ in range(100):
            self.world.step(render=True)

        if len(self.generation_settings.camera_names) != 1:
            raise RuntimeError("MELD drive mode expects exactly one camera.")
        self.cam_name = self.generation_settings.camera_names[0]
        w, h = self.generation_settings.camera_resolutions[0]
        self.LC.prepare_camera(w, h)
        self.generation_settings.prim_path = self.LC.scene_name + "/" + self.generation_settings.prim_path
        self.AL = AutonomousLabeling(self.generation_settings)
        self.AL.load()
        for needed in ("rgb", "depth"):
            if self.cam_name + "_" + needed not in self.AL.annotators:
                raise RuntimeError(f"MELD drive mode needs the '{needed}' annotator in annotators_list.")

        if bool(self.opts.get("disable_auto_exposure", True)):
            try:  # fixed exposure: brightness must only change through the sun and the exposure factor
                import carb

                carb.settings.get_settings().set("/rtx/post/histogram/enabled", False)
            except Exception as err:  # pragma: no cover
                print(f"[MELD] could not disable auto exposure: {err}")

        plan_over = dict(self.opts.get("plan", {}) or {})
        for k, v in list(plan_over.items()):
            if isinstance(v, list):
                plan_over[k] = tuple(tuple(i) if isinstance(i, list) else i for i in v)
        lab = self.LC.stage_settings
        plan_over.setdefault("map_size_m", float(min(lab.lab_length, lab.lab_width)))
        self.plan_cfg = mdp.DriveConfig(**plan_over)
        self.plan_cfg.validate()

        self.out_dir = self.AL.data_dir
        self.rows: Dict[str, List] = {k: [] for k in (
            "world_index", "drive_index", "leg_index", "frame_in_drive", "T_wc_usd", "T_wc_usd_planned", "K",
            "to_sun", "sun_elev_deg", "sun_az_deg", "sun_intensity", "hours_since_first_leg")}
        self.plans: List[Dict] = []
        self.n_frames = 0
        print(f"[MELD] writing to {self.out_dir}")

    # ---------------------------------------------------------------- helpers
    def _step(self, n: int) -> None:
        for _ in range(int(n)):
            self.world.step(render=True)

    def _annotators_ready(self) -> bool:
        for _cam, _name, annot in self.AL.annotators.values():
            data = annot.get_data()
            if isinstance(data, dict):
                data = data.get("data", None)
            if data is None or np.asarray(data).size == 0:
                return False
        return True

    def _writer_total(self, name: str) -> int:
        w = self.AL.synthetic_writers[self.cam_name][name]
        return max(w.folder_counter - 1, 0) * w.element_per_folder + w.counter

    def _record(self) -> None:
        for _ in range(50):
            if self._annotators_ready():
                break
            self._step(1)
        else:
            raise RuntimeError("MELD: the annotators returned no data for 50 frames.")
        self.AL.record()
        self.n_frames += 1
        for name in ("rgb", "depth"):
            if self._writer_total(name) != self.n_frames:
                raise RuntimeError(
                    f"MELD: the {name} writer has {self._writer_total(name)} files but {self.n_frames} frames "
                    f"were recorded. Files and labels would be misaligned, stopping."
                )

    def _save(self, final: bool = False) -> None:
        arrays = {k: np.asarray(v) for k, v in self.rows.items()}
        tmp = os.path.join(self.out_dir, "meld_frames_tmp.npz")
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, os.path.join(self.out_dir, "meld_frames.npz"))
        w, h = self.generation_settings.camera_resolutions[0]
        session = dict(
            env_seed=self.env_seed, width=int(w), height=int(h), n_frames=self.n_frames, complete=bool(final),
            plan_config={k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(self.plan_cfg).items()},
            drives=self.plans, settle_steps=int(self.opts.get("settle_steps", 2)),
            terrain_resolution_m=float(self.LC.stage_settings.resolution),
            pose_convention="T_wc_usd: camera-to-world, column vectors, USD camera axes (+X right, +Y up, -Z forward)",
            depth="OmniLRS depth annotator = distance_to_image_plane (metres)",
            time_saved=time.strftime("%Y-%m-%d %H:%M:%S"),
        )
        with open(os.path.join(self.out_dir, "meld_session.json"), "w") as f:
            json.dump(session, f, indent=1, default=float)

    # -------------------------------------------------------------------- run
    def run_simulation(self) -> None:
        o = self.opts
        settle = int(o.get("settle_steps", 2))
        max_frames = int(o.get("max_frames", 0))
        exposure_scale = float(o.get("exposure_scale", 1.0))
        self.timeline.play()
        for _ in range(200):
            self._step(1)
            if self.world.is_playing():
                break
        else:
            raise RuntimeError("MELD: the simulation did not start playing.")

        checked = False
        world_start, num_worlds = int(o.get("world_start", 0)), int(o.get("num_worlds", 1))
        for _skip in range(world_start):          # keep world j identical no matter how runs are batched
            self.LC.new_world()
        t0 = time.time()
        for world_index in range(world_start, world_start + num_worlds):
            if not self.simulation_app.is_running():
                break
            heightmap = self.LC.new_world()
            np.save(os.path.join(self.out_dir, f"world_{world_index:04d}_heightmap.npy"), heightmap)
            self._step(int(o.get("world_settle_steps", 20)))
            rng = np.random.default_rng([self.env_seed, world_index, 104729])
            for plan in mdp.plan_world(self.env_seed, world_index, self.plan_cfg):
                K = self.LC.set_fov(plan.hfov_deg)
                frame_in_drive = 0
                for leg_index, leg in enumerate(plan.legs):
                    to_sun = self.LC.aim_sun(leg.sun_elev_deg, leg.sun_az_deg)
                    intensity = self.LC.set_exposure(leg.sun_elev_deg, plan.exposure_factor, exposure_scale)
                    poses = mdp.leg_camera_poses(leg, plan, self.plan_cfg, self.LC.height, rng)
                    self.LC.set_camera_pose(poses[0])
                    self._step(int(o.get("leg_settle_steps", 8)))
                    for i in range(len(leg)):
                        self.LC.set_camera_pose(poses[i])
                        if not checked:
                            self.LC.check_camera_pose(poses[i])
                            checked = True
                        self._step(settle)
                        T_read = self.LC.read_camera_pose()
                        self._record()
                        r = self.rows
                        r["world_index"].append(world_index); r["drive_index"].append(plan.drive_index)
                        r["leg_index"].append(leg_index); r["frame_in_drive"].append(frame_in_drive)
                        r["T_wc_usd"].append(T_read); r["T_wc_usd_planned"].append(poses[i]); r["K"].append(K)
                        r["to_sun"].append(to_sun); r["sun_elev_deg"].append(leg.sun_elev_deg)
                        r["sun_az_deg"].append(leg.sun_az_deg); r["sun_intensity"].append(intensity)
                        r["hours_since_first_leg"].append(leg.hours_since_first_leg)
                        frame_in_drive += 1
                        if max_frames and self.n_frames >= max_frames:
                            break
                    if max_frames and self.n_frames >= max_frames:
                        break
                self.plans.append(plan.summary())
                self._save()
                rate = (time.time() - t0) / max(self.n_frames, 1)
                print(f"[MELD] world {world_index} drive {plan.drive_index} ({plan.kind}) done: "
                      f"{self.n_frames} frames so far, {rate:.2f} s/frame", flush=True)
                if max_frames and self.n_frames >= max_frames:
                    break
            if max_frames and self.n_frames >= max_frames:
                break
        self._save(final=True)
        self.timeline.stop()
        print(f"[MELD] finished: {self.n_frames} frames in {self.out_dir}")
