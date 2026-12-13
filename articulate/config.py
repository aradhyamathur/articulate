"""Engine parameters (all lengths in model units; STL from Meshy is mm)."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

from .skeleton import DEFAULT_JOINTS


@dataclass
class Config:
    joints: list = field(default_factory=lambda: list(DEFAULT_JOINTS))
    target_height: float | None = None  # rescale model so its height equals this (mm)
    voxels_long_axis: int = 260          # segmentation grid resolution
    gap: float = 0.25                    # clearance between moving surfaces (mm)
    hw_clearance: float = 0.15           # clearance for pins / ball pegs (mm, radial)
    min_wall: float = 0.8                # minimum printable wall (mm)
    knob_factor: float = 1.3             # knob radius vs inscribed limb radius
    tongue_fraction: float = 0.36        # hinge tongue width / limb width
    snap_ratio: float = 0.86             # socket opening radius / ball radius
    ball_fraction: float = 0.5           # ball peg radius / knob radius
    pin_fraction: float = 0.3            # pin radius / knob radius
    pin_min_r: float = 0.5
    pin_max_r: float = 1.0               # 1.0 -> 2 mm pin (or 1.75 mm filament w/ clearance)
    rom_step_deg: float = 10.0
    rom_max_deg: float = 150.0
    rom_tol_frac: float = 0.002          # allowed interference / child volume
    n_views_az: int = 12
    view_elevations: tuple = (-15, 10, 35)
    render_size: int = 512
    pose_mode: str = "performance"       # rtmlib: lightweight | balanced | performance
    device: str = "auto"                 # pose network: auto (CUDA if usable, else CPU) | cuda | cpu
    detect_subprocess: bool = True       # run detection in a child process (frees GPU runtime memory)
    # G.I. Joe-style joint relief (off by default): V-notch / cone chamfer
    # around each joint seam + optional slight thinning of the skin near the
    # joint so parts rotate further and slide under each other
    relief: bool = False
    relief_angle_deg: float = 15.0
    relief_thin: float = 0.3
    pose_samples: int = 64               # random combined poses for self-collision check
    up_axis: tuple | None = None         # force model up axis, e.g. (0,0,1)
    # also write every part (bodies + pins) as its own STL into a fresh
    # timestamped folder OUT/exports/YYYYmmdd-HHMMSS/ so earlier builds are kept
    export_timestamped: bool = True
    # limb-bounded cutters: a limb joint's cut stops at a plane on the limb's
    # medial side, so arms/legs resting against the body never take torso
    limb_bound: bool = True
    # "egg-cup" auto relief: after validation, a ball/hinge joint whose motion
    # is stopped by its own parent/child (cup rim, limb seam) gets a cone /
    # V-notch chamfer of the cup rim only on that joint; the angle grows per
    # round and a change is kept only if the range improves and no check breaks
    auto_relief: bool = True
    rom_target_ball_deg: float = 60.0    # wanted span (max-min) per tilt axis
    rom_target_hinge_deg: float = 100.0  # wanted flex span
    auto_relief_start_deg: float = 15.0
    auto_relief_step_deg: float = 10.0
    auto_relief_max_deg: float = 35.0
    auto_relief_rounds: int = 3
    # lock-in nubs: tiny bumps on the ball peg equator / hinge tongue faces
    # that press into the mating surface by lock_interference (friction hold)
    lock: bool = True
    lock_interference: float = 0.08
    # joint test coupons: each joint cropped out (parent piece, child piece,
    # pin) into OUT/joint_tests/ for a quick fit / lock-in test print
    joint_tests: bool = True

    def to_dict(self):
        return asdict(self)
