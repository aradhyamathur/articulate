"""CLI: python run_articulate.py MESH.stl OUT_DIR [--redetect] [--height 150] [--joints waist,neck,...]"""
import argparse, json, sys

from articulate.config import Config
from articulate.pipeline import Job


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mesh")
    ap.add_argument("out")
    ap.add_argument("--redetect", action="store_true", help="ignore cached joints.json")
    ap.add_argument("--height", type=float, default=None, help="rescale figure to this height (mm)")
    ap.add_argument("--preset", default=None, choices=["4", "5", "6", "10", "12", "14"],
                    help="4: shoulders+hips, 5: +neck, 6: +waist, 10: +elbows/knees, 12: +wrists, 14: +ankles")
    ap.add_argument("--joints", default=None, help="comma separated joint list (overrides preset)")
    ap.add_argument("--gap", type=float, default=None)
    ap.add_argument("--relief", action="store_true",
                    help="G.I. Joe-style joint relief: V-notch/chamfer at joint seams + slight thinning")
    ap.add_argument("--relief-angle", type=float, default=None, help="notch half-angle in degrees (default 15)")
    ap.add_argument("--relief-thin", type=float, default=None, help="skin thinning near joints in mm (default 0.3)")
    ap.add_argument("--voxels", type=int, default=None)
    ap.add_argument("--no-limb-bound", action="store_true",
                    help="cut limb joints with unbounded planes (old behaviour; arms/legs touching the body may take torso)")
    ap.add_argument("--no-auto-relief", action="store_true",
                    help="don't chamfer cup rims of joints whose motion is blocked by their parent (egg-cup trim)")
    ap.add_argument("--no-lock", action="store_true", help="no lock-in nubs on ball pegs / hinge tongues")
    ap.add_argument("--lock-interference", type=float, default=None,
                    help="how far lock nubs press into the mating surface in mm (default 0.08)")
    ap.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"],
                    help="where the pose network runs: auto (default: GPU if usable, CPU fallback)")
    ap.add_argument("--no-joint-tests", action="store_true",
                    help="don't export the per-joint test coupons (OUT/joint_tests/)")
    ap.add_argument("--no-timestamped", action="store_true",
                    help="don't also copy the part STLs into OUT/exports/YYYYmmdd-HHMMSS/")
    a = ap.parse_args()
    cfg = Config()
    if a.height: cfg.target_height = a.height
    if a.preset:
        from articulate.skeleton import PRESETS
        cfg.joints = list(PRESETS[a.preset])
    if a.joints: cfg.joints = a.joints.split(",")
    if a.gap: cfg.gap = a.gap
    if a.relief: cfg.relief = True
    if a.relief_angle is not None: cfg.relief_angle_deg = a.relief_angle
    if a.relief_thin is not None: cfg.relief_thin = a.relief_thin
    if a.voxels: cfg.voxels_long_axis = a.voxels
    if a.no_timestamped: cfg.export_timestamped = False
    if a.no_limb_bound: cfg.limb_bound = False
    if a.no_auto_relief: cfg.auto_relief = False
    if a.no_lock: cfg.lock = False
    if a.lock_interference is not None: cfg.lock_interference = a.lock_interference
    if a.no_joint_tests: cfg.joint_tests = False
    if a.device: cfg.device = a.device
    rep = Job(a.mesh, a.out, cfg).run(force_detect=a.redetect)
    print(json.dumps(rep["summary"], indent=1))
    sys.exit(0 if rep["pass"] else 2)


if __name__ == "__main__":
    main()
