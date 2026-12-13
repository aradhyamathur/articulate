# articulate — humanoid mesh → printable articulated figure

Takes a single (statue-like) humanoid mesh — armour, capes, weapons, fantasy
or mecha characters, any pose — finds the joints, cuts the model into rigid
parts with real joint hardware, and verifies that the result assembles, moves,
prints and still looks like the original.

```
conda activate artic
python run_articulate.py data/sunblade.stl out/sunblade                # auto, 12 joints
python run_articulate.py model.stl out/x --preset 6 --height 150        # 6 joints, print at 150 mm
python run_articulate.py model.stl out/x --relief                       # G.I. Joe-style joint relief
python run_articulate.py model.stl out/x --lock-interference 0.05 --device cpu   # looser nubs, CPU only
python -m articulate.ui --mesh model.stl                                # browser UI on :8080
```

## Pipeline

| stage | what happens | module |
|---|---|---|
| load | repair to a closed 2-manifold solid (manifold3d, pymeshlab fallback), optional rescale, decimated proxy for analysis | `meshio.py` |
| joints | render ~36 views → RTMPose-x (Halpe-26, Human-Art YOLOX detector) → left/right flip synchronisation → RANSAC triangulation; orientation hypotheses (Z/Y/X up, camera roll) ranked by skeleton plausibility (bones inside solid, L/R symmetry, view consensus); joints snapped to limb medial axis; suspect landmarks flagged. Pose network on CUDA if usable, else CPU; runs in a child process so its memory is freed | `render.py` `pose2d.py` `joints3d.py` `device.py` |
| manual fallback | UI: click on the mesh to place each landmark (placed mid-way through the limb along the view ray), drag gizmos to refine | `ui.py` |
| joint specs | centre, cut normal, hinge axis, knob radius; **limb bound** for shoulders/hips; **knob budget** for cups sharing a part; hardware sizes (or skip + required scale) | `rig.py` |
| segment | voxel solid → watershed on the distance transform seeded by thick bone tubes **and** by every joint's knuckle/cup (no basin can flood through a joint) → analytic joint fields (with the limb-bounded child side) blended in (CSG: a joint only splits parent ∪ child) → plane propagation, cup connectivity at the real cut level, island repair → stem routing | `segment.py` `rig.py` |
| build | part = solid ∩ region (exact booleans); joint hardware + lock-in nubs; stray crumbs re-attached or dropped | `build.py` |
| validate | see below | `validate.py` |
| egg-cup trim | joints stopped by their own cup get a rim chamfer, rebuilt + re-validated per round, kept only if it helps | `pipeline.py` |
| export | `parts/*.stl`, `joint_tests/`, `assembly.glb`, `rig.json`, `figure.urdf`, `report.json`, `preview.png`, timestamped copy | `export.py` |

### Joint designs

* **ball** (neck, shoulders, wrists, hips, ankles, waist): the child's limb end
  becomes a sphere (knob) seated in a cup in the parent, so it rotates about
  the joint centre without the cut faces colliding.  Retention: a ball peg on
  a stem belongs to the parent and snaps into a cavity inside the knob through
  an insertion channel (`snap_ratio` × ball radius).  A stem-clearance cone is
  added only as wide as stays `min_wall` inside the surface (never breaks out).
  The stem is routed (≤10° off the cut normal) into the parent's material;
  internal voids (gaps between armour plates) are bridged by an anchor boss
  that is clipped to the figure's closed envelope (never visible).
* **hinge** (elbows, knees): three-knuckle hinge — fork / tongue / fork — whose
  contact surfaces are cylinders about the axis or planes normal to it, plus a
  through-pin (separate printed part, or filament) with snug holes in the forks
  and free hole in the tongue.
* **peg** (fallback for very thin limbs): twist-only peg.
* joints too thin for any hardware are skipped and the scale that would
  allow them is reported.

### Limb-bounded cuts (on by default, `--no-limb-bound`)

A trunk joint's cut (shoulders, hips) is not an
infinite half-space beyond the cut plane: it stops at a plane parallel to the
limb on its medial side (towards the body axis), just past the limb's own
medial surface. The limb's half-width is measured from cross-section rays
pointing away from the body. Without it, arms hanging against the torso (or
legs pressed together) take whole slabs of the torso with them, because the
tilted shoulder/hip cut plane runs through the body beside the limb. The bound
is only used where body material actually lies beside the limb on the child
side of the cut; free limbs keep the plain, twist-symmetric cut.

### Knob budget

Ball knobs whose cups are carved into the same parent (waist + both hips in
the pelvis, neck + shoulders in the chest) are shrunk until they no longer
intersect (never below 0.8 × the limb radius). Short torsos otherwise end up
as a hollow shell around overlapping cups with nothing left to anchor the
ball pegs.

### Egg-cup trim (auto relief, on by default, `--no-auto-relief`)

After validation, every ball/hinge joint whose tilt/flex range is below target
(`rom_target_ball_deg` 60, `rom_target_hinge_deg` 100) **and** is stopped by
its own parent gets the relief chamfer on its cup rim only (no skin thinning),
starting at 15° and growing 10° per round up to 35°. A notch is kept only
where it widens the range and no check that passed starts failing; otherwise
it is reverted. Limbs that are stopped by the body itself (arms against the
torso) are not helped by this and say so in the log.

### Lock-in nubs (on by default, `--no-lock`, `--lock-interference MM`)

Tiny bumps that press into the mating surface by `lock_interference`
(default 0.08 mm) so joints hold a pose instead of flopping:
* ball: 4 nubs on the ball peg's equator (perpendicular to the stem),
  pressing into the child's cavity wall;
* hinge: 2 nubs on each face of the child tongue, rubbing on the forks.

The interference check subtracts the nubs' designed overlap, and the ROM and
pull-off sweeps ignore it; `report.json` → `lock` lists the nubs per joint.
Raise the interference for a stiffer hold, lower it (or 0) if a test print is
too tight.

### Joint test coupons (on by default, `--no-joint-tests`)

Every joint is also cut out of the finished parts as a small test print in
`OUT/joint_tests/` (and in the timestamped export): `<joint>__parent_<part>.stl`,
`<joint>__child_<part>.stl` and `<joint>__pin.stl` for hinges, in assembled
position with flat crop faces for the print bed. They carry exactly the same
cup, ball peg, pin holes, relief and lock nubs as the figure, so a quick
print shows whether the snap-in, hold and range of motion are right before
printing the whole figure. `JOINT_TESTS.txt` lists the hardware sizes.

### Joint relief (`--relief`, off by default)

Action-figure style (G.I. Joe): material right at each joint seam is cut back
so limbs bend further and parts slide under each other.

* **notch / chamfer** — hinge: V-notch about the hinge axis,
  `|h| < tan(a)·(rho - R_k)` (front and back of knees/elbows); ball: conical
  chamfer around the knob seam, `|h| < tan(a)·(|d| - R_k)`. Half-angle `a`
  = `--relief-angle` (default 15°).
* **skin thinning** — the outer skin near the joint is thinned by
  `--relief-thin` (default 0.3 mm), tapering to zero at the zone edge, and
  only where the local material is at least `thin + min_wall` deep (thin
  armour plates are never cut through).
* Only the joint's own parent and child are touched (weapons/capes inside the
  zone are not), hardware is untouched, and the fidelity check books the
  removal as `relief`, not as lost features.

On the champion (measured before limb bounds / egg-cup trim / nubs): total range of motion 2830° → 3040° (left knee +50°, neck
tilt +40°, left elbow +30°, right hip tilt +30°) with every check still passing.

### Presets

`4` shoulders + hips · `5` + neck · `6` + waist · `10` + elbows, knees ·
`12` + wrists · `14` + ankles (`--preset N`, or `--joints a,b,c`).

### Checks (report.json)

* every exported STL re-loaded: watertight, consistent winding, strictly
  edge-manifold, positive volume, accepted by manifold3d (sheets that only touch
  are separated so STL welding can't create non-manifold edges)
* rest-pose interference between all parts and pins (exact booleans)
* hardware integrity: ball inside parent and free in the child cavity, pin
  supported by parent forks and child tongue
* minimum walls, snap ratio, fork/tongue widths
* range of motion per DOF (voxel sweep of the child subtree against everything
  else), with the **blocking part** and contact location for each limit
* **self-collision in combined poses**: random poses with all joints moving
  inside their measured ranges; per part pair the fraction of poses in which
  they interpenetrate (non-adjacent pairs, e.g. hand~thigh, are headlined)
* disassembly: each child can be pulled off along its insertion axis
* **fidelity vs. the original mesh**: exact volume accounting (lost = gaps,
  hardware, *lost features*), uncovered original surface (clustered + located),
  visible added material
* stray shells (loose crumbs) per part

## UI (viser, browser)

* **Mesh** — load, inspect (tris, watertight, boundary / non-manifold edges),
  **Make manifold** (staged repair: duplicate / non-manifold faces and
  vertices, hole closing, local cut-and-re-cap of edges that still fail,
  voxel rebuild only as a last resort), quadric decimation (target count or
  ratio, quality, boundary), revert, save.
* **Joints** — preset, output dir, rescale, auto-detect, edit landmarks with
  gizmos, **manual annotation** (click-to-place, auto-advance, remove, finish).
  Low-confidence or suspect detections are called out.
* **Build** — gap, clearance, min wall, knob factor, snap ratio, voxel
  resolution → build; open previous results.
* **Assembly** — part toggles, explode, per-joint sliders limited to the
  measured range of motion, joint markers, report summary (ROM + blocking part
  per joint, self-collision pairs). In the exploded view the hinge pins slide
  out along their axes with arrows to their holes (labelled with the pin
  diameter) and arrows show where each child snaps onto its ball peg.
* **Build** also has the joint-relief options (enable, notch angle, thinning),
  *Fit, lock-in & test prints* (limb-bounded cuts, egg-cup trim, lock-in nubs
  + interference, joint test coupons) and the *Timestamped STL export* toggle
  (on by default).
* Long tasks show an animated progress bar and loading toasts; loading a new
  mesh clears the previous assembly.

## Outputs

`parts/*.stl` (body parts + `pin_<joint>.stl` hinge pins — print them or use
metal rod / filament of the same diameter; ball pegs are part of the parent
body part), `assembly.glb`, `rig.json`, `figure.urdf`, `report.json`,
`preview.png`, `joints.json` (editable landmarks), `log.txt`,
`joint_tests/` (per-joint test coupons + `JOINT_TESTS.txt`).

By default every build also writes **all parts as separate STLs** (body parts
and hinge pins) into a fresh timestamped folder `OUT/exports/YYYYmmdd-HHMMSS/`,
together with `PARTS.txt` (part list, pin diameters, pass/fail), `report.json`,
`rig.json`, `figure.urdf`, `preview.png` and `joints.json`, so earlier builds are
never overwritten. Turn off with `--no-timestamped` or the UI's *Timestamped STL
export* checkbox. A timestamped folder can be opened in the UI like any result.

Methodology write-up: [`docs/methodology.pdf`](docs/methodology.pdf)
(source `docs/methodology.tex`).

## Notes

* Generated models are often small (Meshy exports 50 mm); joint hardware needs
  a minimum wall, so use `--height` (e.g. 120–180 mm) for slim figures.
* Default clearances (gap 0.25 mm, hardware 0.15 mm) suit resin / fine FDM;
  raise them for coarse FDM.
* Memory: peak ≈ 3.3–3.5 GB for a 1.27M-triangle model and ≈ 3.6 GB for the
  12-joint champion at 260 voxels (including egg-cup rounds and export; was
  9.8 / 6 GB). Run one build at a time on a 14 GB machine. Point-in-solid checks run on parts cropped
  around each joint (full-resolution ray casting took > 6 GB), the voxelised
  parts are freed after validation, and the lost-material classification is
  voxel based (decomposing the exact gap network blew past 18 GB). `[mem]`
  lines in `log.txt` show current / peak RSS per validation step.
* Environment: conda env `artic` (python 3.11, trimesh, manifold3d, pymeshlab,
  scikit-image, shapely, rtmlib + `onnxruntime-gpu[cuda,cudnn]` (not plain
  `onnxruntime`; the GPU package also provides the CPU fallback), pyrender/EGL, viser).
* Docs: `docs/methodology.pdf` is built with
  `tectonic -X compile docs/methodology.tex` (conda env `texbuild`).
* GPU: `--device auto` (default) runs the pose network on CUDA when ONNX Runtime
  can create a CUDA session, otherwise on CPU (`--device cpu` forces it; the UI
  has a *Pose network device* dropdown). On an RTX 3070 Ti laptop GPU this is
  ~54 ms vs ~1030 ms per render (19x), keypoints identical to < 1 px, so joint
  detection takes seconds instead of minutes. Rendering already uses the GPU
  (EGL). Segmentation, booleans and validation stay on the CPU: they take
  seconds (manifold3d is already multithreaded), not worth a GPU array
  dependency.
