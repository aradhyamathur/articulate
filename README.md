# articulate — humanoid mesh → printable articulated figure

Takes a single (statue-like) humanoid mesh — armour, capes, weapons, fantasy
or mecha characters, any pose — finds the joints, cuts the model into rigid
parts with real joint hardware, and verifies that the result assembles, moves,
prints and still looks like the original.

```
conda activate artic
python run_articulate.py data/sunblade.stl out/sunblade                # auto, 12 joints
python run_articulate.py model.stl out/x --preset 6 --height 150        # 6 joints, print at 150 mm
python -m articulate.ui --mesh model.stl                                # browser UI on :8080
```

## Pipeline

| stage | what happens | module |
|---|---|---|
| load | repair to a closed 2-manifold solid (manifold3d, pymeshlab fallback), optional rescale, decimated proxy for analysis | `meshio.py` |
| joints | render ~36 views → RTMPose-x (Halpe-26, Human-Art YOLOX detector) → left/right flip synchronisation → RANSAC triangulation; orientation hypotheses (Z/Y/X up, camera roll) ranked by skeleton plausibility (bones inside solid, L/R symmetry, view consensus); joints snapped to limb medial axis; suspect landmarks flagged | `render.py` `pose2d.py` `joints3d.py` |
| manual fallback | UI: click on the mesh to place each landmark (placed mid-way through the limb along the view ray), drag gizmos to refine | `ui.py` |
| segment | voxel solid → watershed on the distance transform seeded by thick bone tubes **and** by every joint's knuckle/cup (no basin can flood through a joint) → analytic joint fields blended in (CSG: a joint only splits parent ∪ child) → plane propagation, cup connectivity at the real cut level, island repair → stem routing | `segment.py` `rig.py` |
| build | part = solid ∩ region (exact booleans); joint hardware; stray crumbs re-attached or dropped | `build.py` |
| validate | see below | `validate.py` |
| export | `parts/*.stl`, `assembly.glb`, `rig.json`, `figure.urdf`, `report.json`, `preview.png` | `export.py` |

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
* range of motion per DOF (voxel sweep of the child subtree against everything else)
* disassembly: each child can be pulled off along its insertion axis
* **fidelity vs. the original mesh**: exact volume accounting (lost = gaps,
  hardware, *lost features*), uncovered original surface (clustered + located),
  visible added material
* stray shells (loose crumbs) per part

## UI (viser, browser)

* **Mesh** — load, inspect (tris, watertight, boundary / non-manifold edges),
  quadric decimation (target count or ratio, quality, boundary), revert, save.
* **Joints** — preset, output dir, rescale, auto-detect, edit landmarks with
  gizmos, **manual annotation** (click-to-place, auto-advance, remove, finish).
  Low-confidence or suspect detections are called out.
* **Build** — gap, clearance, min wall, knob factor, snap ratio, voxel
  resolution → build; open previous results.
* **Assembly** — part toggles, explode, per-joint sliders limited to the
  measured range of motion, joint markers, report summary.

## Notes

* Generated models are often small (Meshy exports 50 mm); joint hardware needs
  a minimum wall, so use `--height` (e.g. 120–180 mm) for slim figures.
* Default clearances (gap 0.25 mm, hardware 0.15 mm) suit resin / fine FDM;
  raise them for coarse FDM.
* Environment: conda env `artic` (python 3.11, trimesh, manifold3d, pymeshlab,
  scikit-image, rtmlib + onnxruntime, pyrender/EGL, viser).
