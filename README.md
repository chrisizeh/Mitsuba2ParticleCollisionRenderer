# Mitsuba2ParticleCollisionRenderer

Render particle-collision events as 3D calorimeter and tracker hit clouds, with
energy, timing, and particle-truth coloring, interactive camera controls, and
time-reveal videos.

This project extends [Tolga Birdal's Mitsuba2PointCloudRenderer](https://github.com/tolgabirdal/Mitsuba2PointCloudRenderer).
The collision renderer uses **Mitsuba 3**; the original Mitsuba 2 object-rendering
scripts are retained for compatibility. The repository name reflects that origin.

## Example renders

### Energy

![Collision event 15 colored by energy, with gray tracker hits](docs/images/collision-energy.png)

Event 15 with calorimeter hits colored by energy and tracker hits in gray (256 samples per pixel).

### Hit timing

![Collision event 15 colored by hit time](docs/images/collision-time.png)

The same event view colored by hit time (256 samples per pixel).

### Particle truth

![Selected particle ancestry groups in event 15, with other hits in gray](docs/images/collision-truth.png)

Selected primary ancestry groups in event 15 receive distinct colors; other hits
remain gray (256 samples per pixel). This example uses a different camera view.
These are saved renderer outputs, not schematic illustrations.

## Setup

Use Python 3.10 or newer for the collision renderer and camera tuner.

```bash
git clone https://github.com/chrisizeh/Mitsuba2ParticleCollisionRenderer.git
cd Mitsuba2ParticleCollisionRenderer
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy Pillow OpenEXR mitsuba matplotlib polars
```

Particle ancestry coloring with `--particles` additionally requires ColliderML
and its `colliderml.physics.assign_primary_ancestor` helper in the active Python
environment. MP4 output requires `ffmpeg` on `PATH`. The optional
`convert_histo.py` ROOT conversion script also requires `awkward` and `uproot`;
edit its input and output paths for your data.

## Quick start

Replace the uppercase filenames with your event files. Event data is not bundled.

```bash
# Render a calorimeter event with its tracker hits.
python render_colliderml_event.py CALO_HITS.parquet \
  --event-id 15 --tracker-hits TRACKER_HITS.parquet \
  --color-by energy --camera overall --spp 256 \
  --output mitsuba_preview/collision_energy.png

# Choose a camera interactively, then render from the tuner.
python tune_colliderml_camera.py CALO_HITS.parquet \
  --event-id 15 --tracker-hits TRACKER_HITS.parquet

# Inspect all rendering options.
python render_colliderml_event.py --help
```

Generated renders, scene XML files, and video frames stay in the ignored
`mitsuba_preview/` directory. The curated examples above are tracked in
`docs/images/`.

## ColliderML event renderer

`render_colliderml_event.py` is the ColliderML-specific path for Mitsuba 3. It
accepts calorimeter parquet directly, legacy `(N, 3)` arrays, and structured
NumPy arrays containing fields such as `x`, `y`, `z`, `total_energy`,
`detector`, `color_group`, and `source_class`. Use `--event-id` when reading a
multi-event parquet.

Unlike the generic object renderer, it keeps the detector origin and axis
ratios, places the beam axis horizontally, and uses a fixed hit radius. Hits
are batched as instances of a compact material palette, so batching changes
neither coordinates nor hit count. All hits are kept by default; `--max-hits`
enables reproducible energy-aware selection only when explicitly requested.
The default color mode maps log energy to a continuous dark-blue-to-warm scale,
and the default PNG background is white. Use `--background transparent`,
`--background charcoal`, or `--background black` for other presentation needs.
Each camera automatically receives an aspect ratio fitted to its projected hit
bounds; `--fixed-aspect` restores the exact `--width` by `--height` dimensions.
The `endcap-positive` and `endcap-negative` cameras use mirrored elevated,
three-quarter views from beyond the selected endcap, looking inward toward the
detector midpoint. The camera changes, but all event hits remain in both scenes;
use `--camera endcaps` to render both directions.

Tracker hits can be added as a second layer with `--tracker-hits`. Parquet
inputs are filtered to the calorimeter event ID, use the same spatial transform,
and are shown as smaller, partially translucent gray hits. Both layers still
use batched Mitsuba instances. Adjust the transparency with `--tracker-opacity`
if needed.

Use `tune_colliderml_camera.py` to choose an endcap direction interactively
without waiting for Mitsuba. The red cross marks the fixed detector origin at
`(0, 0, 0)`. Drag the point cloud or use the angle, distance, and movable root
controls, then click **Print view** (or press `p`) and report the resulting
`CAMERA_VIEW` line. It includes the root and computed camera position. Both
endcap presets retain every calorimeter and tracker hit. The plotting viewport
defaults to `16:9`; use the live `21:9`, `16:9`, `3:2`, `4:3`, and `1:1`
buttons or pass a custom ratio when preparing a view. This changes the camera
viewport and horizontal field of view, not merely the outer application window.
The preview projects hits with the same camera position, target, global up
vector, vertical FOV, near/far clipping, and film aspect as Mitsuba. Preview
marker sizes also follow the renderer's fixed sphere radii and camera depth, so
framing and relative scale match; only Mitsuba lighting, materials, floor, and
shadows are absent from the interactive view.
The **Beam roll (point z)** control rotates the hits around the detector point
cloud's physical `z` axis (the beam line) without moving the camera. The
renderer displays point coordinates as `(z, x, y)`, so beam roll rotates the
displayed hit `y/z` coordinates around displayed `x`. Camera elevation is fixed
at zero so the camera remains in the plane through the detector origin.
Azimuth and horizontal freehand dragging orbit within that plane; beam roll
independently turns the event around its physical `z` axis.
The **Name** field automatically describes the visible content, for example
`event_15_truth_root_444_gen2_selected_only`. It follows changes to the color
mode, detector or root selection, tree depth, and gray-hit visibility until you
type a custom name. Click **Low 64 spp** for a quick preview or **High 256 spp**
for the final-quality render. Both buttons preserve the current root, camera
position, and aspect ratio, include tracker hits when loaded, and save separate
`_spp64.png` and `_spp256.png` files into
`mitsuba_preview/` by default. Change that location
with `--mitsuba-output-dir`; output height can be set with `--mitsuba-height`. The
tuner and its Mitsuba renders use a fixed `60` degree vertical field of view.
The Matplotlib figure-save toolbar is disabled so the tool cannot accidentally
save its own interface instead of the Mitsuba image. Press `s` for 64 spp;
`Ctrl+S` or `Cmd+S` renders at 256 spp.

Use the live **Energy** and **Time** controls to recolor both the preview and the
next Mitsuba render. Calorimeter time is the earliest value in each cell's
`contrib_times`, matching ColliderML's existing detector analysis; tracker hits
use their scalar `time` field. Time colors share one robust log-scaled range
across both layers, and hits without timing remain visible in gray. Start in a
particular mode with `--color-by energy` or `--color-by time`.
In Energy mode, the **Energy IDs** checkboxes choose which calorimeter detector
IDs receive the energy palette. Unchecked calorimeter hits remain in the scene
with the same smaller, translucent gray styling as tracker hits. The current
selection is also applied to renders started with the 64 spp and 256 spp
buttons. For direct rendering, pass IDs with `--energy-detectors 9 11 14`;
passing `--energy-detectors` without IDs grays every calorimeter hit.

Add the event's particle parquet with `--particles` to enable **Truth** mode.
The renderer applies ColliderML's `assign_primary_ancestor` to obtain the
highest available stored ancestor for every contributing particle. Each
calorimeter cell is assigned to the ancestor with the largest summed
contribution energy, while tracker hits are assigned through their scalar
`particle_id`. The **Primary roots** dropdown always lists the leading primary
ancestors by assigned calorimeter energy, including ancestor ID and PDG ID.
Hits outside the selected roots remain gray. The dropdown shows 12 entries by
default; change this with `--truth-options`. Direct renders accept selected
roots through `--truth-roots 444 575 622` (`--truth-ids` remains an alias).
Clear **Show gray hits** to display only hits belonging to the selected roots.
The same setting is applied to saved Mitsuba renders, where hidden hits are
removed from the scene entirely. For direct rendering, use
`--no-show-gray-points`.

Use the **Tree depth** control to choose the truth hierarchy level using the
same convention as ColliderML's ancestry plot: `Root` is depth 0, `Gen 1` is
the root's children, `Gen 2` its grandchildren, and so on. Branches shorter
than the chosen depth remain at their deepest available particle. The highest
event depth is labeled `Direct`. The root selection stays fixed while moving
through the tree: at depth 0 each selected root has one color, at depth 1 its
children receive separate colors, and at depth 2 its grandchildren receive
separate colors. This makes the selected primary particle's splitting visible
without mixing in high-energy particles from unrelated roots. At every split,
the child branch with the largest assigned calorimeter energy retains its
parent's color; smaller siblings receive new colors. The branch weights come
from each hit's fixed dominant direct truth particle, so colors do not reshuffle
when moving to a deeper generation. Start at a
specific level with `--truth-depth 2`; the selected depth and roots are also
forwarded to saved Mitsuba renders. `--no-primary-ancestors` remains available
as a shortcut for starting at the direct-particle level.

```bash
python tune_colliderml_camera.py CALO_HITS.parquet \
  --particles PARTICLES.parquet --tracker-hits TRACKER_HITS.parquet \
  --event-id 15 --color-by truth --truth-roots 444 --truth-depth 2
```

Add `--particle-lines` to a direct render to overlay thin cylinders connecting
hits of each direct particle in time order, plus inferred links to ancestor
branches. `--particles` is required; `--line-radius` controls thickness (default
`0.0007` in normalized coordinates). For example:

```bash
python render_colliderml_event.py CALO_HITS.parquet \
  --particles PARTICLES.parquet --tracker-hits TRACKER_HITS.parquet \
  --event-id 15 --color-by truth --truth-roots 444 --truth-depth 2 \
  --no-show-gray-points --particle-lines --camera side \
  --output mitsuba_preview/particle_tree.png
```

Use `--lines-only` to omit hit spheres. Particle production vertices are shared
junctions: a child's vertex is inserted into its parent's path and starts its
own branch. Ancestors without hits are included, so represented descendants
connect back to their stored root. Production coordinates (`vx`, `vy`, `vz`)
are required for every ancestor. Independent primary roots remain separate trees.

Segments between vertices and hits are straight approximations, not exact
simulated trajectories. Calorimeter cells use the existing dominant direct
particle within the dominant ancestry root and the cell's earliest contribution
time (which can belong to a different contributor). Samples are ordered by time;
untimed samples come last. Unassigned hits cannot form truth branches. Hit
sampling and filtering affect the displayed paths. Lines inherit the destination
color and remain opaque. In time-reveal videos a line appears only while both
endpoints are visible. These options are currently available in the command-line
renderer, not the camera tuner.

Timed tracker hits later than the event's latest calorimeter cell time are
removed by default in both the tuner and the saved Mitsuba render. Untimed hits
remain visible. Use `--no-trim-tracker-after-calo` to compare against the
unfiltered tracker layer. The cutoff requires a calorimeter input containing
timing, so use the calorimeter parquet directly; legacy NumPy point clouds
without time fields are left untrimmed and report that the cutoff is unavailable.

```bash
python tune_colliderml_camera.py EVENT.npy \
  --tracker-hits TRACKER_HITS.parquet --preset positive
```

For energy coloring directly from the source tables:

```bash
python tune_colliderml_camera.py CALO_HITS.parquet \
  --event-id 15 --tracker-hits TRACKER_HITS.parquet
```

Render a printed tuner view directly with Mitsuba by passing its `position` and
`root` as the custom camera position and target. Set `--width` and `--height`
to the reported aspect ratio:

```bash
python render_colliderml_event.py EVENT.npy \
  --tracker-hits TRACKER_HITS.parquet --camera custom \
  --camera-position 1.2873 -0.2314 0.0479 \
  --camera-target 0.5892 0.0008 0.0000 \
  --camera-fov 60 --width 1600 --height 900
```

Use `--camera custom-pair` with the same arguments to render both endcaps. The
negative view is mirrored exactly along the beam axis: only the normalized
display `x` coordinate of the camera position and root is sign-flipped.

The default presentation uses the glossy white floor, large
area light, soft shadows, diffuse hit materials, Gaussian filtering, direct
sRGB conversion, and the faster 64-sample preview setting. Use `--spp 256` for
final output and `--no-ground-shadow` for an unframed render, including future
endcap-specific work.
For white-background views, the renderer feathers the bright neutral floor into
the background by default while preserving hits and local cast shadows. Use
`--no-soft-floor-transition` only when the literal floor boundary is wanted.

```bash
python render_colliderml_event.py \
  ../ColliderML/outputs/ttbar_pu0_calo_event_99_truth_all_detectors_point_cloud.npy \
  --output ../ColliderML/outputs/ttbar_pu0_calo_event_99_mitsuba.png \
  --camera all
```

Add the corresponding tracker hits directly from the ColliderML parquet:

```bash
python render_colliderml_event.py \
  ../ColliderML/outputs/ttbar_pu0_calo_event_99_truth_all_detectors_point_cloud.npy \
  --tracker-hits ../ColliderML/data/sample/ttbar_pu0/tracker_hits/tracker_hits.events0-99.parquet \
  --output ../ColliderML/outputs/ttbar_pu0_event_99_with_tracker.png \
  --camera overall --background white
```

Useful presentation variants:

```bash
# Truth ancestry colors and a side-on detector view
python render_colliderml_event.py EVENT.npy \
  --color-by truth --camera side

# Energy colors and one angled, inward-looking endcap view
python render_colliderml_event.py EVENT.npy \
  --color-by energy --camera endcap-positive

# Perspective view grounded with soft cast shadows
python render_colliderml_event.py EVENT.npy \
  --camera perspective --ground-shadow --spp 256

# Dark presentation background or an optional energy legend
python render_colliderml_event.py EVENT.npy \
  --background charcoal --legend

# Fast preview
python render_colliderml_event.py EVENT.npy \
  --max-hits 1500 --width 960 --height 600 --spp 16
```

Render a time-reveal video by adding `--video-output`. The camera stays fixed at
your supplied position and target. Hits appear at their recorded timestamps and
remain visible; the event clock advances linearly from the earliest valid time
to the latest. This keeps the usual complete-event still PNG and also writes
numbered video frames plus an MP4:

```bash
python render_colliderml_event.py EVENT.npy \
  --output mitsuba_preview/event_preview.png \
  --camera custom \
  --camera-position 1.2873 -0.2314 0.0479 \
  --camera-target 0.5892 0.0008 0.0000 \
  --video-output mitsuba_preview/event_time.mp4 \
  --video-frames 120 --video-fps 24 --spp 64
```

At 24 fps, 120 frames produce a five-second video. Hits with equal timestamps
appear together. Calorimeter cells use their earliest contribution time, and
tracker hits use their scalar time. NumPy inputs accept `time` or `t` fields.
Hits without valid timing remain visible as context throughout the video;
inputs with no valid timestamps cannot produce a time-reveal video. Colors are
fixed from the complete event, independent of the reveal clock. Framing, image
dimensions, and floor position stay fixed throughout.

Add `--video-visible-frames 10` to keep each timed hit visible for ten video
frames, including the frame where it first appears, before removing it. At
24 fps this is approximately 0.42 seconds. The default value, `0`, keeps hits
visible indefinitely. Untimed context hits remain visible throughout, and the
complete-event still PNG is unaffected. The video still has `--video-frames`
frames, so hits arriving near its end may remain visible until the video ends.

You can also use a single camera preset such as `--camera side`. Supplying both
`--camera-position` and `--camera-target` selects the custom camera when using
the default camera setting. Multiple-view modes require separate video runs.

For a quicker draft, reduce `--video-frames`, `--spp`, or the image size:

```bash
python render_colliderml_event.py EVENT.npy \
  --camera custom \
  --camera-position 1.2873 -0.2314 0.0479 \
  --camera-target 0.5892 0.0008 0.0000 \
  --video-output mitsuba_preview/event_time_draft.mp4 \
  --video-frames 24 --video-fps 12 --width 960 --height 600 --spp 16
```

## Energy-colored XY projections

`render_xy_events.py` produces orthographic views of the physical detector XY
plane, looking along the beam/Z axis. Upper-right area lighting and soft area
fill keep the background white and the spheres colored. These remain occluding
3D spheres, not a depth-integrated energy map. Calorimeter cells use log-energy colors;
tracker hits are gray. A batch shares one energy range (pooled 5th–99.5th
percentiles), coordinate scale, and framing for direct comparisons. All hits,
including late tracker hits, are retained. The output folder includes full-size
PNGs, scene XMLs, a labeled `overview.png`, and `render_settings.json`.

```bash
python render_xy_events.py --calo CALO_HITS.parquet --tracker TRACKER_HITS.parquet \
  --events 0 9 15 17 42 73 --output-dir mitsuba_preview/xy_energy_events
```

Try `--palette grand-hotel`, `--palette fox-autumn`, or
`--palette ocean-adventure` for original Wes Anderson-inspired color ramps.
Tracker hits stay gray and energy remains logarithmic. For a controlled palette
comparison, pass `--reference-settings PATH/render_settings.json` to reuse an
existing batch's energy limits and camera framing, even for a single event.
For example, append `--events 15 --spp 256 --palette grand-hotel` and choose a
separate output directory. These are aesthetic palettes; use the shared legend
when comparing energies, rather than brightness alone.

For stronger separation, use a `-bold` palette variant with
`--energy-mapping quantile-bands`, for example `--palette grand-hotel-bold`.
This replaces the smooth log ramp with six discrete energy bands containing
approximately equal numbers of calorimeter hits in the selected batch. Band
boundaries (in GeV) are stored as `energy_band_edges_GeV` and shown in MeV on
the overview. Passing a reference settings file containing those edges reuses
the same absolute thresholds for other events. Tracker hits remain gray.

`--palette navy-sage --energy-mapping log` uses a smooth interpolated ramp
through `#011936`, `#465362`, `#82A3A1`, `#9FC490`, and `#C0DFA1`, from low to
high energy. Palette stops are converted from sRGB to linear reflectance before
interpolation and rendering.

Add `--saturation 1` to fully saturate interpolated palette colors before
rendering. This sets HSV saturation in display sRGB while preserving hue and
value; tracker gray is unaffected. Omit it to retain the original palette.
Use `--minimum-value 0.7` to lift the HSV brightness range while retaining
hue and saturation. This remaps value `v` to `0.7 + 0.3*v`, keeping the
low-energy colors bright instead of near-black.

Defaults are 1200×1200 pixels and 128 samples per pixel. Use `--size` and `--spp`
to change them. These are projections of hits, without detector geometry.

## Moving truth-particle animation

`render_particle_motion.py` renders one moving marker per direct truth particle,
with no persistent points or trails. It matches calorimeter contribution IDs to
their own timestamps and energies and uses tracker `true_x/true_y/true_z`.
Simultaneous deposits of one particle become an energy-weighted cell-position
centroid. Stored `parent_id` relationships insert child production vertices into
parent paths, including parents with no hits. Reachable siblings begin together
at their shared production vertex. A parent with later accepted samples continues;
one ending at a child vertex disappears there. This is a display lifetime rule,
not a decay classifier: the file does not distinguish all production processes.

Candidate samples must be reachable at at most light speed and allow reaching
the next anchored child vertex. Inconsistent samples are discarded; unreachable
child vertices start independently rather than forcing an impossible connection.
Counts are recorded in the JSON sidecar. The 1-micron tolerance is numerical,
not a detector-resolution model, so this filtering is conservative. Motion between
accepted samples is linearly interpolated; it is a visualization, not a fitted or
simulated trajectory. Other markers disappear within one frame of their last
sample; that endpoint is not a physical lifetime estimate.

```bash
python render_particle_motion.py --calo CALO_HITS.parquet \
  --tracker TRACKER_HITS.parquet --particles PARTICLES.parquet --event-id 15 \
  --reference-scene mitsuba_preview/event_15_time_frames/frame_0000.xml \
  --output mitsuba_preview/event_15_time_moving_particles.mp4
```

The reference XML supplies a custom camera. Output defaults to 120 frames at
24 fps, 960×540, and 32 samples per pixel. The time window ends at the latest
calorimeter contribution; later tracker hits are excluded. Marker colors show
the current event time on a logarithmic blue-to-red scale. A JSON sidecar records
the time range, marker counts, and interpretation. Test the motion logic with
`python -m unittest test_particle_motion`.

## Matched energy-colored batch at 256 spp

`render_energy_batch.py` renders energy-colored XY projections and branching
videos for events 0, 9, 15, 17, 42, and 73. It defaults to 256 samples per pixel,
1200×1200 projections, and 960×540 videos with 120 frames at 24 fps.

```bash
python render_energy_batch.py --dataset ../ColliderML/data/sample/ttbar_pu0 \
  --reference-scene mitsuba_preview/event_15_time_frames/frame_0000.xml \
  --output-dir mitsuba_preview/energy_256spp --spp 256
```

The reference scene must exist locally; generated previews are not bundled.
Create one without rendering an image if needed:

```bash
python render_colliderml_event.py CALO_HITS.parquet --event-id 15 \
  --camera custom --camera-position -0.0223 -1.3813 0 --camera-target 0 0 0 \
  --camera-fov 60 --xml-only --output mitsuba_preview/video_camera.png
```

Then pass `--reference-scene mitsuba_preview/video_camera.xml` to the batch.
The dataset folder must contain `calo_hits`, `tracker_hits`, and `particles`
subfolders with the corresponding `*.events0-99.parquet` files. Use `--events`
to select another event list. `--spp 256` controls sampling quality, not pixel
dimensions; `--projection-size`, `--video-width`, and `--video-height` control
resolution. Each MP4 and its JSON sidecar are written to the batch folder;
projections and their labeled overview go in its `projections/` subfolder.

Videos use each truth particle's **stored energy**, fixed for that particle;
these files do not provide its energy loss at every animated position. Child
markers get their own stored energy colors. All six videos share a pooled
logarithmic particle-energy scale. Projections instead color **cell deposited
energy**, with their own shared scale. Tracker hits remain gray in projections
but moving truth markers use particle energy throughout the videos. Batch
settings and per-event JSON sidecars record the scales, dimensions, and spp.

For a single energy-colored video, use `render_particle_motion.py --color-by energy`; `--energy-range MIN_GEV MAX_GEV` fixes its logarithmic palette range.
`--width`, `--height`, and `--spp` control output dimensions and sampling.

## UMAP embedding renders

`render_embedding_umap.py` reads a `.pt` dictionary or `.npz` with an `(N, D)`
`z` embedding and optional per-point `energy`. It applies seeded three-dimensional
UMAP without standardizing or resampling the input, then saves an angled Mitsuba
view and an orthographic view along UMAP dimension 3. These axes are not physical
detector coordinates. Spheres can occlude in the orthographic view.

Install `umap-learn` in addition to the renderer dependencies; `.pt` input also
requires `torch`. Tensor files are read with `weights_only=True` on the CPU.

```bash
python render_embedding_umap.py event_0000000.pt \
  --output-dir mitsuba_preview/embedding_event_0000000_umap --spp 256
```

Defaults are Euclidean distance, 15 neighbors, `min_dist=0.1`, seed 42, and
1200×1200 pixels. Use `--neighbors`, `--min-dist`, `--seed`, and `--size` to change
them. `embedding_3d.npz` preserves source row indices, raw UMAP coordinates,
render coordinates, and any supplied energies or labels. `umap_settings.json`
records parameters, normalization, input hash, package versions, and neighborhood
trustworthiness (computed on at most 2,000 seeded sample rows).
Use `--color-by uniform` for neutral gray spheres without energy or label coloring.
The default `auto` uses energy when present, otherwise saved labels when present,
otherwise a single color. Labels never enter the UMAP fit. `--radius` controls
sphere size in normalized render coordinates.

## Legacy Mitsuba 2 point-cloud renderer

Calling the script **render_mitsuba2_pc.py** automatically performs the following in order:

  1. generates an XML file, which describes a 3D scene in the format used by Mitsuba.
  2. calls Mitsuba2 to render the point cloud into an EXR
  3. processes the EXR into a jpg file.
  4. iterates for multiple point clouds present in the tensor (.npy)

It could process both plys and npy. The script is heavily inspired by [PointFlow renderer](https://github.com/zekunhao1995/PointFlowRenderer) and remains available for generic object point clouds:


### Legacy dependencies
* Python 3.6
* [Mitsuba 2](http://www.mitsuba-renderer.org/)
* Used python packages for 'render_mitsuba2_pc' : OpenEXR, Imath, PIL

Ensure that Mitsuba 2 can be called as 'mitsuba' by following the [instructions here](https://mitsuba2.readthedocs.io/en/latest/src/getting_started/compiling.html#linux).
Also make sure that the 'PATH_TO_MITSUBA2' in the code is replaced by the path to your local 'mitsuba' file.

### Legacy instructions

Replace 'PATH_TO_MITSUBA2' in the 'render_mitsuba2_pc.py' with the path to your local 'mitsuba' file. Then call:
```bash
# Render a single or multiple JPG file(s) as:
python3.6 render_mitsuba2_pc.py chair.npy

# It could also render a ply file
python3.6 render_mitsuba2_pc.py chair.ply
```

All the outputs including the resulting JPG files will be saved in the directory of the input point cloud. The intermediate EXR/XML files will remain in the folder and has to be removed by the user.


## Validation

```bash
python -m unittest test_time_video test_particle_lines test_particle_motion
```

## Attribution and license

The original point-cloud renderer was inspired by the
[PointFlow renderer](https://github.com/zekunhao1995/PointFlowRenderer).
Original project history and the [license](LICENSE) are preserved in this fork.

## Unit-particle blobs in XY

`render_truth_blobs.py` uses TICL-Pipeline's **boundary_highest_deposited_v1**
truth convention directly, via `boundary_unit_lookup` and
`collapse_boundary_units`. Contributors first map to their nearest ancestor-or-self
produced upstream of |z|=3200 mm and r=1250 mm, respecting primary boundaries.
Deposited owners then collapse to their highest deposited-unit ancestor over the
full source calorimeter, before any selection. Pass `--pipeline-path` if the
TICL checkout is not at `../ticl-pipeline`.

```bash
python render_truth_blobs.py --calo CALO_HITS.parquet --particles PARTICLES.parquet \
  --tracker TRACKER_HITS.parquet --event-id 15 --color-by energy --spp 128 \
  --retained-fraction 0.8 --output-dir mitsuba_preview/unit_particle_blobs_80pct
```

The environment needs the renderer dependencies, ColliderML, scipy, scikit-image,
and TICL-Pipeline's import dependencies. Each blob is fitted to the central 80%
of its unit's contributing cells by count. Median-initialized, iteratively trimmed
covariance distances reject distant hits while allowing elongated showers. A
convex envelope is subdivided and smoothed. Small groups round up to at least
one hit. Convex envelopes fill concavities; 80% specifies the fitting subset,
not exact containment after smoothing. Outliers remain in the hit comparison.

Blob energy is the sum of **unit contribution energies**, including contributions
from cells excluded only from the shape fit. Shared cells can contribute to
multiple units, with their energy partitioned according to truth. The script
checks per-cell contribution conservation and absence of nested final units.
This differs from assigning the full cell energy to its dominant contributor.

The hit comparison uses each cell's total energy. Both images use one logarithmic
range from the minimum positive energy to the maximum across hits and units.
Equal energies have equal colors. `--reference-settings PATH/render_settings.json`
reuses a default-palette XY hit render's coordinate scale, camera, and framing,
while replacing its energy range with the shared range. Both legends show
this shared range. `--color-by truth` instead assigns distinct colors to units.

Tracker lines join finite-time hits of each direct particle with straight segments;
3D depth and occlusion are retained. Meshes, images, scenes, unit energy totals,
retained-hit counts, and conservation checks are saved in the output directory.

Geometry and energy mapping checks: `python -m unittest test_truth_blobs`.

Event 15, rendered with the unit-particle rule and an 80% fitting subset:

| Unit-particle envelopes | Individual calorimeter hits |
| --- | --- |
| ![Unit-particle envelopes, with tracker lines](docs/images/unit-particle-blobs-xy.png) | ![Individual hits, with tracker lines](docs/images/unit-particle-hits-xy.png) |

Both views use the same camera and logarithmic 50 keV–6.2 GeV color scale.
The event contains 387 final units; per-cell contribution energy is conserved,
and no final units are nested in ancestry.

## Truth-fraction embedding on a unit sphere

`render_unit_sphere.py` uses the same TICL unit-particle rule to create a
three-dimensional truth embedding. Each unit receives an anchor on the unit
sphere. A deterministic Fibonacci initialization followed by tangent-plane
repulsive relaxation approximately maximizes the minimum anchor separation;
it does not guarantee a globally optimal sphere packing.

By default, pure hits form seeded, irregular branching patterns on the sphere.
Each unit has a separate minimum spanning tree connecting its pure hits, drawn
as thin cylinders. Anchors receive bounded random perturbations after packing
to break up regular spacing. `--seed` makes the layout reproducible.
Use `--layout caps --anchor-jitter 0 --cap-fraction 0.22` for the original
regular circular patches.
For a shared hit, its position is exactly `sum(fraction[u] * anchor[u])`, where
fractions are positive unit contribution energies normalized by that hit's total
represented contribution energy. Shared hits receive no jitter and remain inside
the unit sphere. The default pure-hit pattern radius is 80% of the median nearest-anchor
angular separation, varied by a seeded factor of 0.7–1.3 per unit. This creates
large irregular trees with small gaps; neighboring patterns may overlap.
`--anchor-jitter 0.7` controls irregular anchor spacing and `--radius 0.0055`
sets the hit-sphere radius. `--cap-fraction 0` makes pure hits coincide exactly with their
anchors. These are embedding coordinates, not physical detector positions.

```bash
python render_unit_sphere.py --calo CALO_HITS.parquet --particles PARTICLES.parquet \
  --event-id 15 \
  --reference-settings mitsuba_preview/unit_particle_blobs_80pct/settings.json \
  --output-dir mitsuba_preview/unit_sphere --spp 128
```

Both an angled 3D view and an XY projection are rendered with Mitsuba. Colors use
individual cell energies and the exact shared energy range from the referenced
blob settings. Surface and interior hits can occlude each other. There is no
opaque sphere shell. All assigned hits are rendered; any unassigned hits are
reported and saved with NaN embedding coordinates.

`unit_sphere_embedding.npz` stores unit IDs and anchors, original hit coordinates,
exact barycentric and displayed coordinates, hit energies, pure/assigned masks,
per-unit spanning-tree edges (`tree_edges`, indexing source rows),
and the sparse fraction matrix (`fraction_data`, `fraction_indices`,
`fraction_indptr`, `fraction_shape`, in CSR format). `settings.json` records
packing separation, hit counts, truth-conservation checks, and energy limits.
Unit order is deterministic, sorted by descending deposited energy.

Tests: `python -m unittest test_unit_sphere test_truth_blobs`.
