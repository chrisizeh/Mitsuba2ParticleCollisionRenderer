#!/usr/bin/env python3
"""Render ColliderML calorimeter and tracker hits with Mitsuba 3.

The original point-cloud renderer is aimed at normalized object meshes.  This
renderer keeps ColliderML detector coordinates isotropic, understands the
structured arrays written by the event-display workflow, and batches repeated
hit geometry so full events remain practical to render.
"""

from __future__ import annotations

import argparse
import colorsys
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import Imath
import numpy as np
import OpenEXR
from PIL import Image, ImageDraw, ImageFont


DETECTOR_COLORS = {
    9: (0.10, 0.72, 0.82),
    10: (0.18, 0.38, 0.86),
    11: (0.94, 0.73, 0.15),
    12: (0.95, 0.38, 0.20),
    13: (0.78, 0.22, 0.66),
    14: (0.20, 0.70, 0.43),
}

ENERGY_COLORS = np.asarray(
    [
        (0.08, 0.25, 0.55),
        (0.04, 0.46, 0.76),
        (0.00, 0.67, 0.68),
        (0.31, 0.77, 0.40),
        (0.96, 0.76, 0.13),
        (0.96, 0.29, 0.10),
    ],
    dtype=np.float64,
)

TIME_COLORS = np.asarray(
    [
        (0.10, 0.24, 0.58),
        (0.04, 0.52, 0.78),
        (0.08, 0.72, 0.66),
        (0.70, 0.80, 0.25),
        (0.96, 0.55, 0.14),
        (0.82, 0.18, 0.10),
    ],
    dtype=np.float64,
)

TRUTH_COLORS = np.asarray(
    [
        (0.10, 0.72, 0.82),
        (0.95, 0.55, 0.18),
        (0.42, 0.72, 0.32),
        (0.82, 0.30, 0.54),
        (0.43, 0.40, 0.86),
        (0.92, 0.76, 0.18),
        (0.20, 0.66, 0.58),
        (0.86, 0.38, 0.24),
        (0.12, 0.45, 0.75),
        (0.65, 0.42, 0.18),
        (0.72, 0.28, 0.78),
        (0.45, 0.62, 0.10),
    ],
    dtype=np.float64,
)

TRACKER_COLOR = np.asarray((0.38, 0.38, 0.38), dtype=np.float64)
DEFAULT_HIT_RADIUS = 0.0031
DEFAULT_TRACKER_RADIUS = 0.0020
GROUND_PLANE_SCALE = 10.0
CAMERA_FAR_CLIP = 20.0


@dataclass
class HitCloud:
    xyz: np.ndarray
    energy: np.ndarray | None = None
    time: np.ndarray | None = None
    detector: np.ndarray | None = None
    truth_root: np.ndarray | None = None
    truth_group: np.ndarray | None = None
    truth_leaf: np.ndarray | None = None
    source_class: np.ndarray | None = None
    event_id: int | None = None


@dataclass(frozen=True)
class TruthCatalog:
    particle_to_ancestor: dict[int, int]
    ancestor_pdg_id: dict[int, int]
    ancestor_energy: dict[int, float]
    particle_paths: dict[int, tuple[int, ...]]
    particle_pdg_id: dict[int, int]
    particle_energy: dict[int, float]
    max_depth: int
    truth_depth: int
    particle_vertices: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    particle_times: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class TruthOption:
    ancestor_id: int
    pdg_id: int
    assigned_energy: float
    hit_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render ColliderML calorimeter and optional tracker hits with Mitsuba 3."
    )
    parser.add_argument("input", type=Path, help="ColliderML calorimeter .parquet, .npy, or .npz")
    parser.add_argument("--output", type=Path, help="Output PNG path")
    parser.add_argument(
        "--tracker-hits",
        type=Path,
        help="Optional tracker-hit .parquet, .npy, or .npz file",
    )
    parser.add_argument(
        "--particles",
        type=Path,
        help="Optional ColliderML particles parquet used for primary-ancestor truth coloring",
    )
    parser.add_argument(
        "--event-id",
        type=int,
        help="Event to read from parquet inputs; inferred from structured calorimeter input",
    )
    parser.add_argument(
        "--color-by",
        choices=("auto", "detector", "energy", "time", "truth", "source", "position"),
        default="auto",
    )
    parser.add_argument(
        "--energy-detectors",
        type=int,
        nargs="*",
        help="Detector IDs to energy-color; other calorimeter hits use tracker styling",
    )
    parser.add_argument(
        "--truth-roots",
        "--truth-ancestors",
        "--truth-ids",
        dest="truth_ancestors",
        type=int,
        nargs="*",
        help="Primary-root IDs to expand and color in truth mode; all other hits remain gray",
    )
    parser.add_argument(
        "--primary-ancestors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Start truth coloring at root depth; disable to start at direct-particle depth",
    )
    parser.add_argument(
        "--truth-depth",
        type=int,
        help="Tree depth from the primary root (0=root, 1=first generation, etc.)",
    )
    parser.add_argument(
        "--show-gray-points",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep unselected gray hits in truth mode (default: enabled)",
    )
    parser.add_argument(
        "--selection",
        choices=("hybrid", "energy", "uniform"),
        default="hybrid",
        help="How to select hits when the event exceeds --max-hits",
    )
    parser.add_argument(
        "--max-hits",
        type=int,
        default=0,
        help="Maximum rendered hits; 0 keeps every hit",
    )
    parser.add_argument("--particle-lines", action="store_true",
                        help="Overlay approximate time-ordered particle paths and ancestry links")
    parser.add_argument("--lines-only", action="store_true", help="Draw particle lines without hit spheres (requires --particle-lines)")
    parser.add_argument("--line-radius", type=float, default=0.0007,
                        help="Particle-line radius in normalized detector coordinates")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--radius",
        type=float,
        default=DEFAULT_HIT_RADIUS,
        help="Fixed hit radius in normalized detector coordinates",
    )
    parser.add_argument(
        "--tracker-radius",
        type=float,
        default=DEFAULT_TRACKER_RADIUS,
        help="Fixed tracker-hit radius in normalized detector coordinates",
    )
    parser.add_argument(
        "--tracker-opacity",
        type=float,
        default=0.72,
        help="Tracker-hit opacity between 0 and 1",
    )
    parser.add_argument(
        "--trim-tracker-after-calo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove timed tracker hits later than the event's latest calorimeter hit",
    )
    parser.add_argument(
        "--camera",
        choices=(
            "perspective",
            "side",
            "endcap-positive",
            "endcap-negative",
            "endcaps",
            "custom",
            "custom-pair",
            "overall",
            "all",
        ),
        default="perspective",
    )
    parser.add_argument("--zoom", type=float, default=1.1, help="Camera zoom multiplier")
    parser.add_argument(
        "--camera-position",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Custom camera position in normalized display coordinates",
    )
    parser.add_argument(
        "--camera-target",
        type=float,
        nargs=3,
        metavar=("X", "Y", "Z"),
        help="Custom camera look-at root in normalized display coordinates",
    )
    parser.add_argument("--camera-fov", type=float, default=60.0, help="Custom vertical field of view")
    parser.add_argument(
        "--beam-roll",
        type=float,
        default=0.0,
        help="Rotate hits around the point-cloud z/beam axis without moving the camera",
    )
    parser.add_argument(
        "--ground-shadow",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the professor-style white floor and soft-shadow lighting",
    )
    parser.add_argument(
        "--soft-floor-transition",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Feather the bright floor horizon into a white background (default: enabled)",
    )
    parser.add_argument(
        "--background",
        choices=("transparent", "white", "charcoal", "black"),
        default="white",
    )
    parser.add_argument(
        "--color-levels",
        type=int,
        default=32,
        help="Material palette levels used for instanced hit batching",
    )
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=1000)
    parser.add_argument(
        "--fixed-aspect",
        action="store_true",
        help="Use exactly --width by --height instead of fitting each view",
    )
    parser.add_argument("--spp", type=int, default=64, help="Samples per pixel")
    parser.add_argument("--exposure", type=float, default=0.0, help="Tone-map exposure in stops")
    parser.add_argument("--xml-only", action="store_true", help="Write the scene without rendering")
    parser.add_argument("--keep-exr", action="store_true")
    parser.add_argument("--legend", action="store_true", help="Add a logarithmic energy legend")
    parser.add_argument(
        "--video-output",
        type=Path,
        help="Optional MP4 path for a fixed-camera video revealing hits in time order",
    )
    parser.add_argument(
        "--video-frames",
        type=int,
        default=0,
        help="Number of time-reveal frames; defaults to 120 when --video-output is set",
    )
    parser.add_argument("--video-fps", type=int, default=24, help="Video playback frame rate")
    parser.add_argument(
        "--video-visible-frames",
        type=int,
        default=0,
        help="Keep each timed hit visible for this many video frames; 0 keeps hits visible indefinitely",
    )
    return parser.parse_args()


def _structured_field(data: np.ndarray, *names: str) -> np.ndarray | None:
    fields = data.dtype.names or ()
    for name in names:
        if name in fields:
            return np.asarray(data[name])
    return None


def _single_event_id(values: np.ndarray | None) -> int | None:
    if values is None:
        return None
    unique = np.unique(values)
    if len(unique) != 1:
        return None
    return int(unique[0])


def load_truth_catalog(
    path: Path,
    event_id: int | None,
    use_primary_ancestors: bool = True,
    truth_depth: int | None = None,
) -> TruthCatalog:
    if path.suffix.lower() != ".parquet":
        raise ValueError("--particles currently requires a ColliderML parquet file")
    if event_id is None:
        raise ValueError("Particle parquet contains multiple events; pass --event-id")

    import polars as pl

    available = set(pl.scan_parquet(path).collect_schema().names())
    required = {"event_id", "particle_id", "parent_id"}
    missing = sorted(required - available)
    if missing:
        raise ValueError(f"Particle parquet is missing fields: {', '.join(missing)}")
    selected = [
        name
        for name in ("particle_id", "parent_id", "pdg_id", "energy", "vx", "vy", "vz", "time")
        if name in available
    ]
    event = (
        pl.scan_parquet(path)
        .filter(pl.col("event_id") == event_id)
        .select(selected)
        .collect()
    )
    if event.is_empty():
        raise ValueError(f"Event {event_id} was not found in {path}")

    from colliderml.physics import assign_primary_ancestor

    labeled = assign_primary_ancestor(event)
    exploded_columns = selected + ["primary_ancestor_id"]
    particles = labeled.explode(*exploded_columns, empty_as_null=True)
    root_by_particle: dict[int, int] = {}
    rows = particles.iter_rows(named=True)
    particle_rows: dict[int, dict[str, object]] = {}
    parent_by_particle: dict[int, int | None] = {}
    for row in rows:
        particle_id = row.get("particle_id")
        ancestor_id = row.get("primary_ancestor_id")
        if particle_id is None or ancestor_id is None:
            continue
        particle_id = int(particle_id)
        ancestor_id = int(ancestor_id)
        root_by_particle[particle_id] = ancestor_id
        particle_rows[particle_id] = row
        parent = row.get("parent_id")
        parent_by_particle[particle_id] = None if parent is None else int(parent)

    particle_paths: dict[int, tuple[int, ...]] = {}
    for particle_id in particle_rows:
        chain = [particle_id]
        seen = {particle_id}
        current = particle_id
        while True:
            parent = parent_by_particle.get(current)
            if parent is None or parent == -1 or parent not in particle_rows:
                break
            if parent in seen:
                chain = [particle_id]
                break
            chain.append(parent)
            seen.add(parent)
            current = parent
        path_from_root = tuple(reversed(chain))
        expected_root = root_by_particle.get(particle_id, particle_id)
        if not path_from_root or path_from_root[0] != expected_root:
            path_from_root = (expected_root, particle_id) if expected_root != particle_id else (particle_id,)
        particle_paths[particle_id] = path_from_root

    particle_pdg_id = {
        particle_id: 0 if row.get("pdg_id") is None else int(row["pdg_id"])
        for particle_id, row in particle_rows.items()
    }
    particle_energy = {
        particle_id: 0.0 if row.get("energy") is None else float(row["energy"])
        for particle_id, row in particle_rows.items()
    }
    base_catalog = TruthCatalog(
        particle_to_ancestor=root_by_particle,
        ancestor_pdg_id={},
        ancestor_energy={},
        particle_paths=particle_paths,
        particle_pdg_id=particle_pdg_id,
        particle_energy=particle_energy,
        max_depth=max((len(path) - 1 for path in particle_paths.values()), default=0),
        truth_depth=0,
        particle_vertices={pid: tuple(float(row[k]) for k in ("vx", "vy", "vz"))
                           for pid, row in particle_rows.items()
                           if all(row.get(k) is not None for k in ("vx", "vy", "vz"))},
        particle_times={pid: float(row["time"]) for pid, row in particle_rows.items()
                        if row.get("time") is not None},
    )
    requested_depth = truth_depth
    if requested_depth is None:
        requested_depth = 0 if use_primary_ancestors else -1
    return truth_catalog_at_depth(base_catalog, requested_depth)


def truth_catalog_at_depth(catalog: TruthCatalog, depth: int) -> TruthCatalog:
    if depth < -1:
        raise ValueError("--truth-depth must be zero or greater")
    particle_to_group = {
        particle_id: (
            particle_id
            if depth == -1
            else path[min(depth, len(path) - 1)]
        )
        for particle_id, path in catalog.particle_paths.items()
    }
    group_ids = set(particle_to_group.values())
    return TruthCatalog(
        particle_to_ancestor=particle_to_group,
        ancestor_pdg_id={
            group_id: catalog.particle_pdg_id.get(group_id, 0) for group_id in group_ids
        },
        ancestor_energy={
            group_id: catalog.particle_energy.get(group_id, 0.0) for group_id in group_ids
        },
        particle_paths=catalog.particle_paths,
        particle_vertices=catalog.particle_vertices,
        particle_times=catalog.particle_times,
        particle_pdg_id=catalog.particle_pdg_id,
        particle_energy=catalog.particle_energy,
        max_depth=catalog.max_depth,
        truth_depth=catalog.max_depth if depth == -1 else min(depth, catalog.max_depth),
    )


def hierarchical_truth_groups(
    particle_ids: Sequence[object],
    contribution_energies: Sequence[object],
    catalog: TruthCatalog,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    assigned_roots: list[int] = []
    assigned_groups: list[int] = []
    assigned_leaves: list[int] = []
    for ids, energies in zip(particle_ids, contribution_energies, strict=True):
        energy_by_root: dict[int, float] = {}
        energy_by_root_and_group: dict[tuple[int, int], float] = {}
        energy_by_root_and_leaf: dict[tuple[int, int], float] = {}
        ids = [] if ids is None else ids
        energies = [] if energies is None else energies
        for particle_id, energy in zip(ids, energies):
            if particle_id is None or energy is None:
                continue
            particle_id = int(particle_id)
            path = catalog.particle_paths.get(particle_id)
            group_id = catalog.particle_to_ancestor.get(particle_id)
            if not path or group_id is None:
                continue
            root_id = path[0]
            safe_energy = max(float(energy), 0.0)
            energy_by_root[root_id] = energy_by_root.get(root_id, 0.0) + safe_energy
            key = (root_id, group_id)
            energy_by_root_and_group[key] = energy_by_root_and_group.get(key, 0.0) + safe_energy
            leaf_key = (root_id, particle_id)
            energy_by_root_and_leaf[leaf_key] = (
                energy_by_root_and_leaf.get(leaf_key, 0.0) + safe_energy
            )
        if energy_by_root:
            root_id = max(energy_by_root, key=energy_by_root.get)
            group_candidates = {
                group_id: summed_energy
                for (candidate_root, group_id), summed_energy in energy_by_root_and_group.items()
                if candidate_root == root_id
            }
            assigned_roots.append(root_id)
            assigned_groups.append(max(group_candidates, key=group_candidates.get))
            leaf_candidates = {
                particle_id: summed_energy
                for (candidate_root, particle_id), summed_energy in energy_by_root_and_leaf.items()
                if candidate_root == root_id
            }
            assigned_leaves.append(max(leaf_candidates, key=leaf_candidates.get))
        else:
            assigned_roots.append(-1)
            assigned_groups.append(-1)
            assigned_leaves.append(-1)
    return (
        np.asarray(assigned_roots, dtype=np.int64),
        np.asarray(assigned_groups, dtype=np.int64),
        np.asarray(assigned_leaves, dtype=np.int64),
    )


def dominant_primary_ancestors(
    particle_ids: Sequence[object],
    contribution_energies: Sequence[object],
    catalog: TruthCatalog,
) -> np.ndarray:
    return hierarchical_truth_groups(
        particle_ids, contribution_energies, catalog
    )[1]


def load_hits(
    path: Path,
    event_id: int | None = None,
    truth_catalog: TruthCatalog | None = None,
) -> HitCloud:
    if path.suffix.lower() == ".parquet":
        if event_id is None:
            raise ValueError("Calorimeter parquet contains multiple events; pass --event-id")

        import polars as pl

        available = set(pl.scan_parquet(path).collect_schema().names())
        required = {"event_id", "x", "y", "z"}
        missing = sorted(required - available)
        if missing:
            raise ValueError(f"Calorimeter parquet is missing fields: {', '.join(missing)}")
        selected = [
            name
            for name in ("x", "y", "z", "total_energy", "contrib_times", "detector")
            if name in available
        ]
        # Newer ColliderML reco calo_cells name the cell energy "energy".
        energy_column = "total_energy" if "total_energy" in available else ("energy" if "energy" in available else None)
        if energy_column == "energy":
            selected.append("energy")
        if truth_catalog is not None:
            truth_required = {"contrib_particle_ids", "contrib_energies"}
            truth_missing = sorted(truth_required - available)
            if truth_missing:
                raise ValueError(
                    "Calorimeter parquet is missing truth fields: " + ", ".join(truth_missing)
                )
            selected.extend(("contrib_particle_ids", "contrib_energies"))
        event = (
            pl.scan_parquet(path)
            .filter(pl.col("event_id") == event_id)
            .select(selected)
            .collect()
        )
        if event.is_empty():
            raise ValueError(f"Event {event_id} was not found in {path}")
        hits = event.explode(*selected, empty_as_null=True).drop_nulls(["x", "y", "z"])
        truth_root = None
        truth_group = None
        truth_leaf = None
        if truth_catalog is not None:
            truth_root, truth_group, truth_leaf = hierarchical_truth_groups(
                hits.get_column("contrib_particle_ids").to_list(),
                hits.get_column("contrib_energies").to_list(),
                truth_catalog,
            )
        return HitCloud(
            xyz=hits.select("x", "y", "z").to_numpy().astype(np.float64),
            energy=(
                hits.get_column(energy_column).to_numpy().astype(np.float64)
                if energy_column is not None
                else None
            ),
            time=(
                hits.get_column("contrib_times")
                .list.min()
                .to_numpy()
                .astype(np.float64)
                if "contrib_times" in selected
                else None
            ),
            detector=(
                hits.get_column("detector").to_numpy()
                if "detector" in selected
                else None
            ),
            truth_root=truth_root,
            truth_group=truth_group,
            truth_leaf=truth_leaf,
            event_id=event_id,
        )

    if truth_catalog is not None:
        raise ValueError("Primary-ancestor assignment requires calorimeter parquet input")

    loaded = np.load(path, allow_pickle=False)
    if isinstance(loaded, np.lib.npyio.NpzFile):
        keys = set(loaded.files)
        if "hits" in keys:
            data = loaded["hits"]
        elif "xyz" in keys:
            xyz = np.asarray(loaded["xyz"], dtype=np.float64)
            return HitCloud(
                xyz=xyz,
                energy=np.asarray(loaded["energy"], dtype=np.float64) if "energy" in keys else None,
                time=(
                    np.asarray(loaded["time" if "time" in keys else "t"], dtype=np.float64)
                    if "time" in keys or "t" in keys
                    else None
                ),
                detector=np.asarray(loaded["detector"]) if "detector" in keys else None,
                truth_root=np.asarray(loaded["truth_root"]) if "truth_root" in keys else None,
                truth_group=np.asarray(loaded["truth_group"]) if "truth_group" in keys else None,
                truth_leaf=np.asarray(loaded["truth_leaf"]) if "truth_leaf" in keys else None,
                source_class=np.asarray(loaded["source_class"]) if "source_class" in keys else None,
                event_id=_single_event_id(loaded["event_id"] if "event_id" in keys else None),
            )
        else:
            data = loaded[loaded.files[0]]
    else:
        data = loaded

    if data.dtype.names:
        missing = [name for name in ("x", "y", "z") if name not in data.dtype.names]
        if missing:
            raise ValueError(f"Structured array is missing coordinate fields: {', '.join(missing)}")
        xyz = np.column_stack((data["x"], data["y"], data["z"])).astype(np.float64)
        event_values = _structured_field(data, "event_id")
        return HitCloud(
            xyz=xyz,
            energy=_structured_field(data, "total_energy", "energy"),
            time=_structured_field(data, "time", "hit_time", "t"),
            detector=_structured_field(data, "detector"),
            truth_root=_structured_field(
                data,
                "truth_root",
                "hard_true_primary_id",
                "hard_primary_ancestor_id",
            ),
            truth_group=_structured_field(
                data,
                "color_group",
                "hard_true_primary_id",
                "hard_primary_ancestor_id",
            ),
            truth_leaf=_structured_field(data, "truth_leaf", "particle_id"),
            source_class=_structured_field(data, "source_class"),
            event_id=_single_event_id(event_values),
        )

    data = np.asarray(data)
    if data.ndim == 3 and data.shape[0] == 1:
        data = data[0]
    if data.ndim != 2 or data.shape[1] < 3:
        raise ValueError(f"Expected an (N, 3+) point array, got {data.shape}")
    return HitCloud(xyz=np.asarray(data[:, :3], dtype=np.float64))


def load_tracker_hits(
    path: Path,
    event_id: int | None,
    truth_catalog: TruthCatalog | None = None,
) -> HitCloud:
    if path.suffix.lower() != ".parquet":
        return load_hits(path, event_id)
    if event_id is None:
        raise ValueError(
            "Tracker parquet contains multiple events; pass --event-id or use a structured "
            "calorimeter input with an event_id field"
        )

    import polars as pl

    available = set(pl.scan_parquet(path).collect_schema().names())
    selected = [
        name for name in ("x", "y", "z", "time", "detector", "particle_id") if name in available
    ]
    if truth_catalog is not None and "particle_id" not in selected:
        raise ValueError("Tracker parquet is missing particle_id required for truth coloring")
    event = (
        pl.scan_parquet(path)
        .filter(pl.col("event_id") == event_id)
        .select(selected)
        .collect()
    )
    if event.is_empty():
        raise ValueError(f"Event {event_id} was not found in {path}")
    hits = event.explode(*selected, empty_as_null=True).drop_nulls(["x", "y", "z"])
    xyz = hits.select("x", "y", "z").to_numpy().astype(np.float64)
    particle_ids = (
        hits.get_column("particle_id").to_list()
        if truth_catalog is not None
        else []
    )
    return HitCloud(
        xyz=xyz,
        time=(
            hits.get_column("time").to_numpy().astype(np.float64)
            if "time" in selected
            else None
        ),
        detector=(hits.get_column("detector").to_numpy() if "detector" in selected else None),
        truth_root=(
            np.asarray(
                [
                    truth_catalog.particle_paths.get(int(value), (-1,))[0]
                    if value is not None
                    else -1
                    for value in particle_ids
                ],
                dtype=np.int64,
            )
            if truth_catalog is not None
            else None
        ),
        truth_group=(
            np.asarray(
                [
                    truth_catalog.particle_to_ancestor.get(int(value), -1)
                    if value is not None
                    else -1
                    for value in particle_ids
                ],
                dtype=np.int64,
            )
            if truth_catalog is not None
            else None
        ),
        truth_leaf=(
            np.asarray(
                [int(value) if value is not None else -1 for value in particle_ids],
                dtype=np.int64,
            )
            if truth_catalog is not None
            else None
        ),
        event_id=event_id,
    )


def filter_finite(cloud: HitCloud) -> HitCloud:
    mask = np.isfinite(cloud.xyz).all(axis=1)
    if cloud.energy is not None:
        mask &= np.isfinite(cloud.energy)
    if not np.any(mask):
        raise ValueError("The input contains no finite hits")

    def take(values: np.ndarray | None) -> np.ndarray | None:
        return None if values is None else np.asarray(values)[mask]

    return HitCloud(
        xyz=cloud.xyz[mask],
        energy=take(cloud.energy),
        time=take(cloud.time),
        detector=take(cloud.detector),
        truth_root=take(cloud.truth_root),
        truth_group=take(cloud.truth_group),
        truth_leaf=take(cloud.truth_leaf),
        source_class=take(cloud.source_class),
        event_id=cloud.event_id,
    )


def select_hits(cloud: HitCloud, maximum: int, mode: str, seed: int) -> HitCloud:
    count = len(cloud.xyz)
    if maximum <= 0 or count <= maximum:
        return cloud

    rng = np.random.default_rng(seed)
    if cloud.energy is None or mode == "uniform":
        selected = np.sort(rng.choice(count, size=maximum, replace=False))
    else:
        energy = np.nan_to_num(np.asarray(cloud.energy, dtype=np.float64), nan=-np.inf)
        order = np.argsort(energy, kind="stable")[::-1]
        if mode == "energy":
            selected = np.sort(order[:maximum])
        else:
            high_count = min(maximum, max(1, int(round(maximum * 0.75))))
            high = order[:high_count]
            remainder = order[high_count:]
            context_count = maximum - high_count
            context = rng.choice(remainder, size=context_count, replace=False)
            selected = np.sort(np.concatenate((high, context)))

    def take(values: np.ndarray | None) -> np.ndarray | None:
        return None if values is None else np.asarray(values)[selected]

    return HitCloud(
        xyz=cloud.xyz[selected],
        energy=take(cloud.energy),
        time=take(cloud.time),
        detector=take(cloud.detector),
        truth_root=take(cloud.truth_root),
        truth_group=take(cloud.truth_group),
        truth_leaf=take(cloud.truth_leaf),
        source_class=take(cloud.source_class),
        event_id=cloud.event_id,
    )


def normalize_coordinates(xyz: np.ndarray) -> tuple[np.ndarray, float]:
    # Keep the detector origin fixed and use one scale for all axes.  The
    # display convention places the beam axis (detector z) horizontally.
    scale = float(np.max(np.abs(xyz)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("The point cloud has zero spatial extent")
    return display_coordinates(xyz, scale), scale


def display_coordinates(xyz: np.ndarray, scale: float) -> np.ndarray:
    normalized = xyz / scale
    return normalized[:, [2, 0, 1]]


def rotate_around_beam_axis(xyz: np.ndarray, angle_degrees: float) -> np.ndarray:
    """Rotate display y/z around display x, which is the detector beam axis."""
    angle = np.deg2rad(angle_degrees)
    cosine = np.cos(angle)
    sine = np.sin(angle)
    rotated = np.asarray(xyz, dtype=np.float64).copy()
    rotated[:, 1] = cosine * xyz[:, 1] - sine * xyz[:, 2]
    rotated[:, 2] = sine * xyz[:, 1] + cosine * xyz[:, 2]
    return rotated


def normalized_energy(
    energy: np.ndarray | None,
    count: int,
) -> tuple[np.ndarray, tuple[float, float] | None]:
    if energy is None:
        return np.full(count, 0.45, dtype=np.float64), None
    safe = np.maximum(np.asarray(energy, dtype=np.float64), 0.0)
    log_energy = np.log10(safe + 1e-12)
    low, high = np.quantile(log_energy, (0.05, 0.995))
    if high <= low:
        value = float(np.power(10.0, low))
        return np.full(count, 0.5, dtype=np.float64), (value, value)
    normalized = np.clip((log_energy - low) / (high - low), 0.0, 1.0)
    return normalized, (float(np.power(10.0, low)), float(np.power(10.0, high)))


def valid_time_mask(time: np.ndarray | None, count: int) -> np.ndarray:
    if time is None:
        return np.zeros(count, dtype=bool)
    values = np.asarray(time, dtype=np.float64)
    return np.isfinite(values) & (values > -90.0)


def latest_valid_time(time: np.ndarray | None) -> float | None:
    if time is None:
        return None
    values = np.asarray(time, dtype=np.float64)
    valid = valid_time_mask(values, len(values))
    if not np.any(valid):
        return None
    return float(np.max(values[valid]))


def trim_tracker_after_time(cloud: HitCloud, cutoff: float | None) -> tuple[HitCloud, int]:
    if cutoff is None or cloud.time is None:
        return cloud, 0

    values = np.asarray(cloud.time, dtype=np.float64)
    timed = valid_time_mask(values, len(values))
    keep = ~timed | (values <= cutoff)

    def take(field: np.ndarray | None) -> np.ndarray | None:
        return None if field is None else np.asarray(field)[keep]

    return (
        HitCloud(
            xyz=cloud.xyz[keep],
            energy=take(cloud.energy),
            time=take(cloud.time),
            detector=take(cloud.detector),
            truth_root=take(cloud.truth_root),
            truth_group=take(cloud.truth_group),
            truth_leaf=take(cloud.truth_leaf),
            source_class=take(cloud.source_class),
            event_id=cloud.event_id,
        ),
        int(np.count_nonzero(~keep)),
    )


def normalized_time(
    time: np.ndarray | None,
    count: int,
) -> tuple[np.ndarray, tuple[float, float] | None]:
    normalized = np.full(count, 0.5, dtype=np.float64)
    valid = valid_time_mask(time, count)
    if not np.any(valid):
        return normalized, None
    values = np.asarray(time, dtype=np.float64)
    transformed = np.log1p(np.maximum(values[valid], 0.0))
    low, high = np.quantile(transformed, (0.01, 0.99))
    if high <= low:
        value = float(np.expm1(low))
        normalized[valid] = 0.5
        return normalized, (value, value)
    normalized[valid] = np.clip((transformed - low) / (high - low), 0.0, 1.0)
    return normalized, (float(np.expm1(low)), float(np.expm1(high)))


def position_colors(xyz: np.ndarray) -> np.ndarray:
    colors = np.clip(0.5 + 0.45 * xyz, 0.08, 0.95)
    norms = np.linalg.norm(colors, axis=1, keepdims=True)
    return colors / np.maximum(norms, 1e-8)


def energy_colors(energy_norm: np.ndarray) -> np.ndarray:
    stops = np.linspace(0.0, 1.0, len(ENERGY_COLORS))
    return np.column_stack(
        [np.interp(energy_norm, stops, ENERGY_COLORS[:, channel]) for channel in range(3)]
    )


def time_colors(time_norm: np.ndarray) -> np.ndarray:
    stops = np.linspace(0.0, 1.0, len(TIME_COLORS))
    return np.column_stack(
        [np.interp(time_norm, stops, TIME_COLORS[:, channel]) for channel in range(3)]
    )


def categorical_colors(values: np.ndarray, palette: np.ndarray) -> np.ndarray:
    labels = np.asarray(values).astype(str)
    unique = {label: index for index, label in enumerate(np.unique(labels))}
    indices = np.asarray([unique[label] % len(palette) for label in labels])
    return palette[indices]


def truth_ancestor_options(
    cloud: HitCloud,
    catalog: TruthCatalog,
    limit: int = 12,
) -> list[TruthOption]:
    root_values = cloud.truth_root if cloud.truth_root is not None else cloud.truth_group
    if root_values is None:
        return []
    groups = np.asarray(root_values, dtype=np.int64)
    weights = (
        np.maximum(np.asarray(cloud.energy, dtype=np.float64), 0.0)
        if cloud.energy is not None
        else np.ones(len(groups), dtype=np.float64)
    )
    valid = groups >= 0
    if not np.any(valid):
        return []
    group_ids, inverse = np.unique(groups[valid], return_inverse=True)
    assigned_energy = np.bincount(inverse, weights=weights[valid])
    hit_count = np.bincount(inverse)
    options = [
        TruthOption(
            ancestor_id=int(ancestor_id),
            pdg_id=catalog.ancestor_pdg_id.get(int(ancestor_id), 0),
            assigned_energy=float(assigned_energy[index]),
            hit_count=int(hit_count[index]),
        )
        for index, ancestor_id in enumerate(group_ids)
    ]
    options.sort(key=lambda option: (-option.assigned_energy, option.ancestor_id))
    return options if limit <= 0 else options[:limit]


def highlighted_truth_colors(
    truth_group: np.ndarray | None,
    count: int,
    selected_ancestors: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    return highlighted_truth_branch_colors(
        truth_group,
        truth_group,
        count,
        selected_ancestors,
    )


def truth_palette(count: int) -> np.ndarray:
    if count <= len(TRUTH_COLORS):
        return TRUTH_COLORS[:count]
    golden_ratio = 0.618033988749895
    extra = np.asarray(
        [
            colorsys.hsv_to_rgb((0.08 + index * golden_ratio) % 1.0, 0.68, 0.88)
            for index in range(count - len(TRUTH_COLORS))
        ],
        dtype=np.float64,
    )
    return np.vstack((TRUTH_COLORS, extra))


def hierarchical_truth_group_colors(
    truth_root: np.ndarray | None,
    truth_group: np.ndarray | None,
    truth_leaf: np.ndarray | None,
    selected_roots: Sequence[int],
    catalog: TruthCatalog,
    weights: np.ndarray | None = None,
) -> dict[int, np.ndarray]:
    if truth_root is None or truth_group is None or not selected_roots:
        return {}

    ordered_roots = list(dict.fromkeys(int(root_id) for root_id in selected_roots))
    selected_root_set = set(ordered_roots)
    active_groups: set[int] = set()
    for particle_id, group_id in catalog.particle_to_ancestor.items():
        path = catalog.particle_paths.get(particle_id)
        if path and path[0] in selected_root_set:
            active_groups.add(int(group_id))

    roots = np.asarray(truth_root, dtype=np.int64)
    groups = np.asarray(truth_group, dtype=np.int64)
    valid = np.isin(roots, ordered_roots) & (groups >= 0)
    active_groups.update(int(group_id) for group_id in np.unique(groups[valid]))
    if not active_groups:
        return {}

    children: dict[int, set[int]] = {}
    node_scores: dict[int, float] = {}
    for group_id in active_groups:
        path = catalog.particle_paths.get(group_id, (group_id,))
        if not path or path[0] not in selected_root_set:
            continue
        for parent_id, child_id in zip(path, path[1:]):
            children.setdefault(int(parent_id), set()).add(int(child_id))

    hit_weights = (
        np.ones(len(groups), dtype=np.float64)
        if weights is None
        else np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    )
    score_groups = groups if truth_leaf is None else np.asarray(truth_leaf, dtype=np.int64)
    score_valid = np.isin(roots, ordered_roots) & (score_groups >= 0)
    for group_id, weight in zip(
        score_groups[score_valid], hit_weights[score_valid], strict=True
    ):
        path = catalog.particle_paths.get(int(group_id), (int(group_id),))
        for node_id in path:
            node_scores[int(node_id)] = node_scores.get(int(node_id), 0.0) + float(weight)

    all_nodes = set(active_groups)
    for parent_id, child_ids in children.items():
        all_nodes.add(parent_id)
        all_nodes.update(child_ids)
    palette = truth_palette(max(len(all_nodes), len(ordered_roots)))
    node_color_index = {
        root_id: index for index, root_id in enumerate(ordered_roots)
    }
    next_color_index = len(ordered_roots)
    current_level = ordered_roots
    while current_level:
        next_level: list[int] = []
        for parent_id in current_level:
            child_ids = sorted(children.get(parent_id, ()))
            if not child_ids:
                continue
            largest_child = max(
                child_ids,
                key=lambda child_id: (
                    node_scores.get(child_id, 0.0),
                    catalog.particle_energy.get(child_id, 0.0),
                    -child_id,
                ),
            )
            for child_id in child_ids:
                if child_id == largest_child:
                    node_color_index[child_id] = node_color_index[parent_id]
                else:
                    node_color_index[child_id] = next_color_index
                    next_color_index += 1
                next_level.append(child_id)
        current_level = next_level

    return {
        group_id: palette[node_color_index[group_id]]
        for group_id in active_groups
        if group_id in node_color_index
    }


def highlighted_truth_branch_colors(
    truth_root: np.ndarray | None,
    truth_group: np.ndarray | None,
    count: int,
    selected_roots: Sequence[int],
    group_colors: dict[int, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    colors = np.tile(TRACKER_COLOR, (count, 1))
    highlighted = np.zeros(count, dtype=bool)
    if truth_root is None or truth_group is None or not selected_roots:
        return colors, highlighted
    roots = np.asarray(truth_root, dtype=np.int64)
    groups = np.asarray(truth_group, dtype=np.int64)
    highlighted = np.isin(roots, np.asarray(selected_roots, dtype=np.int64)) & (groups >= 0)
    group_ids = np.unique(groups[highlighted])
    fallback_palette = truth_palette(len(group_ids))
    for fallback_color, group_id in zip(fallback_palette, group_ids, strict=True):
        color = (
            fallback_color
            if group_colors is None
            else group_colors.get(int(group_id), fallback_color)
        )
        colors[highlighted & (groups == group_id)] = color
    return colors, highlighted


def hit_colors(cloud: HitCloud, xyz: np.ndarray, mode: str, energy_norm: np.ndarray) -> tuple[np.ndarray, str]:
    if mode == "auto":
        mode = "energy" if cloud.energy is not None else "position"

    if mode == "detector":
        if cloud.detector is None:
            raise ValueError("--color-by detector requires a detector field")
        colors = np.asarray(
            [DETECTOR_COLORS.get(int(value), (0.62, 0.66, 0.72)) for value in cloud.detector],
            dtype=np.float64,
        )
    elif mode == "energy":
        colors = energy_colors(energy_norm)
    elif mode == "truth":
        if cloud.truth_group is None:
            raise ValueError("--color-by truth requires a truth-group field")
        colors = categorical_colors(cloud.truth_group, TRUTH_COLORS)
    elif mode == "source":
        if cloud.source_class is None:
            raise ValueError("--color-by source requires a source_class field")
        colors = np.asarray(
            [
                (0.66, 0.69, 0.72) if "pileup" in str(value).lower() else (0.16, 0.72, 0.84)
                for value in cloud.source_class
            ],
            dtype=np.float64,
        )
    else:
        colors = position_colors(xyz)
    return np.clip(colors, 0.02, 1.0), mode


def camera_parameters(
    name: str,
    center: np.ndarray,
    frame_scale: float,
    zoom: float,
    custom_position: np.ndarray | None = None,
    custom_target: np.ndarray | None = None,
    custom_fov: float = 60.0,
) -> tuple[np.ndarray, np.ndarray, float]:
    if name in {"custom", "custom-positive", "custom-negative"}:
        if custom_position is None or custom_target is None:
            raise ValueError("--camera custom requires --camera-position and --camera-target")
        origin = custom_position.copy()
        target = custom_target.copy()
        if name == "custom-negative":
            origin[0] *= -1.0
            target[0] *= -1.0
        return origin, target, custom_fov

    if name in {"endcap-positive", "endcap-negative"}:
        direction = 1.0 if name == "endcap-positive" else -1.0
        offset = np.asarray((3.1 * direction, -1.8, 1.6))
        return center + offset * frame_scale * 0.75, center, 40.0

    perspective_angle = np.deg2rad(60.0)
    perspective_elevation = np.deg2rad(25.0)
    perspective_distance = 4.2
    offsets = {
        "perspective": (
            np.asarray(
                (
                    perspective_distance
                    * np.cos(perspective_elevation)
                    * np.sin(perspective_angle),
                    -perspective_distance
                    * np.cos(perspective_elevation)
                    * np.cos(perspective_angle),
                    perspective_distance * np.sin(perspective_elevation),
                )
            ),
            34.0,
        ),
        "side": (np.asarray((0.05, -4.20, 0.45)), 31.0),
    }
    offset, fov = offsets[name]
    return center + offset * frame_scale, center, fov


def fitted_film_dimensions(
    xyz: np.ndarray,
    origin: np.ndarray,
    target: np.ndarray,
    max_width: int,
    max_height: int,
) -> tuple[int, int]:
    forward = target - origin
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray((0.0, 0.0, 1.0)))
    right /= np.linalg.norm(right)
    camera_up = np.cross(right, forward)

    relative = xyz - origin
    depth = np.einsum("ij,j->i", relative, forward)
    visible = depth > 1e-8
    projected_x = np.einsum("ij,j->i", relative[visible], right) / depth[visible]
    projected_y = np.einsum("ij,j->i", relative[visible], camera_up) / depth[visible]
    extent_x = float(np.ptp(projected_x))
    extent_y = float(np.ptp(projected_y))
    if extent_x <= 0 or extent_y <= 0:
        return max_width, max_height

    aspect = np.clip(extent_x / extent_y, 0.35, 4.0)
    max_aspect = max_width / max_height
    if aspect >= max_aspect:
        width = max_width
        height = round(width / aspect)
    else:
        height = max_height
        width = round(height * aspect)
    width = max(320, width + width % 2)
    height = max(320, height + height % 2)
    return width, height


def vector_text(values: np.ndarray) -> str:
    return ",".join(f"{float(value):.7g}" for value in values)


def scene_frame_scale(xyz: np.ndarray) -> float:
    return max(0.36, float(np.max(np.ptp(xyz, axis=0))) * 0.68)


def particle_line_edges(
    xyz: np.ndarray,
    particle_ids: np.ndarray,
    time: np.ndarray,
    catalog: TruthCatalog,
) -> np.ndarray:
    """Approximate paths through timed hits, with inferred ancestry connections.

    Untimed/unassigned hits stay as points. Missing stored generations may be
    bridged to the nearest available ancestor with a preceding hit. These are
    detector-sampled paths, not simulated trajectories or interaction vertices.
    """
    valid = valid_time_mask(time, len(xyz)) & (particle_ids >= 0)
    groups: dict[int, np.ndarray] = {}
    indices = np.flatnonzero(valid)
    # Sort once, then split by particle (stable ties retain input order).
    indices = indices[np.lexsort((indices, time[indices], particle_ids[indices]))]
    if len(indices):
        for group in np.split(indices, np.flatnonzero(np.diff(particle_ids[indices])) + 1):
            groups[int(particle_ids[group[0]])] = group
    edges: list[tuple[int, int]] = []
    for particle, hits in groups.items():
        edges.extend(zip(hits[:-1], hits[1:]))
        first = hits[0]
        for ancestor in reversed(catalog.particle_paths.get(particle, ())[:-1]):
            candidates = groups.get(ancestor)
            if candidates is None:
                continue
            candidates = candidates[time[candidates] <= time[first]]
            if not len(candidates):
                continue
            nearest = candidates[np.argmin(np.sum((xyz[candidates] - xyz[first]) ** 2, axis=1))]
            edges.append((nearest, first))
            break
    result = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    if len(result):
        result = result[np.linalg.norm(xyz[result[:, 0]] - xyz[result[:, 1]], axis=1) > 1e-12]
    return result


def connected_particle_tree(xyz, particle_ids, time, colors, catalog, scale, beam_roll):
    """Insert shared production vertices so every represented ancestry is connected."""
    groups = {}
    for index, pid in enumerate(particle_ids):
        if int(pid) in catalog.particle_paths:
            groups.setdefault(int(pid), []).append(index)
    needed = set()
    for pid in groups:
        needed.update(catalog.particle_paths[pid])
    ordered = sorted(needed)
    if not ordered or any(pid not in catalog.particle_vertices for pid in ordered):
        raise ValueError("Connected particle lines require production vertices for every stored ancestor")
    vertices = np.asarray([catalog.particle_vertices[pid] for pid in ordered])
    if not np.isfinite(vertices).all():
        raise ValueError("Particle production vertices must be finite")
    vertices = rotate_around_beam_axis(display_coordinates(vertices, scale), beam_roll)
    node = {pid: len(xyz) + i for i, pid in enumerate(ordered)}
    vertex_colors = {}
    for pid, hits in groups.items():
        for ancestor in catalog.particle_paths[pid]:
            vertex_colors.setdefault(ancestor, colors[hits[0]])
    all_xyz = np.vstack((xyz, vertices))
    all_colors = np.vstack((colors, [vertex_colors[pid] for pid in ordered]))
    all_time = np.concatenate((time, [catalog.particle_times.get(pid, np.nan) for pid in ordered]))
    children = {}
    for pid in ordered:
        path = catalog.particle_paths.get(pid, (pid,))
        if len(path) > 1:
            children.setdefault(path[-2], []).append(pid)
    edges = []
    for pid in ordered:
        # A child's production vertex is part of both its parent's path and its own.
        samples = groups.get(pid, []) + [node[child] for child in children.get(pid, [])]
        samples.sort(key=lambda i: (all_time[i] if np.isfinite(all_time[i]) else np.inf, i))
        path_nodes = [node[pid]] + samples
        edges.extend(zip(path_nodes[:-1], path_nodes[1:]))
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    # Coincident vertices remain shared geometrically, without degenerate cylinders.
    edges = edges[np.linalg.norm(all_xyz[edges[:, 0]] - all_xyz[edges[:, 1]], axis=1) > 1e-12]
    return all_xyz, all_time, all_colors, edges


def make_scene_xml(
    xyz: np.ndarray,
    colors: np.ndarray,
    radii: np.ndarray,
    opacities: np.ndarray,
    width: int,
    height: int,
    spp: int,
    cameras: Sequence[str],
    zoom: float,
    background: str,
    color_levels: int,
    auto_aspect: bool,
    ground_shadow: bool,
    camera_target: np.ndarray | None = None,
    custom_camera_position: np.ndarray | None = None,
    custom_camera_target: np.ndarray | None = None,
    custom_camera_fov: float = 60.0,
    scene_bounds: np.ndarray | None = None,
    line_edges: np.ndarray | None = None,
    line_radius: float = 0.0007,
    show_points: bool = True,
) -> str:
    if zoom <= 0:
        raise ValueError("--zoom must be positive")
    if color_levels < 2:
        raise ValueError("--color-levels must be at least 2")
    if len(xyz) != len(colors) or len(xyz) != len(radii) or len(xyz) != len(opacities):
        raise ValueError("Coordinates, colors, radii, and opacities must have equal lengths")
    if np.any(radii <= 0):
        raise ValueError("Hit radii must be positive")
    if np.any((opacities < 0) | (opacities > 1)):
        raise ValueError("Hit opacities must be between 0 and 1")

    if not np.isfinite(line_radius) or line_radius <= 0:
        raise ValueError("Line radius must be finite and positive")
    bounds_xyz = xyz if scene_bounds is None else scene_bounds
    bounds_midpoint = (np.min(bounds_xyz, axis=0) + np.max(bounds_xyz, axis=0)) * 0.5
    target = bounds_midpoint if camera_target is None else np.asarray(camera_target, dtype=np.float64)
    frame_scale = scene_frame_scale(bounds_xyz)
    camera_zoom = {
        "perspective": 1.30,
        "side": 1.0,
        "endcap-positive": 1.0,
        "endcap-negative": 1.0,
        "custom": 1.0,
        "custom-positive": 1.0,
        "custom-negative": 1.0,
    }
    max_depth = -1 if ground_shadow else 6
    pieces = [
        '<scene version="0.6.0">\n',
        '  <integrator type="path">\n',
        f'    <integer name="maxDepth" value="{max_depth}"/>\n',
        '  </integrator>\n',
    ]

    if ground_shadow:
        pieces.extend(
            (
                '  <bsdf type="roughplastic" id="floor_material">\n',
                '    <string name="distribution" value="ggx"/>\n',
                '    <float name="alpha" value="0.05"/>\n',
                '    <float name="intIOR" value="1.46"/>\n',
                '    <rgb name="diffuseReflectance" value="1,1,1"/>\n',
                '  </bsdf>\n',
            )
        )

    for camera in cameras:
        view_scale = frame_scale / (zoom * camera_zoom[camera])
        origin, look_target, fov = camera_parameters(
            camera,
            target,
            view_scale,
            zoom,
            custom_camera_position,
            custom_camera_target,
            custom_camera_fov,
        )
        camera_id = camera.replace("-", "_")
        near_clip = 0.01
        if camera in {
            "endcap-positive",
            "endcap-negative",
            "custom",
            "custom-positive",
            "custom-negative",
        }:
            film_width, film_height = width, height
        else:
            film_width, film_height = (
                fitted_film_dimensions(xyz, origin, look_target, width, height)
                if auto_aspect
                else (width, height)
            )
        pieces.extend(
            (
                f'  <sensor type="perspective" id="camera_{camera_id}">\n',
                f'    <float name="nearClip" value="{near_clip}"/>\n',
                f'    <float name="farClip" value="{CAMERA_FAR_CLIP:.7g}"/>\n',
                '    <transform name="toWorld">\n',
                f'      <lookat origin="{vector_text(origin)}" target="{vector_text(look_target)}" up="0,0,1"/>\n',
                '    </transform>\n',
                *(
                    ('    <string name="fovAxis" value="y"/>\n',)
                    if camera in {"custom", "custom-positive", "custom-negative"}
                    else ()
                ),
                f'    <float name="fov" value="{fov}"/>\n',
                '    <sampler type="independent">\n',
                f'      <integer name="sampleCount" value="{spp}"/>\n',
                '    </sampler>\n',
                '    <film type="hdrfilm">\n',
                f'      <integer name="width" value="{film_width}"/>\n',
                f'      <integer name="height" value="{film_height}"/>\n',
                '      <string name="pixelFormat" value="rgba"/>\n',
                f'      <rfilter type="{"gaussian" if ground_shadow else "tent"}"/>\n',
                '    </film>\n',
                '  </sensor>\n',
            )
        )

    if background == "charcoal" and not ground_shadow:
        pieces.extend(
            (
                '  <emitter type="constant">\n',
                '    <rgb name="radiance" value="0.010,0.013,0.020"/>\n',
                '  </emitter>\n',
            )
        )

    if ground_shadow:
        floor_z = float(np.min(bounds_xyz[:, 2]) - 0.16)
        pieces.extend(
            (
                '  <shape type="rectangle">\n',
                '    <ref name="bsdf" id="floor_material"/>\n',
                '    <transform name="toWorld">\n',
                f'      <scale x="{GROUND_PLANE_SCALE:.7g}" y="{GROUND_PLANE_SCALE:.7g}" z="1"/>\n',
                f'      <translate z="{floor_z:.7g}"/>\n',
                '    </transform>\n',
                '  </shape>\n',
            )
        )

    quantized = np.round(colors * (color_levels - 1)) / (color_levels - 1)
    styles, style_indices = np.unique(
        np.column_stack((quantized, radii, opacities)),
        axis=0,
        return_inverse=True,
    )
    for style_index, style in enumerate(styles):
        color = style[:3]
        radius = style[3]
        opacity = style[4]
        pieces.extend(
            (
                f'  <shape type="shapegroup" id="hit_style_{style_index:03d}">\n',
                '    <shape type="sphere">\n',
                f'      <float name="radius" value="{float(radius):.7g}"/>\n',
            )
        )
        if opacity < 1.0:
            pieces.extend(
                (
                    '      <bsdf type="mask">\n',
                    f'        <float name="opacity" value="{opacity:.7g}"/>\n',
                    '        <bsdf type="diffuse">\n',
                    f'          <rgb name="reflectance" value="{vector_text(color)}"/>\n',
                    '        </bsdf>\n',
                    '      </bsdf>\n',
                )
            )
        elif ground_shadow:
            pieces.extend(
                (
                    '      <bsdf type="diffuse">\n',
                    f'        <rgb name="reflectance" value="{vector_text(color)}"/>\n',
                    '      </bsdf>\n',
                )
            )
        else:
            pieces.extend(
                (
                    '      <bsdf type="roughplastic">\n',
                    '        <float name="alpha" value="0.16"/>\n',
                    f'        <rgb name="diffuseReflectance" value="{vector_text(color)}"/>\n',
                    '      </bsdf>\n',
                )
            )
        pieces.extend(('    </shape>\n', '  </shape>\n'))

    if line_edges is not None:
        for start, end in line_edges:
            pieces.extend((
                '  <shape type="cylinder">\n',
                f'    <point name="p0" value="{vector_text(xyz[start])}"/>\n',
                f'    <point name="p1" value="{vector_text(xyz[end])}"/>\n',
                f'    <float name="radius" value="{line_radius:.7g}"/>\n',
                '    <bsdf type="diffuse">\n',
                f'      <rgb name="reflectance" value="{vector_text(colors[end])}"/>\n',
                '    </bsdf>\n',
                '  </shape>\n',
            ))

    for point, style_index in (zip(xyz, style_indices, strict=True) if show_points else ()):
        pieces.extend(
            (
                '  <shape type="instance">\n',
                f'    <ref id="hit_style_{style_index:03d}"/>\n',
                '    <transform name="toWorld">\n',
                f'      <translate x="{point[0]:.7g}" y="{point[1]:.7g}" z="{point[2]:.7g}"/>\n',
                '    </transform>\n',
                '  </shape>\n',
            )
        )

    if ground_shadow:
        pieces.extend(
            (
                '  <shape type="rectangle">\n',
                '    <transform name="toWorld">\n',
                '      <scale x="10" y="10" z="1"/>\n',
                '      <lookat origin="-4,4,20" target="0,0,0" up="0,0,1"/>\n',
                '    </transform>\n',
                '    <emitter type="area">\n',
                '      <rgb name="radiance" value="6,6,6"/>\n',
                '    </emitter>\n',
                '  </shape>\n',
            )
        )
    else:
        pieces.extend(
            (
                '  <emitter type="point">\n',
                '    <point name="position" x="0" y="0.14" z="0.014"/>\n',
                '    <rgb name="intensity" value="0.25,0.25,0.25"/>\n',
                '  </emitter>\n',
                '  <emitter type="point">\n',
                '    <point name="position" x="-2.5" y="-3.5" z="5.0"/>\n',
                '    <rgb name="intensity" value="22,20,18"/>\n',
                '  </emitter>\n',
                '  <emitter type="point">\n',
                '    <point name="position" x="3.5" y="2.0" z="2.0"/>\n',
                '    <rgb name="intensity" value="8,10,14"/>\n',
                '  </emitter>\n',
                '  <emitter type="point">\n',
                '    <point name="position" x="0" y="-3.0" z="1.2"/>\n',
                '    <rgb name="intensity" value="12,12,12"/>\n',
                '  </emitter>\n',
                '  <emitter type="point">\n',
                '    <point name="position" x="0" y="3.0" z="1.2"/>\n',
                '    <rgb name="intensity" value="9,9,9"/>\n',
                '  </emitter>\n',
                '  <emitter type="point">\n',
                '    <point name="position" x="0" y="0" z="-3.0"/>\n',
                '    <rgb name="intensity" value="7,7,7"/>\n',
                '  </emitter>\n',
            )
        )
    pieces.append('</scene>\n')
    return "".join(pieces)


def format_energy(value: float) -> str:
    if value < 0.001:
        return f"{value * 1e6:.0f} keV"
    if value < 1.0:
        return f"{value * 1e3:.1f} MeV"
    return f"{value:.2g} GeV"


def add_energy_legend(
    image: Image.Image,
    energy_range: tuple[float, float],
    background: str,
    label: str = "Cell energy (log)",
) -> None:
    width, height = image.size
    bar_width = max(150, min(240, width // 4))
    bar_height = max(10, height // 60)
    margin = max(20, width // 48)
    x0 = width - margin - bar_width
    y0 = height - margin - bar_height - 18

    stops = np.linspace(0.0, 1.0, len(ENERGY_COLORS))
    positions = np.linspace(0.0, 1.0, bar_width)
    gradient = np.column_stack(
        [np.interp(positions, stops, ENERGY_COLORS[:, channel]) for channel in range(3)]
    )
    gradient = np.clip(np.rint(gradient * 255.0), 0, 255).astype(np.uint8)
    gradient_image = Image.fromarray(np.repeat(gradient[None, :, :], bar_height, axis=0), mode="RGB")
    image.paste(gradient_image, (x0, y0))

    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", max(12, height // 55))
    except OSError:
        font = ImageFont.load_default()
    label_color = (35, 40, 46) if background == "white" else (224, 229, 236)
    low_text = format_energy(energy_range[0])
    high_text = format_energy(energy_range[1])
    draw.text((x0, y0 - 20), label, fill=label_color, font=font)
    draw.text((x0, y0 + bar_height + 3), low_text, fill=label_color, font=font)
    high_box = draw.textbbox((0, 0), high_text, font=font)
    draw.text(
        (x0 + bar_width - (high_box[2] - high_box[0]), y0 + bar_height + 3),
        high_text,
        fill=label_color,
        font=font,
    )


def soften_floor_horizon(rgb: np.ndarray) -> np.ndarray:
    height, width, _ = rgb.shape
    edge_width = max(1, width // 5)
    edge_pixels = np.concatenate((rgb[:, :edge_width], rgb[:, -edge_width:]), axis=1)
    edge_luminance = np.mean(edge_pixels, axis=-1)
    row_luminance = np.median(edge_luminance, axis=1)
    search_start = max(1, int(height * 0.20))
    search_stop = min(height - 1, int(height * 0.75))
    gradient = np.diff(row_luminance)
    horizon = search_start + int(np.argmin(gradient[search_start:search_stop])) + 1

    fade_depth = max(64, int(height * 0.30))
    rows = np.arange(height, dtype=np.float64)
    progress = np.clip((rows - horizon) / fade_depth, 0.0, 1.0)
    row_weight = np.where(rows >= horizon, 0.5 * (1.0 + np.cos(np.pi * progress)), 0.0)
    row_weight[rows >= horizon + fade_depth] = 0.0

    luminance = np.mean(rgb, axis=-1)
    chroma = np.ptp(rgb, axis=-1)
    neutral_weight = np.clip((0.14 - chroma) / 0.10, 0.0, 1.0)
    bright_weight = np.clip((luminance - 0.45) / 0.45, 0.0, 1.0)
    weight = row_weight[:, None] * neutral_weight * bright_weight
    ridge_width = max(4.0, height * 0.020)
    ridge_weight = np.exp(-0.5 * ((rows - horizon) / ridge_width) ** 2)
    ridge_brightness = np.clip((luminance - 0.25) / 0.35, 0.0, 1.0)
    weight = np.maximum(weight, ridge_weight[:, None] * neutral_weight * ridge_brightness)
    weight = 1.0 - (1.0 - weight) ** 2
    return rgb + (1.0 - rgb) * weight[..., None]


def exr_to_png(
    exr_path: Path,
    png_path: Path,
    exposure: float,
    background: str,
    energy_range: tuple[float, float] | None = None,
    direct_tone_map: bool = False,
    soft_floor_transition: bool = False,
    allow_empty: bool = False,
) -> None:
    exr = OpenEXR.InputFile(str(exr_path))
    pixel_type = Imath.PixelType(Imath.PixelType.FLOAT)
    window = exr.header()["dataWindow"]
    width = window.max.x - window.min.x + 1
    height = window.max.y - window.min.y + 1
    channels = [
        np.frombuffer(exr.channel(name, pixel_type), dtype=np.float32).reshape(height, width)
        for name in "RGB"
    ]
    channel_names = set(exr.header()["channels"])
    alpha = (
        np.frombuffer(exr.channel("A", pixel_type), dtype=np.float32).reshape(height, width)
        if "A" in channel_names
        else None
    )
    rgb = np.stack(channels, axis=-1).astype(np.float64)
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(rgb))
    if peak <= 0 and not allow_empty:
        raise RuntimeError(f"Mitsuba produced an empty image: {exr_path}")

    rgb = np.maximum(rgb * (2.0 ** exposure), 0.0)
    if alpha is not None and background in {"transparent", "white", "black"}:
        alpha = np.clip(alpha, 0.0, 1.0)
        rgb = np.divide(
            rgb,
            alpha[..., None],
            out=np.zeros_like(rgb),
            where=alpha[..., None] > 1e-8,
        )
    if not direct_tone_map:
        rgb = rgb / (1.0 + rgb)
    rgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.power(rgb, 1.0 / 2.4) - 0.055)
    if background in {"white", "black"}:
        if alpha is None:
            alpha = (np.max(rgb, axis=-1) > 1e-8).astype(np.float64)
        alpha = np.clip(alpha, 0.0, 1.0)[..., None]
        backdrop = 1.0 if background == "white" else 0.0
        rgb = rgb * alpha + backdrop * (1.0 - alpha)
    if soft_floor_transition and background == "white":
        rgb = soften_floor_horizon(rgb)
    pixels = np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    if background == "transparent":
        if alpha is None:
            alpha = (np.max(rgb, axis=-1) > 1e-8).astype(np.float64)
        alpha_pixels = np.clip(np.rint(alpha * 255.0), 0, 255).astype(np.uint8)
        image = Image.fromarray(np.dstack((pixels, alpha_pixels)), mode="RGBA")
    else:
        image = Image.fromarray(pixels, mode="RGB")
    if energy_range is not None:
        add_energy_legend(image, energy_range, background)
    image.save(png_path)


def output_for_view(output: Path, camera: str, multiple: bool) -> Path:
    if not multiple:
        return output
    return output.with_name(f"{output.stem}_{camera}{output.suffix}")


def video_time_steps(time: np.ndarray, frame_count: int) -> np.ndarray:
    if frame_count <= 0:
        raise ValueError("--video-frames must be positive")
    valid = valid_time_mask(time, len(time))
    if not np.any(valid):
        raise ValueError("Time-reveal videos require at least one hit with a valid time or t")
    low, high = float(np.min(time[valid])), float(np.max(time[valid]))
    if frame_count == 1:
        return np.asarray((high,))
    return np.linspace(low, high, frame_count)


def encode_video(frame_pattern: Path, frame_count: int, video_output: Path, fps: int) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to encode videos but was not found on PATH")
    video_output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-loglevel",
        "warning",
        "-framerate",
        str(fps),
        "-i",
        str(frame_pattern),
        "-frames:v",
        str(frame_count),
        "-vf",
        "pad=ceil(iw/2)*2:ceil(ih/2)*2,format=yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(video_output),
    ]
    subprocess.run(command, check=True)


def render_time_video(
    xyz: np.ndarray,
    colors: np.ndarray,
    radii: np.ndarray,
    opacities: np.ndarray,
    time: np.ndarray,
    output: Path,
    video_output: Path | None,
    frame_count: int,
    fps: int,
    width: int,
    height: int,
    spp: int,
    zoom: float,
    background: str,
    color_levels: int,
    ground_shadow: bool,
    target: np.ndarray,
    camera: str,
    camera_position: np.ndarray | None,
    camera_target: np.ndarray | None,
    camera_fov: float,
    exposure: float,
    energy_range: tuple[float, float] | None,
    keep_exr: bool,
    direct_tone_map: bool,
    soft_floor_transition: bool,
    xml_only: bool,
    visible_frames: int = 0,
    line_edges: np.ndarray | None = None,
    line_radius: float = 0.0007,
    show_points: bool = True,
) -> Path:
    if np.asarray(time).shape != (len(xyz),):
        raise ValueError("Each rendered hit must have one time value")
    steps = video_time_steps(time, frame_count)
    if visible_frames < 0:
        raise ValueError("--video-visible-frames cannot be negative")
    if fps <= 0:
        raise ValueError("--video-fps must be positive")
    if zoom <= 0:
        raise ValueError("--zoom must be positive")
    if not xml_only and shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required to encode videos but was not found on PATH")
    video_path = video_output or output.with_suffix(".mp4")
    frame_dir = video_path.with_name(f"{video_path.stem}_frames")
    frame_dir.mkdir(parents=True, exist_ok=True)
    frame_pattern = frame_dir / "frame_%04d.png"
    timed = valid_time_mask(time, len(xyz))
    arrival_frames = np.zeros(len(xyz), dtype=np.int64)
    arrival_frames[timed] = np.searchsorted(steps, time[timed], side="left")
    print(f"Video event time: {steps[0]:.6g} to {steps[-1]:.6g} (input time units)")
    print(f"Untimed context hits visible throughout: {np.count_nonzero(~timed)}")
    if visible_frames:
        print(f"Timed-hit visibility: {visible_frames} frames after first appearance")
    for frame_index, event_time in enumerate(steps):
        frame_stem = f"frame_{frame_index:04d}"
        frame_png = frame_dir / f"{frame_stem}.png"
        frame_xml = frame_dir / f"{frame_stem}.xml"
        visible = ~timed | (
            (arrival_frames <= frame_index)
            & ((frame_index < arrival_frames + visible_frames) if visible_frames else True)
        )
        frame_edges = None
        if line_edges is not None:
            remap = np.cumsum(visible) - 1
            frame_edges = remap[line_edges[np.all(visible[line_edges], axis=1)]]
        frame_xml.write_text(
            make_scene_xml(
                xyz[visible],
                colors[visible],
                radii[visible],
                opacities[visible],
                width,
                height,
                spp,
                (camera,),
                zoom,
                background,
                color_levels,
                False,
                ground_shadow,
                target,
                camera_position,
                camera_target,
                camera_fov,
                scene_bounds=xyz,
                line_edges=frame_edges,
                line_radius=line_radius,
                show_points=show_points,
            ),
            encoding="utf-8",
        )
        print(
            f"Video frame {frame_index + 1}/{frame_count}: "
            f"t={event_time:.6g}, {np.count_nonzero(visible)} hits: {frame_png}"
        )
        if not xml_only:
            render_views(
                frame_xml,
                frame_png,
                (camera,),
                exposure,
                background,
                energy_range,
                keep_exr,
                direct_tone_map,
                soft_floor_transition,
                allow_empty=not np.any(visible),
            )
    if xml_only:
        print(f"Video frame XMLs: {frame_dir}")
        return video_path
    encode_video(frame_pattern, frame_count, video_path, fps)
    print(f"Video frames: {frame_dir}")
    print(f"Video: {video_path}")
    return video_path


def render_views(
    xml_path: Path,
    output: Path,
    cameras: Sequence[str],
    exposure: float,
    background: str,
    energy_range: tuple[float, float] | None,
    keep_exr: bool,
    direct_tone_map: bool,
    soft_floor_transition: bool,
    allow_empty: bool = False,
) -> list[Path]:
    import mitsuba as mi

    if mi.variant() != "scalar_rgb":
        mi.set_variant("scalar_rgb")
    print("Loading batched Mitsuba scene (scalar_rgb)...")
    scene = mi.load_file(str(xml_path))
    outputs = []
    multiple = len(cameras) > 1
    for sensor_index, camera in enumerate(cameras):
        view_output = output_for_view(output, camera, multiple)
        exr_path = view_output.with_suffix(".exr")
        print(f"Rendering {camera} view...")
        rendered = mi.render(scene, sensor=sensor_index)
        mi.Bitmap(rendered).write(str(exr_path))
        exr_to_png(
            exr_path,
            view_output,
            exposure,
            background,
            energy_range,
            direct_tone_map,
            soft_floor_transition,
            allow_empty=allow_empty,
        )
        if not keep_exr:
            exr_path.unlink(missing_ok=True)
        outputs.append(view_output)
    return outputs


def main() -> int:
    args = parse_args()
    if args.video_frames < 0:
        raise ValueError("--video-frames cannot be negative")
    if args.video_visible_frames < 0:
        raise ValueError("--video-visible-frames cannot be negative")
    video_frame_count = args.video_frames
    if args.video_output is not None and video_frame_count == 0:
        video_frame_count = 120
    if video_frame_count and args.video_fps <= 0:
        raise ValueError("--video-fps must be positive")
    if args.camera_position is not None or args.camera_target is not None:
        if args.camera_position is None or args.camera_target is None:
            raise ValueError("Supply both --camera-position and --camera-target")
        if args.camera == "perspective":
            args.camera = "custom"
    truth_catalog = (
        load_truth_catalog(
            args.particles,
            args.event_id,
            args.primary_ancestors,
            args.truth_depth,
        )
        if args.particles is not None
        else None
    )
    if args.lines_only and not args.particle_lines:
        raise ValueError("--lines-only requires --particle-lines")
    if args.particle_lines and truth_catalog is None:
        raise ValueError("--particle-lines requires --particles for ancestry relationships")
    cloud = filter_finite(load_hits(args.input, args.event_id, truth_catalog))
    calo_latest_time = latest_valid_time(cloud.time)
    input_count = len(cloud.xyz)
    cloud = select_hits(cloud, args.max_hits, args.selection, args.seed)
    xyz, detector_scale = normalize_coordinates(cloud.xyz)
    energy_norm, energy_range = normalized_energy(cloud.energy, len(xyz))
    selected_truth_roots = args.truth_ancestors or []
    primary_truth_mode = args.color_by == "truth" and truth_catalog is not None
    truth_group_colors: dict[int, np.ndarray] = {}
    if args.color_by == "time":
        colors = np.tile(TRACKER_COLOR, (len(xyz), 1))
        color_mode = "time"
    elif primary_truth_mode:
        truth_group_colors = hierarchical_truth_group_colors(
            cloud.truth_root,
            cloud.truth_group,
            cloud.truth_leaf,
            selected_truth_roots,
            truth_catalog,
            cloud.energy,
        )
        colors, truth_highlighted = highlighted_truth_branch_colors(
            cloud.truth_root,
            cloud.truth_group,
            len(xyz),
            selected_truth_roots,
            truth_group_colors,
        )
        color_mode = "truth"
    else:
        colors, color_mode = hit_colors(cloud, xyz, args.color_by, energy_norm)
    truth_render_mask = (
        truth_highlighted.copy()
        if primary_truth_mode
        else np.ones(len(xyz), dtype=bool)
    )
    radii = np.full(len(xyz), args.radius, dtype=np.float64)
    opacities = np.ones(len(xyz), dtype=np.float64)
    energy_detector_mask = np.ones(len(xyz), dtype=bool)
    if color_mode == "energy" and args.energy_detectors is not None:
        if cloud.detector is None:
            raise ValueError("--energy-detectors requires a detector field")
        energy_detector_mask = np.isin(
            np.asarray(cloud.detector), np.asarray(args.energy_detectors)
        )
        colors[~energy_detector_mask] = TRACKER_COLOR
        radii[~energy_detector_mask] = args.tracker_radius
        opacities[~energy_detector_mask] = args.tracker_opacity
    if primary_truth_mode:
        radii[~truth_highlighted] = args.tracker_radius
        opacities[~truth_highlighted] = args.tracker_opacity

    line_ids = (np.asarray(cloud.truth_leaf) if cloud.truth_leaf is not None
                else np.full(len(cloud.xyz), -1, dtype=np.int64))
    tracker_count = 0
    tracker_input_count = 0
    tracker_removed_after_calo = 0
    tracker_time: np.ndarray | None = None
    if args.tracker_hits is not None:
        event_id = args.event_id if args.event_id is not None else cloud.event_id
        tracker = filter_finite(load_tracker_hits(args.tracker_hits, event_id, truth_catalog))
        tracker_input_count = len(tracker.xyz)
        if args.trim_tracker_after_calo:
            tracker, tracker_removed_after_calo = trim_tracker_after_time(
                tracker, calo_latest_time
            )
        tracker_count = len(tracker.xyz)
        line_ids = np.concatenate((line_ids, tracker.truth_leaf if tracker.truth_leaf is not None
                                   else np.full(tracker_count, -1, dtype=np.int64)))
        tracker_time = tracker.time
        tracker_xyz = display_coordinates(tracker.xyz, detector_scale)
        xyz = np.vstack((xyz, tracker_xyz))
        tracker_colors = np.tile(TRACKER_COLOR, (tracker_count, 1))
        tracker_truth_highlighted = np.ones(tracker_count, dtype=bool)
        if primary_truth_mode:
            tracker_colors, tracker_truth_highlighted = highlighted_truth_branch_colors(
                tracker.truth_root,
                tracker.truth_group,
                tracker_count,
                selected_truth_roots,
                truth_group_colors,
            )
        colors = np.vstack((colors, tracker_colors))
        truth_render_mask = np.concatenate(
            (truth_render_mask, tracker_truth_highlighted)
        )
        radii = np.concatenate(
            (radii, np.full(tracker_count, args.tracker_radius, dtype=np.float64))
        )
        opacities = np.concatenate(
            (opacities, np.full(tracker_count, args.tracker_opacity, dtype=np.float64))
        )
    calo_time = (
        np.asarray(cloud.time, dtype=np.float64)
        if cloud.time is not None
        else np.full(len(cloud.xyz), np.nan)
    )
    tracker_time_values = (
        np.asarray(tracker_time, dtype=np.float64)
        if tracker_time is not None
        else np.full(tracker_count, np.nan)
    )
    all_time = np.concatenate((calo_time, tracker_time_values))
    time_range = None
    if color_mode == "time":
        time_norm, time_range = normalized_time(all_time, len(xyz))
        colors = time_colors(time_norm)
        colors[~valid_time_mask(all_time, len(xyz))] = TRACKER_COLOR
    hidden_gray_count = 0
    if primary_truth_mode and not args.show_gray_points:
        hidden_gray_count = int(np.count_nonzero(~truth_render_mask))
        if not np.any(truth_render_mask):
            raise ValueError(
                "No hits belong to the selected --truth-roots; enable gray points or "
                "select a root containing hits"
            )
        xyz = xyz[truth_render_mask]
        colors = colors[truth_render_mask]
        radii = radii[truth_render_mask]
        opacities = opacities[truth_render_mask]
        all_time = all_time[truth_render_mask]
        line_ids = line_ids[truth_render_mask]
    xyz = rotate_around_beam_axis(xyz, args.beam_roll)
    line_edges = None
    if args.particle_lines:
        hit_count = len(xyz)
        xyz, all_time, colors, line_edges = connected_particle_tree(
            xyz, line_ids, all_time, colors, truth_catalog, detector_scale, args.beam_roll)
        if color_mode == "time":
            # Newly inserted production vertices must use their own timestamps,
            # rather than inheriting the color of a descendant hit.
            time_norm, time_range = normalized_time(all_time, len(xyz))
            colors = time_colors(time_norm)
            colors[~valid_time_mask(all_time, len(xyz))] = TRACKER_COLOR
        added = len(xyz) - hit_count
        radii = np.concatenate((radii, np.full(added, args.radius)))
        opacities = np.concatenate((opacities, np.zeros(added)))
        print(f"Connected particle line segments: {len(line_edges)}; ancestry vertices: {added}")
        if not len(line_edges):
            raise ValueError("No particle lines found: need timed hits with direct particle IDs")
    if args.camera == "all":
        cameras = ("perspective", "side", "endcap-positive", "endcap-negative")
    elif args.camera == "endcaps":
        cameras = ("endcap-positive", "endcap-negative")
    elif args.camera == "custom-pair":
        cameras = ("custom-positive", "custom-negative")
    elif args.camera == "overall":
        cameras = ("perspective", "side")
    else:
        cameras = (args.camera,)

    if video_frame_count:
        if len(cameras) != 1:
            raise ValueError("Time-reveal videos require one camera; use --camera custom or a single preset")
        video_time_steps(all_time, video_frame_count)
        if not args.xml_only and shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg is required to encode videos but was not found on PATH")

    output = args.output or (
        Path(__file__).resolve().parent
        / "mitsuba_preview"
        / f"{args.input.stem}_mitsuba.png"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.camera in {"custom", "custom-pair"} and (
        args.camera_position is None or args.camera_target is None
    ):
        raise ValueError("--camera custom requires --camera-position and --camera-target")

    print(f"Calorimeter hits: {len(cloud.xyz)} of {input_count}")
    if args.tracker_hits is not None:
        print(f"Tracker hits: {tracker_count} of {tracker_input_count}")
        if args.trim_tracker_after_calo and calo_latest_time is not None:
            print(f"Tracker time cutoff (latest calo hit): {calo_latest_time:.6g}")
            print(f"Tracker hits removed after cutoff: {tracker_removed_after_calo}")
        elif args.trim_tracker_after_calo:
            print("Tracker time cutoff: unavailable; calorimeter input has no valid timing")
        print(f"Tracker opacity: {args.tracker_opacity:.3g}")
    print(f"Available rendered hits: {len(xyz)}")
    print(f"Detector scale: {detector_scale:.6g}")
    print(f"Color mode: {color_mode}")
    if color_mode == "energy" and args.energy_detectors is not None:
        selected_ids = ", ".join(str(value) for value in args.energy_detectors) or "none"
        print(f"Energy-colored detector IDs: {selected_ids}")
    if primary_truth_mode:
        print(f"Truth coloring depth: {truth_catalog.truth_depth}")
        selected_ids = ", ".join(str(value) for value in selected_truth_roots) or "none"
        print(f"Selected primary root IDs: {selected_ids}")
        print(f"Gray points: {'shown' if args.show_gray_points else 'hidden'}")
        if hidden_gray_count:
            print(f"Gray hits removed from scene: {hidden_gray_count}")
    if color_mode == "time":
        if time_range is None:
            print("Time range: unavailable; hits without time are gray")
        else:
            print(f"Time range (1%-99%, log-scaled): {time_range[0]:.4g} to {time_range[1]:.4g}")
    print(f"Beam roll: {args.beam_roll:.3g} degrees")

    legend_range = energy_range if color_mode == "energy" and args.legend else None
    detector_midpoint = (np.min(xyz, axis=0) + np.max(xyz, axis=0)) * 0.5
    custom_position = (
        np.asarray(args.camera_position, dtype=np.float64)
        if args.camera_position is not None
        else None
    )
    custom_target = (
        np.asarray(args.camera_target, dtype=np.float64)
        if args.camera_target is not None
        else None
    )
    multiple = len(cameras) > 1
    scene_jobs: list[tuple[Path, Path, str]] = []
    for camera in cameras:
        view_output = output_for_view(output, camera, multiple)
        xml_path = view_output.with_suffix(".xml")
        xml_path.write_text(
            make_scene_xml(
                xyz,
                colors,
                radii,
                opacities,
                args.width,
                args.height,
                args.spp,
                (camera,),
                args.zoom,
                args.background,
                args.color_levels,
                not args.fixed_aspect,
                args.ground_shadow,
                detector_midpoint,
                custom_position,
                custom_target,
                args.camera_fov,
                line_edges=line_edges,
                line_radius=args.line_radius,
                show_points=not args.lines_only,
            ),
            encoding="utf-8",
        )
        print(f"{camera} hits: {len(xyz)}")
        print(f"Scene: {xml_path}")
        scene_jobs.append((xml_path, view_output, camera))

    if args.xml_only and video_frame_count == 0:
        return 0

    outputs = []
    if not args.xml_only:
        for xml_path, view_output, camera in scene_jobs:
            outputs.extend(
                render_views(
                    xml_path,
                    view_output,
                    (camera,),
                    args.exposure,
                    args.background,
                    legend_range,
                    args.keep_exr,
                    args.ground_shadow,
                    args.soft_floor_transition,
                )
            )
        for view_output in outputs:
            print(f"Image: {view_output}")
    if video_frame_count > 0:
        video_width, video_height = args.width, args.height
        if cameras[0] in {"perspective", "side"} and not args.fixed_aspect:
            scale = scene_frame_scale(xyz) / args.zoom
            if cameras[0] == "perspective":
                scale /= 1.30
            origin, look_target, _ = camera_parameters(
                cameras[0], detector_midpoint, scale, args.zoom
            )
            video_width, video_height = fitted_film_dimensions(
                xyz, origin, look_target, args.width, args.height
            )
        render_time_video(
            xyz,
            colors,
            radii,
            opacities,
            all_time,
            output,
            args.video_output,
            video_frame_count,
            args.video_fps,
            video_width,
            video_height,
            args.spp,
            args.zoom,
            args.background,
            args.color_levels,
            args.ground_shadow,
            detector_midpoint,
            cameras[0],
            custom_position,
            custom_target,
            args.camera_fov,
            args.exposure,
            legend_range,
            args.keep_exr,
            args.ground_shadow,
            args.soft_floor_transition,
            args.xml_only,
            visible_frames=args.video_visible_frames,
            line_edges=line_edges,
            line_radius=args.line_radius,
            show_points=not args.lines_only,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
