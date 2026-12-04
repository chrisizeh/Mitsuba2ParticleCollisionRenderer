#!/usr/bin/env python3
"""Interactively choose a ColliderML camera direction before a Mitsuba render."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from matplotlib.widgets import Button, CheckButtons, Slider, TextBox

from render_colliderml_event import (
    CAMERA_FAR_CLIP,
    DEFAULT_HIT_RADIUS,
    DEFAULT_TRACKER_RADIUS,
    TRACKER_COLOR,
    display_coordinates,
    filter_finite,
    highlighted_truth_branch_colors,
    hierarchical_truth_group_colors,
    hit_colors,
    load_hits,
    load_tracker_hits,
    load_truth_catalog,
    latest_valid_time,
    normalize_coordinates,
    normalized_energy,
    normalized_time,
    rotate_around_beam_axis,
    time_colors,
    trim_tracker_after_time,
    truth_ancestor_options,
    truth_catalog_at_depth,
    valid_time_mask,
)


ENDCAP_PRESETS = {
    "positive": {
        "azimuth": -30.0,
        "beam_roll": 0.0,
        "distance": 4.0,
    },
    "negative": {
        "azimuth": -150.0,
        "beam_roll": 0.0,
        "distance": 4.0,
    },
}

ASPECT_PRESETS = {
    "21:9": 21.0 / 9.0,
    "16:9": 16.0 / 9.0,
    "3:2": 3.0 / 2.0,
    "4:3": 4.0 / 3.0,
    "1:1": 1.0,
}

TUNER_VERTICAL_FOV = 60.0
FIXED_CAMERA_ELEVATION = 0.0
MITSUBA_NEAR_CLIP = 0.01
MITSUBA_FAR_CLIP = CAMERA_FAR_CLIP


def parse_aspect(value: str) -> float:
    if ":" in value:
        width_text, height_text = value.split(":", 1)
        width = float(width_text)
        height = float(height_text)
        if width <= 0 or height <= 0:
            raise argparse.ArgumentTypeError("aspect dimensions must be positive")
        return width / height
    ratio = float(value)
    if ratio <= 0:
        raise argparse.ArgumentTypeError("aspect ratio must be positive")
    return ratio


def set_plot_aspect(fig: plt.Figure, ax: plt.Axes, ratio: float) -> None:
    available_left, available_bottom = 0.02, 0.30
    available_width, available_height = 0.96, 0.61
    figure_width, figure_height = fig.get_size_inches()
    available_ratio = (
        available_width * figure_width / (available_height * figure_height)
    )
    if ratio >= available_ratio:
        width = available_width
        height = available_width * figure_width / (ratio * figure_height)
    else:
        height = available_height
        width = available_height * figure_height * ratio / figure_width
    left = available_left + (available_width - width) * 0.5
    bottom = available_bottom + (available_height - height) * 0.5
    ax.set_position((left, bottom, width, height), which="both")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Orbit all ColliderML hits and print a camera view for the Mitsuba renderer."
    )
    parser.add_argument("input", type=Path, help="ColliderML calorimeter .parquet, .npy, or .npz")
    parser.add_argument("--tracker-hits", type=Path, help="Optional tracker-hit file")
    parser.add_argument(
        "--particles",
        type=Path,
        help="Optional ColliderML particles parquet for primary-ancestor truth coloring",
    )
    parser.add_argument("--event-id", type=int, help="Tracker event; inferred when possible")
    parser.add_argument("--preset", choices=tuple(ENDCAP_PRESETS), default="positive")
    parser.add_argument("--azimuth", type=float)
    parser.add_argument(
        "--beam-roll",
        "--roll",
        dest="beam_roll",
        type=float,
        help="Orbit around the point-cloud z/beam axis",
    )
    parser.add_argument("--distance", type=float)
    parser.add_argument("--root-x", type=float, default=0.0)
    parser.add_argument("--root-y", type=float, default=0.0)
    parser.add_argument("--root-z", type=float, default=0.0)
    parser.add_argument(
        "--aspect",
        type=parse_aspect,
        default=ASPECT_PRESETS["16:9"],
        help="Plot viewport ratio as WIDTH:HEIGHT or a decimal (default: 16:9)",
    )
    parser.add_argument("--point-size", type=float, default=4.0)
    parser.add_argument("--tracker-point-size", type=float, default=2.0)
    parser.add_argument(
        "--energy-detectors",
        type=int,
        nargs="*",
        help="Detector IDs initially selected for energy coloring (default: all)",
    )
    parser.add_argument(
        "--truth-roots",
        "--truth-ancestors",
        "--truth-ids",
        dest="truth_ancestors",
        type=int,
        nargs="*",
        help="Primary-root IDs initially selected for branch coloring",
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
        help="Initial tree depth from the primary root (0=root, 1=first generation, etc.)",
    )
    parser.add_argument(
        "--truth-options",
        type=int,
        default=12,
        help="Number of highest-energy primary roots shown in the dropdown",
    )
    parser.add_argument(
        "--show-gray-points",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Initially show unselected gray hits in truth mode (default: enabled)",
    )
    parser.add_argument(
        "--trim-tracker-after-calo",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Remove timed tracker hits later than the event's latest calorimeter hit",
    )
    parser.add_argument("--color-by", choices=("energy", "time", "truth"), default="energy")
    parser.add_argument(
        "--mitsuba-output-dir",
        type=Path,
        help="Directory used by Render Mitsuba (default: TOOL_DIR/mitsuba_preview)",
    )
    parser.add_argument("--mitsuba-height", type=int, default=900)
    parser.add_argument(
        "--mitsuba-soft-floor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the feathered white floor for saved Mitsuba renders",
    )
    parser.add_argument("--no-show", action="store_true", help="Load and print the camera without opening the tool")
    return parser.parse_args()


def direction_from_view(
    azimuth: float,
    elevation: float,
) -> np.ndarray:
    azimuth_radians = np.deg2rad(azimuth)
    elevation_radians = np.deg2rad(elevation)
    return np.asarray(
        (
            np.cos(elevation_radians) * np.cos(azimuth_radians),
            np.cos(elevation_radians) * np.sin(azimuth_radians),
            np.sin(elevation_radians),
        )
    )


def angles_from_direction(direction: np.ndarray) -> tuple[float, float]:
    normalized = direction / np.linalg.norm(direction)
    azimuth = np.rad2deg(np.arctan2(normalized[1], normalized[0]))
    elevation = np.rad2deg(np.arcsin(np.clip(normalized[2], -1.0, 1.0)))
    return float(azimuth), float(elevation)


def project_points(
    xyz: np.ndarray,
    camera_position: np.ndarray,
    camera_target: np.ndarray,
    aspect: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project display coordinates using Mitsuba's perspective-camera convention."""
    forward = camera_target - camera_position
    forward /= np.linalg.norm(forward)
    world_up = np.asarray((0.0, 0.0, 1.0))
    right = np.cross(forward, world_up)
    right_norm = np.linalg.norm(right)
    if right_norm < 1e-10:
        right = np.cross(forward, np.asarray((0.0, 1.0, 0.0)))
        right_norm = np.linalg.norm(right)
    right /= right_norm
    camera_up = np.cross(right, forward)

    relative = xyz - camera_position
    depth = np.einsum("ij,j->i", relative, forward)
    half_vertical = np.tan(np.deg2rad(TUNER_VERTICAL_FOV) * 0.5)
    safe_depth = np.where(np.abs(depth) > 1e-12, depth, 1.0)
    projected = np.column_stack(
        (
            np.einsum("ij,j->i", relative, right)
            / (safe_depth * half_vertical * aspect),
            np.einsum("ij,j->i", relative, camera_up) / (safe_depth * half_vertical),
        )
    )
    visible = (depth >= MITSUBA_NEAR_CLIP) & (depth <= MITSUBA_FAR_CLIP)
    visible &= np.all(np.isfinite(projected), axis=1)
    return projected, depth, visible


def projected_marker_sizes(
    depth: np.ndarray,
    radius: float,
    axes_height_points: float,
    size_scale: float,
) -> np.ndarray:
    half_vertical = np.tan(np.deg2rad(TUNER_VERTICAL_FOV) * 0.5)
    diameter_points = radius * axes_height_points / (depth * half_vertical)
    return np.maximum(diameter_points**2 * size_scale, 0.05)


def view_spec(
    azimuth: float,
    beam_roll: float,
    root: np.ndarray,
    distance: float,
    aspect: float,
) -> str:
    direction = direction_from_view(azimuth, FIXED_CAMERA_ELEVATION)
    view_azimuth, view_elevation = angles_from_direction(direction)
    position = root + direction * distance
    return (
        f"azimuth={azimuth:.1f}, elevation={FIXED_CAMERA_ELEVATION:.1f}, "
        f"beam_roll={beam_roll:.1f}, "
        f"view_azimuth={view_azimuth:.1f}, view_elevation={view_elevation:.1f}, "
        f"distance={distance:.3f}, aspect={aspect:.4f}, vertical_fov={TUNER_VERTICAL_FOV:.2f}, "
        f"root=({root[0]:.4f}, {root[1]:.4f}, {root[2]:.4f}), "
        f"position=({position[0]:.4f}, {position[1]:.4f}, {position[2]:.4f}), "
        f"direction=({direction[0]:.4f}, {direction[1]:.4f}, {direction[2]:.4f})"
    )


def main() -> int:
    args = parse_args()
    plt.rcParams["toolbar"] = "None"
    plt.rcParams["keymap.save"] = []
    preset = ENDCAP_PRESETS[args.preset].copy()
    for key in ("azimuth", "beam_roll", "distance"):
        value = getattr(args, key)
        if value is not None:
            preset[key] = value

    if args.truth_depth is not None and args.truth_depth < 0:
        raise ValueError("--truth-depth must be zero or greater")
    if args.particles is not None:
        base_truth_catalog = load_truth_catalog(
            args.particles, args.event_id, truth_depth=0
        )
        truth_catalogs = {
            depth: truth_catalog_at_depth(base_truth_catalog, depth)
            for depth in range(base_truth_catalog.max_depth + 1)
        }
        initial_truth_depth = (
            min(args.truth_depth, base_truth_catalog.max_depth)
            if args.truth_depth is not None
            else (0 if args.primary_ancestors else base_truth_catalog.max_depth)
        )
    else:
        truth_catalogs = {}
        initial_truth_depth = 0
    truth_clouds = (
        {
            use_primary: filter_finite(
                load_hits(args.input, args.event_id, catalog)
            )
            for use_primary, catalog in truth_catalogs.items()
        }
        if truth_catalogs
        else {}
    )
    cloud = (
        truth_clouds[initial_truth_depth]
        if truth_clouds
        else filter_finite(load_hits(args.input, args.event_id))
    )
    if args.color_by == "truth" and not truth_catalogs:
        raise ValueError("Truth mode requires --particles")
    calo_latest_time = latest_valid_time(cloud.time)
    calo_xyz, detector_scale = normalize_coordinates(cloud.xyz)
    energy_norm, _ = normalized_energy(cloud.energy, len(calo_xyz))
    calo_energy_colors, _ = hit_colors(cloud, calo_xyz, "energy", energy_norm)
    detector_values = (
        tuple(int(value) for value in np.unique(cloud.detector))
        if cloud.detector is not None
        else ()
    )
    initially_selected_detectors = (
        set(detector_values)
        if args.energy_detectors is None
        else set(args.energy_detectors).intersection(detector_values)
    )
    truth_options = (
        truth_ancestor_options(
            truth_clouds[0],
            truth_catalogs[0],
            max(args.truth_options, 1),
        )
        if truth_catalogs
        else []
    )
    truth_option_ids = tuple(option.ancestor_id for option in truth_options)
    truth_option_labels = tuple(
        f"ID {option.ancestor_id} | PDG {option.pdg_id:+d} | "
        f"E {option.assigned_energy:.3g} GeV"
        for option in truth_options
    )
    truth_label_to_id = dict(
        zip(truth_option_labels, truth_option_ids, strict=True)
    )
    initially_selected_truth_roots = set(args.truth_ancestors or ())

    tracker_xyz = np.empty((0, 3), dtype=np.float64)
    tracker_time: np.ndarray | None = None
    tracker_truth_groups: dict[int, np.ndarray | None] = {
        depth: None for depth in truth_catalogs
    }
    tracker_truth_roots: dict[int, np.ndarray | None] = {
        depth: None for depth in truth_catalogs
    }
    tracker_input_count = 0
    tracker_removed_after_calo = 0
    if args.tracker_hits is not None:
        event_id = args.event_id if args.event_id is not None else cloud.event_id
        if truth_catalogs:
            trackers = {
                depth: filter_finite(
                    load_tracker_hits(args.tracker_hits, event_id, catalog)
                )
                for depth, catalog in truth_catalogs.items()
            }
        else:
            trackers = {
                initial_truth_depth: filter_finite(
                    load_tracker_hits(args.tracker_hits, event_id)
                )
            }
        tracker = trackers[initial_truth_depth]
        tracker_input_count = len(tracker.xyz)
        if args.trim_tracker_after_calo:
            for depth, candidate in tuple(trackers.items()):
                trackers[depth], removed = trim_tracker_after_time(
                    candidate, calo_latest_time
                )
                if depth == initial_truth_depth:
                    tracker_removed_after_calo = removed
            tracker = trackers[initial_truth_depth]
        tracker_xyz = display_coordinates(tracker.xyz, detector_scale)
        tracker_time = tracker.time
        for depth, candidate in trackers.items():
            tracker_truth_roots[depth] = candidate.truth_root
            tracker_truth_groups[depth] = candidate.truth_group

    calo_time = (
        np.asarray(cloud.time, dtype=np.float64)
        if cloud.time is not None
        else np.full(len(calo_xyz), np.nan)
    )
    tracker_time_values = (
        np.asarray(tracker_time, dtype=np.float64)
        if tracker_time is not None
        else np.full(len(tracker_xyz), np.nan)
    )
    all_time = np.concatenate((calo_time, tracker_time_values))
    time_norm, time_range = normalized_time(all_time, len(all_time))
    all_time_colors = time_colors(time_norm)
    all_time_colors[~valid_time_mask(all_time, len(all_time))] = TRACKER_COLOR
    calo_time_colors = all_time_colors[: len(calo_xyz)]
    tracker_time_colors = all_time_colors[len(calo_xyz) :]
    tracker_energy_colors = np.tile(TRACKER_COLOR, (len(tracker_xyz), 1))

    all_xyz = np.vstack((calo_xyz, tracker_xyz)) if len(tracker_xyz) else calo_xyz
    lower = np.min(all_xyz, axis=0)
    upper = np.max(all_xyz, axis=0)
    root_limits = np.maximum(np.maximum(np.abs(lower), np.abs(upper)) * 1.5, 0.25)

    figure_height = 8.5
    fig = plt.figure(
        figsize=(figure_height * ASPECT_PRESETS["16:9"], figure_height), facecolor="white"
    )
    ax = fig.add_subplot(111)
    set_plot_aspect(fig, ax, args.aspect)
    ax.set_facecolor("white")
    ax.set_axis_off()
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_aspect("auto")
    viewport_border = Rectangle(
        (0.0, 0.0),
        1.0,
        1.0,
        transform=ax.transAxes,
        fill=False,
        edgecolor="#59636e",
        linewidth=1.4,
        zorder=1000,
        clip_on=False,
    )
    fig.add_artist(viewport_border)

    calo_artist = ax.scatter([], [], s=[], linewidths=0, edgecolors="none")
    tracker_artist = ax.scatter([], [], s=[], linewidths=0, edgecolors="none")
    origin_marker = ax.scatter([], [], marker="+", c="#d62728", s=110, linewidths=2.2)
    origin_label = ax.annotate(
        "detector origin",
        (0.0, 0.0),
        xytext=(6, 4),
        textcoords="offset points",
        color="#a51f1f",
        fontsize=8,
    )
    root = np.asarray((args.root_x, args.root_y, args.root_z), dtype=np.float64)
    root_marker = ax.scatter(
        [0.0], [0.0], marker="o", facecolors="none", edgecolors="#15191e", s=90
    )

    state = {
        "root": root,
        "distance": float(preset["distance"]),
        "aspect": float(args.aspect),
        "color_mode": args.color_by,
        "energy_detectors": initially_selected_detectors,
        "truth_depth": initial_truth_depth,
        "selected_truth_roots": initially_selected_truth_roots,
        "truth_color_cache": {},
        "show_gray_points": args.show_gray_points,
        "name_is_custom": False,
        "updating_name": False,
        "message": "",
        "mouse_rotating": False,
        "syncing": False,
        "mouse_start": None,
    }
    output_name_box: TextBox | None = None
    status = fig.text(
        0.5,
        0.965,
        "",
        ha="center",
        va="center",
        fontsize=9,
        color="#30343b",
        linespacing=1.4,
    )

    slider_color = "#2979a8"
    azimuth_slider = Slider(
        fig.add_axes((0.12, 0.235, 0.30, 0.025)),
        "Azimuth",
        -180.0,
        180.0,
        valinit=preset["azimuth"],
        color=slider_color,
    )
    beam_roll_slider = Slider(
        fig.add_axes((0.12, 0.185, 0.30, 0.025)),
        "Beam roll (point z)",
        -180.0,
        180.0,
        valinit=preset["beam_roll"],
        color=slider_color,
    )
    distance_slider = Slider(
        fig.add_axes((0.56, 0.235, 0.30, 0.025)),
        "Distance",
        0.5,
        8.0,
        valinit=preset["distance"],
        color=slider_color,
    )
    root_x_slider = Slider(
        fig.add_axes((0.12, 0.135, 0.30, 0.025)),
        "Root X",
        -root_limits[0],
        root_limits[0],
        valinit=root[0],
        color=slider_color,
    )
    root_y_slider = Slider(
        fig.add_axes((0.56, 0.135, 0.30, 0.025)),
        "Root Y",
        -root_limits[1],
        root_limits[1],
        valinit=root[1],
        color=slider_color,
    )
    root_z_slider = Slider(
        fig.add_axes((0.12, 0.085, 0.30, 0.025)),
        "Root Z",
        -root_limits[2],
        root_limits[2],
        valinit=root[2],
        color=slider_color,
    )

    def update_projection() -> None:
        calo_alpha = np.ones(len(calo_xyz), dtype=np.float64)
        calo_radii = np.full(len(calo_xyz), DEFAULT_HIT_RADIUS, dtype=np.float64)
        calo_displayed = np.ones(len(calo_xyz), dtype=bool)
        tracker_displayed = np.ones(len(tracker_xyz), dtype=bool)
        if state["color_mode"] == "energy":
            calo_colors = calo_energy_colors.copy()
            if cloud.detector is not None:
                energy_selected = np.isin(
                    np.asarray(cloud.detector), tuple(state["energy_detectors"])
                )
                calo_colors[~energy_selected] = TRACKER_COLOR
                calo_alpha[~energy_selected] = 0.72
                calo_radii[~energy_selected] = DEFAULT_TRACKER_RADIUS
            tracker_colors = tracker_energy_colors
        elif state["color_mode"] == "time":
            calo_colors = calo_time_colors
            tracker_colors = tracker_time_colors
        else:
            selected_truth = ordered_truth_selection()
            active_truth_cloud = truth_clouds[state["truth_depth"]]
            color_cache_key = (state["truth_depth"], tuple(selected_truth))
            truth_group_colors = state["truth_color_cache"].get(color_cache_key)
            if truth_group_colors is None:
                truth_group_colors = hierarchical_truth_group_colors(
                    active_truth_cloud.truth_root,
                    active_truth_cloud.truth_group,
                    active_truth_cloud.truth_leaf,
                    selected_truth,
                    truth_catalogs[state["truth_depth"]],
                    active_truth_cloud.energy,
                )
                state["truth_color_cache"][color_cache_key] = truth_group_colors
            calo_colors, truth_highlighted = highlighted_truth_branch_colors(
                active_truth_cloud.truth_root,
                active_truth_cloud.truth_group,
                len(calo_xyz),
                selected_truth,
                truth_group_colors,
            )
            calo_alpha[~truth_highlighted] = 0.72
            calo_radii[~truth_highlighted] = DEFAULT_TRACKER_RADIUS
            tracker_colors, tracker_highlighted = highlighted_truth_branch_colors(
                tracker_truth_roots[state["truth_depth"]],
                tracker_truth_groups[state["truth_depth"]],
                len(tracker_xyz),
                selected_truth,
                truth_group_colors,
            )
            if not state["show_gray_points"]:
                calo_displayed = truth_highlighted
                tracker_displayed = tracker_highlighted
        direction = direction_from_view(
            azimuth_slider.val,
            FIXED_CAMERA_ELEVATION,
        )
        camera_position = state["root"] + direction * state["distance"]
        axes_height_points = fig.get_size_inches()[1] * 72.0 * ax.get_position().height
        rolled_calo_xyz = rotate_around_beam_axis(calo_xyz, beam_roll_slider.val)
        rolled_tracker_xyz = rotate_around_beam_axis(tracker_xyz, beam_roll_slider.val)

        calo_projected, calo_depth, calo_visible = project_points(
            rolled_calo_xyz,
            camera_position,
            state["root"],
            state["aspect"],
        )
        calo_indices = np.flatnonzero(calo_visible & calo_displayed)
        calo_indices = calo_indices[np.argsort(calo_depth[calo_indices])[::-1]]
        calo_artist.set_offsets(calo_projected[calo_indices])
        calo_artist.set_sizes(
            projected_marker_sizes(
                calo_depth[calo_indices],
                calo_radii[calo_indices],
                axes_height_points,
                args.point_size / 4.0,
            )
        )
        calo_artist.set_facecolors(
            np.column_stack((calo_colors[calo_indices], calo_alpha[calo_indices]))
        )

        tracker_projected, tracker_depth, tracker_visible = project_points(
            rolled_tracker_xyz,
            camera_position,
            state["root"],
            state["aspect"],
        )
        tracker_indices = np.flatnonzero(tracker_visible & tracker_displayed)
        tracker_indices = tracker_indices[np.argsort(tracker_depth[tracker_indices])[::-1]]
        tracker_artist.set_offsets(tracker_projected[tracker_indices])
        tracker_artist.set_sizes(
            projected_marker_sizes(
                tracker_depth[tracker_indices],
                DEFAULT_TRACKER_RADIUS,
                axes_height_points,
                args.tracker_point_size / 2.0,
            )
        )
        tracker_artist.set_facecolors(
            np.column_stack(
                (
                    tracker_colors[tracker_indices],
                    np.full(len(tracker_indices), 0.72),
                )
            )
        )

        guide_xyz = np.vstack((np.zeros(3), state["root"]))
        guide_projected, _, guide_visible = project_points(
            guide_xyz,
            camera_position,
            state["root"],
            state["aspect"],
        )
        origin_marker.set_offsets(guide_projected[[0]])
        origin_marker.set_visible(bool(guide_visible[0]))
        origin_label.xy = tuple(guide_projected[0])
        origin_label.set_visible(bool(guide_visible[0]))
        root_marker.set_offsets(guide_projected[[1]])

    def update_status() -> None:
        direction = direction_from_view(
            azimuth_slider.val,
            FIXED_CAMERA_ELEVATION,
        )
        view_azimuth, view_elevation = angles_from_direction(direction)
        position = state["root"] + direction * state["distance"]
        status_text = (
            f"azimuth={azimuth_slider.val:.1f}, beam roll={beam_roll_slider.val:.1f}, "
            f"distance={state['distance']:.3f}, "
            f"aspect={state['aspect']:.4f}, FOV={TUNER_VERTICAL_FOV:.2f}, "
            f"color={state['color_mode']}\n"
            f"root=({state['root'][0]:.4f}, {state['root'][1]:.4f}, {state['root'][2]:.4f})   "
            f"camera=({position[0]:.4f}, {position[1]:.4f}, {position[2]:.4f})   "
            f"view=({view_azimuth:.1f}, {view_elevation:.1f})"
        )
        if state["color_mode"] == "energy" and detector_values:
            selected_text = ",".join(
                str(value) for value in sorted(state["energy_detectors"])
            ) or "none"
            status_text += f"\nenergy detector IDs={selected_text}"
        if state["color_mode"] == "truth":
            depth = state["truth_depth"]
            max_depth = max(truth_catalogs)
            if depth == 0:
                assignment_text = "root particles"
            elif depth == max_depth:
                assignment_text = "direct particles"
            else:
                assignment_text = f"generation {depth}"
            selected_text = ",".join(
                str(value) for value in ordered_truth_selection()
            ) or "none"
            status_text += (
                f"\n{assignment_text} split for primary roots: {selected_text}; "
                f"gray hits {'shown' if state['show_gray_points'] else 'hidden'}"
            )
        if state["message"]:
            status_text += f"\n{state['message']}"
        status.set_text(status_text)
        refresh_output_name()

    def apply_sliders(_: float | None = None) -> None:
        if state["syncing"]:
            return
        state["distance"] = distance_slider.val
        state["root"] = np.asarray(
            (root_x_slider.val, root_y_slider.val, root_z_slider.val), dtype=np.float64
        )
        update_projection()
        update_status()
        fig.canvas.draw_idle()

    def begin_mouse_rotation(event: object) -> None:
        if getattr(event, "inaxes", None) is not ax or getattr(event, "button", None) != 1:
            return
        direction = direction_from_view(
            azimuth_slider.val,
            FIXED_CAMERA_ELEVATION,
        )
        view_azimuth, _ = angles_from_direction(direction)
        state["mouse_rotating"] = True
        state["mouse_start"] = (
            float(getattr(event, "x", 0.0)),
            view_azimuth,
        )

    def drag_camera(event: object) -> None:
        if not state["mouse_rotating"] or state["mouse_start"] is None:
            return
        if getattr(event, "x", None) is None:
            return
        start_x, start_azimuth = state["mouse_start"]
        viewport = ax.get_window_extent()
        view_azimuth = start_azimuth - 180.0 * (float(event.x) - start_x) / viewport.width
        view_azimuth = (view_azimuth + 180.0) % 360.0 - 180.0
        state["syncing"] = True
        azimuth_slider.set_val(view_azimuth)
        state["syncing"] = False
        apply_sliders()

    def end_mouse_rotation(_: object) -> None:
        state["mouse_rotating"] = False
        state["mouse_start"] = None

    def apply_preset(name: str) -> None:
        values = ENDCAP_PRESETS[name]
        azimuth_slider.set_val(values["azimuth"])
        beam_roll_slider.set_val(values["beam_roll"])
        distance_slider.set_val(values["distance"])
        root_x_slider.set_val(0.0)
        root_y_slider.set_val(0.0)
        root_z_slider.set_val(0.0)

    def apply_aspect(label: str) -> None:
        ratio = ASPECT_PRESETS[label]
        state["aspect"] = ratio
        set_plot_aspect(fig, ax, ratio)
        update_projection()
        update_status()
        fig.canvas.draw_idle()

    def apply_color_mode(mode: str) -> None:
        state["color_mode"] = mode
        for label, button in color_buttons.items():
            button.color = "#b7d8ea" if label == mode else "0.85"
            button.ax.set_facecolor(button.color)
        if energy_check_axes is not None:
            energy_check_axes.set_visible(mode == "energy")
        if truth_selector_button is not None:
            truth_selector_button.ax.set_visible(mode == "truth")
        if truth_depth_slider is not None:
            truth_depth_slider.ax.set_visible(mode == "truth")
        if gray_points_axes is not None:
            gray_points_axes.set_visible(mode == "truth")
        if mode != "truth" and truth_dropdown_axes is not None:
            truth_dropdown_axes.set_visible(False)
        update_projection()
        update_status()
        fig.canvas.draw_idle()

    def toggle_energy_detector(label: str) -> None:
        detector_id = int(label)
        if detector_id in state["energy_detectors"]:
            state["energy_detectors"].remove(detector_id)
        else:
            state["energy_detectors"].add(detector_id)
        update_projection()
        update_status()
        fig.canvas.draw_idle()

    def toggle_gray_points(_: str) -> None:
        state["show_gray_points"] = not state["show_gray_points"]
        update_projection()
        update_status()
        fig.canvas.draw_idle()

    def ordered_truth_selection() -> list[int]:
        selection = state["selected_truth_roots"]
        selected = [
            root_id
            for root_id in truth_option_ids
            if root_id in selection
        ]
        selected.extend(sorted(selection.difference(truth_option_ids)))
        return selected

    def summarized_ids(values: list[int]) -> str:
        if not values:
            return "none"
        if len(values) <= 4:
            return "-".join(str(value) for value in values)
        leading = "-".join(str(value) for value in values[:4])
        return f"{leading}-plus{len(values) - 4}"

    def suggested_output_name() -> str:
        event_name = (
            f"event_{cloud.event_id}"
            if cloud.event_id is not None
            else args.input.stem
        )
        if state["color_mode"] == "energy":
            detector_ids = sorted(state["energy_detectors"])
            detector_text = (
                "all"
                if detector_values and set(detector_ids) == set(detector_values)
                else summarized_ids(detector_ids)
            )
            return f"{event_name}_energy_detectors_{detector_text}"
        if state["color_mode"] == "time":
            return f"{event_name}_time"

        depth = state["truth_depth"]
        depth_text = (
            "root"
            if depth == 0
            else ("direct" if depth == max(truth_catalogs) else f"gen{depth}")
        )
        roots = ordered_truth_selection()
        root_label = "root" if len(roots) == 1 else "roots"
        context = "with_gray" if state["show_gray_points"] else "selected_only"
        return (
            f"{event_name}_truth_{root_label}_{summarized_ids(roots)}_"
            f"{depth_text}_{context}"
        )

    def refresh_output_name() -> None:
        if output_name_box is None or state["name_is_custom"]:
            return
        suggestion = suggested_output_name()
        if output_name_box.text == suggestion:
            return
        state["updating_name"] = True
        output_name_box.set_val(suggestion)
        state["updating_name"] = False

    def update_truth_selector_label() -> None:
        if truth_selector_button is not None:
            truth_selector_button.label.set_text(
                f"Primary roots ({len(ordered_truth_selection())})"
            )
        if truth_depth_slider is not None:
            depth = state["truth_depth"]
            label = "Root" if depth == 0 else (
                "Direct" if depth == max(truth_catalogs) else f"Gen {depth}"
            )
            truth_depth_slider.valtext.set_text(label)

    def rebuild_truth_dropdown() -> None:
        nonlocal truth_ancestor_checks
        if truth_dropdown_axes is None:
            return
        was_visible = truth_dropdown_axes.get_visible()
        if truth_ancestor_checks is not None:
            truth_ancestor_checks.disconnect_events()
        truth_dropdown_axes.clear()
        selection = state["selected_truth_roots"]
        truth_dropdown_axes.set_title(
            "Primary ancestors by assigned calo energy", fontsize=8, pad=4
        )
        truth_ancestor_checks = CheckButtons(
            truth_dropdown_axes,
            truth_option_labels,
            tuple(root_id in selection for root_id in truth_option_ids),
        )
        for label in truth_ancestor_checks.labels:
            label.set_fontsize(7)
        truth_ancestor_checks.on_clicked(toggle_truth_ancestor)
        truth_dropdown_axes.set_visible(was_visible)

    def toggle_truth_dropdown(_: object = None) -> None:
        if truth_dropdown_axes is None:
            return
        truth_dropdown_axes.set_visible(not truth_dropdown_axes.get_visible())
        fig.canvas.draw_idle()

    def toggle_truth_ancestor(label: str) -> None:
        root_id = truth_label_to_id[label]
        selection = state["selected_truth_roots"]
        if root_id in selection:
            selection.remove(root_id)
        else:
            selection.add(root_id)
        update_truth_selector_label()
        update_projection()
        update_status()
        fig.canvas.draw_idle()

    def set_truth_depth(value: float) -> None:
        state["truth_depth"] = int(round(value))
        update_truth_selector_label()
        update_projection()
        update_status()
        fig.canvas.draw_idle()

    def print_view(_: object = None) -> None:
        specification = view_spec(
            azimuth_slider.val,
            beam_roll_slider.val,
            state["root"],
            state["distance"],
            state["aspect"],
        )
        if state["color_mode"] == "energy" and detector_values:
            selected_text = ",".join(
                str(value) for value in sorted(state["energy_detectors"])
            ) or "none"
            specification += f", energy_detectors=({selected_text})"
        if state["color_mode"] == "truth":
            selected_text = ",".join(str(value) for value in ordered_truth_selection()) or "none"
            specification += f", truth_depth={state['truth_depth']}"
            specification += f", truth_roots=({selected_text})"
            specification += (
                f", show_gray_points={str(state['show_gray_points']).lower()}"
            )
        print("CAMERA_VIEW " + specification, flush=True)

    default_output_name = suggested_output_name()
    output_name_box = TextBox(
        fig.add_axes((0.405, 0.012, 0.17, 0.035)),
        "Name",
        initial=default_output_name,
    )
    output_name_box.text_disp.set_fontsize(7)

    def customize_output_name(value: str) -> None:
        if state["updating_name"]:
            return
        state["name_is_custom"] = bool(value.strip())
        if not state["name_is_custom"]:
            refresh_output_name()

    output_name_box.on_text_change(customize_output_name)

    def render_mitsuba(spp: int, _: object = None) -> None:
        raw_name = Path(output_name_box.text.strip()).stem
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("._")
        if not safe_name:
            safe_name = suggested_output_name()
        output_dir = (
            args.mitsuba_output_dir.expanduser()
            if args.mitsuba_output_dir is not None
            else Path(__file__).resolve().parent / "mitsuba_preview"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{safe_name}_spp{spp}.png"

        direction = direction_from_view(
            azimuth_slider.val,
            FIXED_CAMERA_ELEVATION,
        )
        camera_position = state["root"] + direction * state["distance"]
        height = max(2, int(args.mitsuba_height))
        width = max(2, int(round(height * state["aspect"])))
        width += width % 2
        height += height % 2

        renderer = Path(__file__).with_name("render_colliderml_event.py").resolve()
        command = [
            sys.executable,
            str(renderer),
            str(args.input.expanduser().resolve()),
            "--output",
            str(output_path),
            "--camera",
            "custom",
            "--camera-position",
            *(f"{value:.9g}" for value in camera_position),
            "--camera-target",
            *(f"{value:.9g}" for value in state["root"]),
            "--camera-fov",
            f"{TUNER_VERTICAL_FOV:.9g}",
            "--beam-roll",
            f"{beam_roll_slider.val:.9g}",
            "--color-by",
            state["color_mode"],
            "--width",
            str(width),
            "--height",
            str(height),
            "--fixed-aspect",
            "--spp",
            str(spp),
            "--background",
            "white",
            "--ground-shadow",
        ]
        if args.tracker_hits is not None:
            command.extend(("--tracker-hits", str(args.tracker_hits.expanduser().resolve())))
        if args.particles is not None:
            command.extend(("--particles", str(args.particles.expanduser().resolve())))
            command.extend(("--truth-depth", str(state["truth_depth"])))
        if state["color_mode"] == "energy" and detector_values:
            command.append("--energy-detectors")
            command.extend(str(value) for value in sorted(state["energy_detectors"]))
        if state["color_mode"] == "truth":
            command.append("--truth-roots")
            command.extend(str(value) for value in ordered_truth_selection())
            if not state["show_gray_points"]:
                command.append("--no-show-gray-points")
        if not args.trim_tracker_after_calo:
            command.append("--no-trim-tracker-after-calo")
        if args.event_id is not None:
            command.extend(("--event-id", str(args.event_id)))
        if args.mitsuba_soft_floor:
            command.append("--soft-floor-transition")

        state["message"] = f"Rendering {output_path.name} at {spp} spp..."
        update_status()
        fig.canvas.draw_idle()
        fig.canvas.flush_events()
        print("MITSUBA_COMMAND " + " ".join(command), flush=True)
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.stdout:
            print(result.stdout, end="")
        if result.stderr:
            print(result.stderr, end="", file=sys.stderr)
        if result.returncode == 0:
            state["message"] = f"Rendered Mitsuba: {output_path}"
            print(f"MITSUBA_RENDERED {output_path}", flush=True)
        else:
            state["message"] = f"Mitsuba failed (exit {result.returncode}); see terminal"
        update_status()
        fig.canvas.draw_idle()

    positive_button = Button(fig.add_axes((0.12, 0.012, 0.11, 0.035)), "+ endcap")
    negative_button = Button(fig.add_axes((0.245, 0.012, 0.11, 0.035)), "- endcap")
    low_button = Button(fig.add_axes((0.59, 0.012, 0.10, 0.035)), "Low 64 spp")
    high_button = Button(fig.add_axes((0.70, 0.012, 0.10, 0.035)), "High 256 spp")
    print_button = Button(fig.add_axes((0.82, 0.012, 0.10, 0.035)), "Print view")
    color_modes = ("energy", "time", "truth") if truth_catalogs else ("energy", "time")
    color_buttons = {
        mode: Button(
            fig.add_axes((0.425 + index * 0.06, 0.082, 0.055, 0.035)),
            mode.title(),
            color="#b7d8ea" if mode == state["color_mode"] else "0.85",
        )
        for index, mode in enumerate(color_modes)
    }
    aspect_buttons = {
        label: Button(fig.add_axes((0.61 + index * 0.055, 0.082, 0.05, 0.035)), label)
        for index, label in enumerate(ASPECT_PRESETS)
    }
    energy_detector_checks = None
    energy_check_axes = None
    if detector_values:
        energy_check_axes = fig.add_axes((0.89, 0.075, 0.085, 0.19), facecolor="#f7f7f7")
        energy_check_axes.set_title("Energy IDs", fontsize=8, pad=3)
        energy_detector_checks = CheckButtons(
            energy_check_axes,
            tuple(str(value) for value in detector_values),
            tuple(value in state["energy_detectors"] for value in detector_values),
        )
        for label in energy_detector_checks.labels:
            label.set_fontsize(8)
        energy_detector_checks.on_clicked(toggle_energy_detector)
        energy_check_axes.set_visible(state["color_mode"] == "energy")

    truth_selector_button = None
    truth_depth_slider = None
    truth_dropdown_axes = None
    truth_ancestor_checks = None
    gray_points_axes = None
    gray_points_check = None
    if truth_catalogs:
        gray_points_axes = fig.add_axes((0.43, 0.262, 0.13, 0.03), facecolor="#f7f7f7")
        gray_points_check = CheckButtons(
            gray_points_axes,
            ("Show gray hits",),
            (state["show_gray_points"],),
        )
        gray_points_check.labels[0].set_fontsize(8)
        gray_points_check.on_clicked(toggle_gray_points)
        gray_points_axes.set_visible(state["color_mode"] == "truth")

        truth_depth_slider = Slider(
            fig.add_axes((0.62, 0.267, 0.12, 0.028)),
            "Tree depth",
            0,
            max(truth_catalogs),
            valinit=state["truth_depth"],
            valstep=1,
            dragging=False,
            color=slider_color,
        )
        truth_depth_slider.label.set_fontsize(7)
        truth_depth_slider.valtext.set_fontsize(7)
        truth_depth_slider.on_changed(set_truth_depth)
        truth_depth_slider.ax.set_visible(state["color_mode"] == "truth")

        truth_selector_button = Button(
            fig.add_axes((0.80, 0.267, 0.175, 0.028)),
            "",
            color="0.9",
        )
        truth_selector_button.on_clicked(toggle_truth_dropdown)
        truth_selector_button.ax.set_visible(state["color_mode"] == "truth")

        truth_dropdown_axes = fig.add_axes((0.68, 0.46, 0.295, 0.42), facecolor="#f7f7f7")
        truth_dropdown_axes.set_visible(False)
        rebuild_truth_dropdown()
        update_truth_selector_label()
    positive_button.on_clicked(lambda _: apply_preset("positive"))
    negative_button.on_clicked(lambda _: apply_preset("negative"))
    low_button.on_clicked(lambda event: render_mitsuba(64, event))
    high_button.on_clicked(lambda event: render_mitsuba(256, event))
    print_button.on_clicked(print_view)
    for mode, button in color_buttons.items():
        button.on_clicked(lambda _, selected=mode: apply_color_mode(selected))
    for label, button in aspect_buttons.items():
        button.on_clicked(lambda _, selected=label: apply_aspect(selected))

    for slider in (
        azimuth_slider,
        beam_roll_slider,
        distance_slider,
        root_x_slider,
        root_y_slider,
        root_z_slider,
    ):
        slider.on_changed(apply_sliders)
    fig.canvas.mpl_connect("button_press_event", begin_mouse_rotation)
    fig.canvas.mpl_connect("motion_notify_event", drag_camera)
    fig.canvas.mpl_connect("button_release_event", end_mouse_rotation)

    def handle_key(event: object) -> None:
        key = getattr(event, "key", None)
        if key == "p":
            print_view()
        elif key == "s":
            render_mitsuba(64)
        elif key in {"ctrl+s", "cmd+s"}:
            render_mitsuba(256)

    fig.canvas.mpl_connect("key_press_event", handle_key)

    update_projection()
    update_status()
    print(f"Calorimeter hits: {len(calo_xyz)}")
    if args.tracker_hits is not None:
        print(f"Tracker hits: {len(tracker_xyz)} of {tracker_input_count}")
        if args.trim_tracker_after_calo and calo_latest_time is not None:
            print(f"Tracker time cutoff (latest calo hit): {calo_latest_time:.6g}")
            print(f"Tracker hits removed after cutoff: {tracker_removed_after_calo}")
        elif args.trim_tracker_after_calo:
            print("Tracker time cutoff: unavailable; calorimeter input has no valid timing")
    print(f"Color mode: {state['color_mode']}")
    if state["color_mode"] == "time" and time_range is not None:
        print(f"Time range (1%-99%, log-scaled): {time_range[0]:.4g} to {time_range[1]:.4g}")
    print_view()

    if not args.no_show:
        plt.show()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
