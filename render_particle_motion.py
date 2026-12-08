#!/usr/bin/env python3
"""Animate branching truth particles through recorded production vertices.

Interpolation is a visual approximation through detector samples, not a fitted
trajectory. Calorimeter positions are cell centers. No paths or trails persist.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import xml.etree.ElementTree as ET

import numpy as np
import polars as pl
import render_colliderml_event as r


def read_event(path, event_id):
    rows = pl.scan_parquet(path).filter(pl.col('event_id') == event_id).collect()
    if rows.height != 1:
        raise ValueError(f'Expected one row for event {event_id} in {path}')
    return rows.row(0, named=True)


def collapse_samples(samples):
    """Energy-weighted centroid for simultaneous deposits of the same particle."""
    a = np.asarray(sorted(samples), dtype=float)
    times, starts = np.unique(a[:, 0], return_index=True)
    xyz = []
    for group in np.split(a, starts[1:]):
        weights = np.maximum(group[:, 4], 0.)
        xyz.append(np.average(group[:, 1:4], axis=0,
                              weights=weights if weights.sum() else None))
    return times, np.asarray(xyz)


def sample_motion(times, xyz, now, step):
    # Very short tracks are shown once, in the frame containing their lifetime.
    if now < times[0] or now >= times[-1] + step:
        return None
    return np.array([np.interp(min(now, times[-1]), times, xyz[:, j]) for j in range(3)])


LIGHT_SPEED_MM_NS = 299.792458


def causal_path(birth, observations, child_vertices):
    """Honor reachable production vertices and reject unphysical interpolation.

    Every accepted segment obeys the light-speed bound (1 micron numerical
    tolerance). Hit positions are approximate, so rejection is conservative.
    """
    def reachable(a, b):
        dt = b[0] - a[0]
        return dt >= 0 and np.linalg.norm(b[1] - a[1]) <= LIGHT_SPEED_MM_NS * dt + 1e-3

    anchors = [birth]
    connected = []
    disconnected = []
    for child, t, xyz in sorted(child_vertices, key=lambda row: (row[1], row[0])):
        candidate = (t, np.asarray(xyz))
        if reachable(anchors[-1], candidate):
            anchors.append(candidate)
            connected.append(child)
        else:
            disconnected.append(child)
    points = [birth]
    used = 0
    obs = sorted(observations, key=lambda row: row[0])
    for anchor in anchors[1:]:
        for candidate in obs:
            if points[-1][0] < candidate[0] < anchor[0]:
                if reachable(points[-1], candidate) and reachable(candidate, anchor):
                    points.append(candidate)
                    used += 1
        # A child begins exactly where the parent's marker passes.
        if anchor[0] > points[-1][0]:
            points.append(anchor)
    for candidate in obs:
        if candidate[0] > points[-1][0] and reachable(points[-1], candidate):
            points.append(candidate)
            used += 1
    terminal_split = bool(connected) and points[-1][0] == anchors[-1][0]
    return (np.asarray([v[0] for v in points]), np.asarray([v[1] for v in points]),
            connected, disconnected, len(obs)-used, terminal_split)


def build_branch_tracks(calo, tracker, particles):
    groups = defaultdict(list)
    positions = []
    for x,y,z,ids,ts,es in zip(calo['x'],calo['y'],calo['z'],calo['contrib_particle_ids'],
                              calo['contrib_times'],calo['contrib_energies'],strict=True):
        positions.append((x,y,z))
        for pid,t,e in zip(ids,ts,es,strict=True):
            if pid is not None and np.isfinite([t,x,y,z,e]).all() and t >= 0:
                groups[int(pid)].append((t,x,y,z,e))
    end_time = max(v[0] for rows in groups.values() for v in rows)
    for pid,t,x,y,z in zip(tracker['particle_id'],tracker['time'],tracker['true_x'],
                           tracker['true_y'],tracker['true_z'],strict=True):
        if pid is not None and np.isfinite([t,x,y,z]).all() and 0 <= t <= end_time:
            groups[int(pid)].append((t,x,y,z,1.))
            positions.append((x,y,z))
    vertices = {}
    parents = {}
    for pid,parent,t,x,y,z in zip(particles['particle_id'],particles['parent_id'],
                                 particles['time'],particles['vx'],particles['vy'],particles['vz'],strict=True):
        if np.isfinite([t,x,y,z]).all() and 0 <= t <= end_time:
            vertices[int(pid)] = (float(t), np.array([x,y,z]))
            parents[int(pid)] = int(parent) if parent is not None else -1
    needed = set()
    for pid in groups:
        current = pid
        seen = set()
        while current in vertices and current not in seen:
            needed.add(current)
            seen.add(current)
            current = parents.get(current,-1)
    children = defaultdict(list)
    for pid in needed:
        parent = parents.get(pid,-1)
        if parent in needed:
            t,xyz = vertices[pid]
            children[parent].append((pid,t,xyz))
    tracks=[]; terminal=set(); stats={'connected_child_births':0,'unreachable_child_births':0,
                                      'rejected_hit_samples':0,'missing_particle_records':len(set(groups)-needed)}
    for pid in sorted(needed):
        observations=[]
        if pid in groups:
            ts, xyz = collapse_samples(groups[pid])
            observations = list(zip(ts,xyz))
        ts,xyz,connected,disconnected,rejected,split = causal_path(vertices[pid],observations,children[pid])
        stats['connected_child_births'] += len(connected)
        stats['unreachable_child_births'] += len(disconnected)
        stats['rejected_hit_samples'] += rejected
        if split:
            terminal.add(pid)
        tracks.append((pid,ts,xyz))
        positions.extend(xyz.tolist())
    return tracks, terminal, stats, np.asarray(positions), end_time


def particle_energy_palette(particles, limits=None):
    """Use stored particle energy, not an invented time-dependent energy loss."""
    energy = np.asarray(particles['energy'],dtype=float)
    valid = np.isfinite(energy) & (energy > 0)
    if not np.any(valid):
        raise ValueError('Particle table has no positive finite energies')
    if limits is None:
        limits = tuple(np.exp(np.quantile(np.log(energy[valid]),(0.05,0.995))))
    low,high = map(float,limits)
    if not (np.isfinite([low,high]).all() and 0 < low < high):
        raise ValueError('Energy limits must be finite, positive, and increasing')
    colors = np.tile(r.TRACKER_COLOR,(len(energy),1))
    norm = np.clip((np.log(energy[valid])-np.log(low))/(np.log(high)-np.log(low)),0,1)
    colors[valid] = r.energy_colors(norm)
    return dict(zip(map(int,particles['particle_id']),colors)),(low,high)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calo', type=Path, required=True)
    p.add_argument('--tracker', type=Path, required=True)
    p.add_argument('--particles', type=Path, required=True)
    p.add_argument('--event-id', type=int, default=15)
    p.add_argument('--reference-scene', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frames', type=int, default=120)
    p.add_argument('--fps', type=int, default=24)
    p.add_argument('--spp', type=int, default=32)
    p.add_argument('--width',type=int,default=960)
    p.add_argument('--height',type=int,default=540)
    p.add_argument('--color-by',choices=('time','energy'),default='time')
    p.add_argument('--energy-range',type=float,nargs=2,metavar=('MIN_GEV','MAX_GEV'))
    args = p.parse_args()
    if args.frames < 2 or min(args.fps,args.spp,args.width,args.height) <= 0:
        p.error('--frames must be at least 2; fps, spp, width and height must be positive')
    calo = read_event(args.calo, args.event_id)
    tracker = read_event(args.tracker, args.event_id)
    particles = read_event(args.particles, args.event_id)
    tracks, terminal_splits, branch_stats, all_positions, end_time = build_branch_tracks(calo, tracker, particles)
    print(f"Branch reconstruction: {branch_stats}",flush=True)
    scale = float(np.max(np.abs(np.asarray([calo['x'],calo['y'],calo['z']]))))
    start_time = min(t[0] for _,t,_ in tracks)
    steps = np.linspace(start_time, end_time, args.frames)
    dt = steps[1]-steps[0]
    bounds = r.display_coordinates(np.asarray(all_positions), scale)
    ref = ET.parse(args.reference_scene).getroot()
    look = ref.find('sensor/transform/lookat')
    origin = np.fromstring(look.get('origin'), sep=',')
    target = np.fromstring(look.get('target'), sep=',')
    fov = float(ref.find("sensor/float[@name='fov']").get('value'))
    frame_dir = args.output.with_name(args.output.stem+'_frames')
    frame_dir.mkdir(parents=True, exist_ok=True)
    energy_palette = {}; energy_range = None
    if args.color_by == 'energy':
        energy_palette, energy_range = particle_energy_palette(particles,args.energy_range)
    counts = []
    for i, now in enumerate(steps):
        active = [(pid,position) for pid,times,points in tracks
                  if not (pid in terminal_splits and now >= times[-1])
                  if (position := sample_motion(times,points,now,dt)) is not None]
        positions = [position for _,position in active]
        xyz = r.display_coordinates(np.asarray(positions).reshape(-1,3),scale)
        if args.color_by == 'energy':
            colors = np.asarray([energy_palette.get(pid,r.TRACKER_COLOR)
                                 for pid,_ in active]).reshape(-1,3)
        else:
            norm = np.log1p(now)/np.log1p(end_time)
            colors = np.tile(r.time_colors(np.array([norm]))[0],(len(xyz),1))
        png = frame_dir/f'frame_{i:04d}.png'
        xml = png.with_suffix('.xml')
        xml.write_text(r.make_scene_xml(xyz, colors, np.full(len(xyz),0.004),
                       np.ones(len(xyz)), args.width, args.height, args.spp, ('custom',), 1., 'white',
                       24, False, True, target, origin, target, fov, scene_bounds=bounds))
        r.render_views(xml,png,('custom',),0.,'white',None,False,True,True,
                       allow_empty=len(xyz)==0)
        counts.append(len(xyz))
        print(f'Frame {i+1}/{args.frames}: {now:.3f} ns; {len(xyz)} moving particles',flush=True)
    r.encode_video(frame_dir/'frame_%04d.png',args.frames,args.output,args.fps)
    args.output.with_suffix('.json').write_text(json.dumps({
        'event_id':args.event_id,'particles':len(tracks),'time_ns':[start_time,end_time],
        'color_by':args.color_by,'energy_range_GeV':energy_range,
        'energy_semantics':'stored particle energy; fixed per particle, not instantaneous energy loss',
        'spp':args.spp,'width':args.width,'height':args.height,'fps':args.fps,
        'active_markers':counts,'tracker_coordinates':'true_x,true_y,true_z',
        'calorimeter':'per-contribution particle ID and time, cell-center position',
        'motion':'causality-filtered interpolation through parent-child production vertices; no trails',
        'branch_statistics':branch_stats,
        'branch_semantics':'production relationships, not process-labeled decays; unreachable births remain independent',
        'late_tracker_samples':'excluded after latest calorimeter contribution time'},indent=2))
    print(args.output.resolve(),flush=True)


if __name__ == '__main__':
    main()
