#!/usr/bin/env python3
"""Render smooth truth-group calorimeter envelopes in physical XY with Mitsuba."""
import argparse
import json
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree, ConvexHull
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from PIL import Image, ImageDraw
from skimage.measure import marching_cubes
import render_colliderml_event as r


def blob_mesh(points, spacing=0.001, radius=0.004, partition=True):
    """Union of smoothed occupied voxels; disconnected deposits remain separate.

    Equal hit weights describe spatial support rather than deposited energy.
    The level is 20% of an isolated Gaussian voxel's peak.
    """
    if spacing <= 0 or radius < spacing or not np.isfinite([spacing, radius]).all():
        raise ValueError('Require finite radius >= spacing > 0')
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Expected nonempty finite Nx3 points')
    sigma = radius / spacing / np.sqrt(2 * np.log(5))
    pad = int(np.ceil(4 * sigma)) + 2
    if partition and len(points) > 1:
        pairs = cKDTree(points).query_pairs(2 * pad * spacing, p=np.inf, output_type='ndarray')
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:,0], pairs[:,1])), shape=(len(points),len(points)))
        count, labels = connected_components(graph, directed=False)
        if count > 1:
            meshes = [blob_mesh(points[labels == i], spacing, radius, False) for i in range(count)]
            offsets = np.cumsum([0] + [len(v) for v, _ in meshes[:-1]])
            return np.vstack([v for v, _ in meshes]), np.vstack([f+offset for (_,f),offset in zip(meshes,offsets)])
    origin = points.min(axis=0) - pad * spacing
    indices = np.rint((points - origin) / spacing).astype(int)
    shape = indices.max(axis=0) + pad + 1
    if np.prod(shape, dtype=np.int64) > 80_000_000:
        raise ValueError('Grid exceeds 80 million voxels; increase --spacing')
    grid = np.zeros(shape, dtype=np.float32)
    grid[tuple(indices.T)] = 1
    density = gaussian_filter(grid, sigma, mode='constant')
    level = 0.2 / (np.sqrt(2 * np.pi) * sigma)**3
    vertices, faces, _, _ = marching_cubes(density, level, spacing=(spacing,)*3,
                                           gradient_direction='ascent')
    return vertices + origin, faces


def load_unit_groups(calo_path, particles_path, event_id, catalog, cloud, pipeline_path, return_contributions=False):
    """Use TICL's boundary_highest_deposited_v1 on full-event contributions."""
    sys.path.insert(0,str(pipeline_path.resolve()))
    from ticl_from_colliderml.data.primary_sampling import boundary_unit_lookup, collapse_boundary_units
    from colliderml.polars.flatten import explode_particles, explode_calo_cells_and_contribs
    import polars as pl
    particles = explode_particles(pl.scan_parquet(particles_path).filter(pl.col('event_id') == event_id))
    cells, contribs = explode_calo_cells_and_contribs(pl.scan_parquet(calo_path).filter(pl.col('event_id') == event_id))
    # No detector selections or energy cuts before deriving deposited owners.
    primary = {(event_id,pid):path[0] for pid,path in catalog.particle_paths.items()}
    boundary, roots = boundary_unit_lookup(particles,primary,3200.,1250.)
    lookup, roots = collapse_boundary_units(particles,contribs,boundary,roots)
    finite = np.isfinite(cells[['x','y','z']].to_numpy()).all(axis=1)
    finite_cells = cells.loc[finite]
    np.testing.assert_allclose(finite_cells[['x','y','z']].to_numpy(),cloud.xyz)
    index = {int(cell):i for i,cell in enumerate(finite_cells.cell_index)}
    aggregated = {}
    before = np.zeros(len(cloud.xyz))
    for row in contribs.itertuples(index=False):
        if not np.isfinite(row.energy) or row.energy <= 0 or int(row.cell_index) not in index:
            continue
        if not np.isfinite(row.particle_id):
            raise ValueError('Positive contribution has no particle ID')
        key = (event_id,int(row.particle_id))
        if key not in lookup:
            raise ValueError(f'Contribution has no unit owner: {key}')
        unit = lookup[key]
        hit = index[int(row.cell_index)]
        before[hit] += row.energy
        members = aggregated.setdefault(unit,{})
        members[hit] = members.get(hit,0.)+row.energy
    after = np.zeros_like(before)
    for members in aggregated.values():
        for hit,energy in members.items():
            after[hit] += energy
    np.testing.assert_allclose(after,before,rtol=1e-12,atol=1e-12)
    units = set(aggregated)
    for unit in units:
        if any(ancestor in units for ancestor in catalog.particle_paths[unit][:-1]):
            raise ValueError('Nested final units remain')
    groups = sorted(units,key=lambda unit:-sum(aggregated[unit].values()))
    indices = {unit:np.array(sorted(aggregated[unit]),dtype=int) for unit in groups}
    energies = np.array([sum(aggregated[unit].values()) for unit in groups])
    audit = dict(truth_convention='boundary_highest_deposited_v1',boundary_z_mm=3200.,boundary_r_mm=1250.,
                 candidate_scope='full_source_calorimeter_positive_contributions',units=len(units),
                 represented_contribution_energy_GeV=float(before.sum()),
                 max_per_hit_conservation_error_GeV=float(np.max(np.abs(after-before))),
                 nested_final_units=0,unassigned_hits=int(np.count_nonzero(before == 0)))
    if return_contributions:
        return groups,indices,energies,audit,aggregated
    return groups,indices,energies,audit


def central_truth_hits(points, fraction=.8):
    """Trim by robust ellipsoidal distance, keeping ceil(fraction*N) hits.

    Median initialization and repeated trimmed covariance fits preserve elongated
    showers while rejecting distant hits. Selection is by hit count, not energy.
    """
    points = np.asarray(points, dtype=float)
    if not 0 < fraction <= 1:
        raise ValueError('Retained fraction must be in (0,1]')
    count = max(1,int(np.ceil(fraction*len(points))))
    center = np.median(points,axis=0)
    scale = np.maximum(np.median(np.abs(points-center),axis=0),r.DEFAULT_HIT_RADIUS)
    distances = np.sum(((points-center)/scale)**2,axis=1)
    keep = np.argsort(distances,kind='stable')[:count]
    for _ in range(8):
        central = points[keep]
        center = central.mean(axis=0)
        delta = central-center
        covariance = delta.T @ delta/max(1,len(central)-1) + np.eye(3)*r.DEFAULT_HIT_RADIUS**2
        distances = np.einsum('ij,jk,ik->i',points-center,np.linalg.inv(covariance),points-center)
        updated = np.argsort(distances,kind='stable')[:count]
        if np.array_equal(np.sort(updated),np.sort(keep)):
            break
        keep = updated
    return np.sort(keep)


def cluster_envelope(points, link_distance=.04, padding=r.DEFAULT_HIT_RADIUS):
    """Smoothed local convex envelopes, bounded by the hit-sphere footprint."""
    points = np.asarray(points, dtype=float)
    if np.isinf(link_distance):
        count, labels = 1, np.zeros(len(points), dtype=int)
    else:
        pairs = cKDTree(points).query_pairs(link_distance, output_type='ndarray')
        graph = coo_matrix((np.ones(len(pairs)), (pairs[:,0], pairs[:,1])), shape=(len(points),len(points)))
        count, labels = connected_components(graph, directed=False)
    meshes = []
    for group in range(count):
        local = points[labels == group]
        # Padding handles single hits and coplanar / collinear deposits too.
        support = (local[:,None,:] + np.vstack((np.eye(3), -np.eye(3)))[None,:,:]*padding).reshape(-1,3)
        hull = ConvexHull(support)
        used, inverse = np.unique(hull.simplices, return_inverse=True)
        vertices = support[used]
        faces = inverse.reshape(-1,3)
        normals = np.cross(vertices[faces[:,1]]-vertices[faces[:,0]], vertices[faces[:,2]]-vertices[faces[:,0]])
        flip = np.einsum('ij,ij->i', normals, hull.equations[:,:3]) < 0
        faces[flip] = faces[flip][:, [0,2,1]]
        for _ in range(3):
            edges = np.sort(np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]])),axis=1)
            unique, indices = np.unique(edges, axis=0, return_inverse=True)
            a,b,c = faces.T
            ab,bc,ca = (indices+len(vertices)).reshape(3,-1)
            vertices = np.vstack((vertices, vertices[unique].mean(axis=1)))
            faces = np.vstack((np.column_stack((a,ab,ca)),np.column_stack((ab,b,bc)),
                               np.column_stack((ca,bc,c)),np.column_stack((ab,bc,ca))))
        edges = np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
        edges = np.unique(np.sort(edges,axis=1),axis=0)
        edges = np.vstack((edges,edges[:,::-1]))
        adjacency = coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(vertices),len(vertices))).tocsr()
        degree = np.asarray(adjacency.sum(axis=1))
        for _ in range(100):
            for factor in (.45,-.47):
                vertices += factor*(adjacency @ vertices / degree - vertices)
        # Keep the envelope within the padded component's original bounds.
        vertices = np.clip(vertices, support.min(axis=0), support.max(axis=0))
        meshes.append((vertices,faces))
    offsets = np.cumsum([0]+[len(v) for v,_ in meshes[:-1]])
    return np.vstack([v for v,_ in meshes]), np.vstack([f+offset for (_,f),offset in zip(meshes,offsets)])


def shared_energy_colors(hit_energy, group_energy, reference):
    values = np.concatenate((hit_energy,group_energy))
    positive = values[np.isfinite(values) & (values > 0)]
    if not len(positive):
        raise ValueError('No positive energies')
    low,high = float(positive.min()),float(positive.max())
    def colors(energy):
        norm = (np.clip(np.log(np.maximum(energy,low)/low)/np.log(high/low),0,1)
                if high > low else np.full(len(energy),.5))
        return r.energy_colors(norm)
    return colors(hit_energy),colors(group_energy),(low,high)


def write_ply(path, vertices, faces):
    with path.open('w') as f:
        f.write(f'ply\nformat ascii 1.0\nelement vertex {len(vertices)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
        np.savetxt(f, vertices, fmt='%.7f')
        np.savetxt(f, np.column_stack((np.full(len(faces), 3), faces)), fmt='%d')


def scene_xml(xyz, colors, size, spp, extent, show_hits, centre=(0., 0.)):
    root = ET.fromstring(r.make_scene_xml(xyz, colors, np.full(len(xyz), r.DEFAULT_HIT_RADIUS),
        np.ones(len(xyz)), size, size, spp, ('custom',), 1., 'white', 24, False,
        True, np.zeros(3), np.array([3.,0,0]), np.zeros(3), 60.))
    sensor = root.find('sensor'); sensor.set('type', 'orthographic')
    for node in list(sensor):
        if node.get('name') in ('fov', 'fovAxis'):
            sensor.remove(node)
    transform = sensor.find('transform'); transform.clear(); transform.set('name', 'toWorld')
    ET.SubElement(transform, 'scale', x=str(extent), y=str(extent), z='1')
    # Match the existing hit XY camera and lighting.
    cy, cz = centre
    ET.SubElement(transform, 'lookat', origin=f'3,{cy},{cz}', target=f'0,{cy},{cz}', up='0,0,1')
    for node in list(root):
        if node.tag == 'emitter' or (node.tag == 'shape' and
            (not show_hits or node.get('type') == 'rectangle')):
            root.remove(node)
    for origin, power, width in [('3,2.5,3', '2.5', '3'), ('3,-2,-0.5', '.7', '4')]:
        light = ET.SubElement(root, 'shape', type='rectangle')
        tr = ET.SubElement(light, 'transform', name='toWorld')
        ET.SubElement(tr, 'scale', x=width, y=width, z='1')
        ET.SubElement(tr, 'lookat', origin=origin, target='0,0,0', up='0,0,1')
        emitter = ET.SubElement(light, 'emitter', type='area')
        ET.SubElement(emitter, 'rgb', name='radiance', value=','.join([power]*3))
    return root


def load_external_groups(path):
    """Hits and colour groups from an npz (``xyz``, ``energy``, ``group``, ``n_colors``), e.g. reconstructed showers.

    ``group`` is a colour index per hit (-1 grey). Files that share ``n_colors`` share one palette, so the same
    index has the same colour in every render (truth, our reconstruction, Pandora).
    """
    with np.load(path) as data:
        cloud = r.HitCloud(xyz=np.asarray(data['xyz'], dtype=float), energy=np.asarray(data['energy'], dtype=float),
                           event_id=int(data['event_id']) if 'event_id' in data.files else None)
        group = np.asarray(data['group'], dtype=int)
        n_colors = int(data['n_colors']) if 'n_colors' in data.files else int(group.max()) + 1
        context = np.asarray(data['context'], dtype=int) if 'context' in data.files else None
        radii = np.asarray(data['detector_radii'], dtype=float) if 'detector_radii' in data.files else np.zeros(0)
        srgb = None
        if 'palette' in data.files:  # display sRGB hex; Mitsuba reflectance is linear
            srgb = np.array([[int(str(c).lstrip('#')[i:i + 2], 16) / 255 for i in (0, 2, 4)] for c in data['palette']])
    if len(group) != len(cloud.xyz):
        raise ValueError('group must have one entry per hit')
    finite = np.isfinite(cloud.xyz).all(axis=1) & np.isfinite(cloud.energy)
    cloud, group = r.HitCloud(xyz=cloud.xyz[finite], energy=cloud.energy[finite], event_id=cloud.event_id), group[finite]
    context = None if context is None else context[finite]
    groups = [int(g) for g in np.unique(group) if 0 <= g < n_colors]
    indices = {g: np.flatnonzero(group == g) for g in groups}
    energies = np.array([cloud.energy[indices[g]].sum() for g in groups])
    audit = dict(truth_convention=f'external groups from {Path(path).name}', units=len(groups), n_colors=n_colors,
                 unassigned_hits=int(np.count_nonzero(group < 0)))
    shades = r.truth_palette(max(n_colors, 1)) if srgb is None else np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    return cloud, groups, indices, energies, audit, shades, dict(context=context, radii=radii)


CONTEXT_GREY = (.72, .75, .77)  # linear reflectance of the grey context showers (light grey on screen)
OUTLINE_GREY = (.45, .5, .53)


def add_outline(root, radii, scale, line_width, segments=360):
    """Barrel outline in the XY view: one ring per radius (ECAL inner, ECAL outer, HCAL outer), behind the showers."""
    for radius in np.asarray(radii, dtype=float) / scale:
        angle = np.linspace(0, 2 * np.pi, segments + 1)
        ring = np.stack([np.full_like(angle, -1.5), radius * np.cos(angle), radius * np.sin(angle)], 1)
        for a, b in zip(ring[:-1], ring[1:]):
            shape = ET.SubElement(root, 'shape', type='cylinder')
            ET.SubElement(shape, 'point', name='p0', value=','.join(map(str, a)))
            ET.SubElement(shape, 'point', name='p1', value=','.join(map(str, b)))
            ET.SubElement(shape, 'float', name='radius', value=str(line_width))
            bsdf = ET.SubElement(shape, 'bsdf', type='diffuse')
            ET.SubElement(bsdf, 'rgb', name='reflectance', value=','.join(map(str, OUTLINE_GREY)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calo', type=Path)
    p.add_argument('--particles', type=Path)
    p.add_argument('--groups', type=Path, help='npz with xyz, energy, group (colour index, -1 grey) and n_colors; replaces --calo/--particles')
    p.add_argument('--name', help='output name stem (default event_<id>_<color-by>)')
    p.add_argument('--frame-from', type=Path, help='--groups npz whose coloured hits set the camera centre and extent (share it across renders)')
    p.add_argument('--frame', choices=('showers', 'detector'), default='showers', help='with --frame-from: frame the coloured showers, or the whole calorimeter')
    p.add_argument('--no-context', action='store_true', help='leave out the grey context showers of the --groups file')
    p.add_argument('--no-outline', action='store_true', help='leave out the detector outline of the --groups file')
    p.add_argument('--context-min-hits', type=int, default=20, help='smallest grey context shower drawn, in hits')
    p.add_argument('--tracker', type=Path, help='Tracker hits drawn as time-ordered lines per direct truth particle')
    p.add_argument('--color-by', choices=('energy', 'truth'), default='energy')
    p.add_argument('--event-id', type=int, default=15)
    p.add_argument('--pipeline-path', type=Path, default=Path(__file__).resolve().parent.parent/'ticl-pipeline')
    p.add_argument('--reference-settings', type=Path, help='Reuse default-palette hit framing; compute shared hit/cluster energy limits')
    p.add_argument('--retained-fraction', type=float, default=.8, help='Fraction of each truth group used to fit its envelope')
    p.add_argument('--size', type=int, default=1200)
    p.add_argument('--spp', type=int, default=128)
    p.add_argument('--output-dir', type=Path, default=Path('mitsuba_preview/truth_blobs'))
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.groups is None and (args.calo is None or args.particles is None):
        p.error('give --groups, or both --calo and --particles')
    if args.groups is not None:
        if args.tracker is not None or args.color_by != 'truth':
            p.error('--groups colours by its groups: use --color-by truth and no --tracker')
        cloud, groups, group_indices, group_energy, unit_audit, shared_palette, extras = load_external_groups(args.groups)
        catalog = None
    else:
        extras = dict(context=None, radii=np.zeros(0))
        catalog = r.load_truth_catalog(args.particles, args.event_id, truth_depth=0)
        cloud = r.filter_finite(r.load_hits(args.calo, args.event_id, catalog))
    scale = float(np.abs(cloud.xyz).max())
    reference = json.loads(args.reference_settings.read_text()) if args.reference_settings else {}
    if reference.get('palette', 'default') != 'default' or reference.get('saturation') is not None or reference.get('minimum_value') is not None:
        raise ValueError('This renderer uses the default energy palette; supply reference settings with that palette')
    scale = float(reference.get('shared_coordinate_scale', scale))
    xyz = r.display_coordinates(cloud.xyz, scale)
    if args.groups is None:
        groups, group_indices, group_energy, unit_audit = load_unit_groups(
            args.calo,args.particles,args.event_id,catalog,cloud,args.pipeline_path)
    print(json.dumps(unit_audit),flush=True)
    energy_range = None
    if args.color_by == 'energy':
        hit_colors, palette, energy_range = shared_energy_colors(cloud.energy, group_energy, reference)
    elif args.groups is not None:
        palette = shared_palette[groups]
    else:
        palette = r.truth_palette(len(groups))
    colors = np.full((len(xyz), 3), .4)
    for g, color in zip(groups, palette):
        colors[group_indices[g]] = color
    extent = (float(np.abs(xyz[:,1:]).max()) + r.DEFAULT_HIT_RADIUS * 3) * 1.07
    extent = float(reference.get('film_half_extent', extent))
    centre = (0., 0.)
    if args.frame_from is not None:
        with np.load(args.frame_from) as frame:
            framed = np.asarray(frame['xyz'], dtype=float)[(np.asarray(frame['group']) >= 0) & (np.asarray(frame['group']) < int(frame['n_colors']))]
        framed = r.display_coordinates(framed, scale)[:, 1:]
        lo, hi = framed.min(axis=0), framed.max(axis=0)
        centre = tuple(((lo + hi) / 2).tolist())
        extent = float((hi - lo).max() / 2 * 1.15 + r.DEFAULT_HIT_RADIUS * 3)
        if args.frame == 'detector':
            outer = float(extras['radii'].max()) / scale if len(extras['radii']) else float(np.abs(xyz[:, 1:]).max())
            centre, extent = (0., 0.), outer * 1.04
    root = scene_xml(xyz, colors, args.size, args.spp, extent, False, centre)
    records = []
    for group_index, (g, color) in enumerate(zip(groups, palette)):
        member_indices = group_indices[g]
        group_points = xyz[member_indices]
        retained = central_truth_hits(group_points, args.retained_fraction)
        # One envelope per truth group, fitted only to its central hits.
        vertices, faces = cluster_envelope(group_points[retained], np.inf)
        mesh = args.output_dir / f'{args.name or "group"}_{g}.ply'
        write_ply(mesh, vertices, faces)
        shape = ET.SubElement(root, 'shape', type='ply')
        ET.SubElement(shape, 'string', name='filename', value=str(mesh.resolve()))
        bsdf = ET.SubElement(shape, 'bsdf', type='diffuse')
        ET.SubElement(bsdf, 'rgb', name='reflectance', value=','.join(map(str,color)))
        records.append(dict(particle_id=g, pdg_id=None if catalog is None else catalog.particle_pdg_id.get(g),
            hits=len(member_indices), retained_hits=len(retained), retained_fraction=len(retained)/len(member_indices), energy_GeV=float(group_energy[group_index]), color_linear_rgb=color.tolist()))
        print(f'Unit {g}: {len(retained)}/{len(member_indices)} fitting hits, {len(faces)} triangles', flush=True)
    context_shown = 0
    if extras['context'] is not None and not args.no_context:
        # Grey context: every other shower above the export's energy cut, fitted like the coloured ones.
        for obj in np.unique(extras['context'][extras['context'] >= 0]):
            members = np.flatnonzero(extras['context'] == obj)
            if len(members) < args.context_min_hits:
                continue
            retained = central_truth_hits(xyz[members], args.retained_fraction)
            vertices, faces = cluster_envelope(xyz[members][retained], np.inf)
            mesh = args.output_dir / f'{args.name or "group"}_context_{obj}.ply'
            write_ply(mesh, vertices, faces)
            shape = ET.SubElement(root, 'shape', type='ply')
            ET.SubElement(shape, 'string', name='filename', value=str(mesh.resolve()))
            bsdf = ET.SubElement(shape, 'bsdf', type='diffuse')
            ET.SubElement(bsdf, 'rgb', name='reflectance', value=','.join(map(str, CONTEXT_GREY)))
            context_shown += 1
    if len(extras['radii']) and not args.no_outline:
        add_outline(root, extras['radii'], scale, extent * .0025)
    tracker_segments = []
    if args.tracker:
        tracker = r.filter_finite(r.load_tracker_hits(args.tracker, args.event_id, catalog))
        positions = r.display_coordinates(tracker.xyz, scale)
        for pid in np.unique(tracker.truth_leaf):
            if pid < 0:
                continue
            indices = np.flatnonzero((tracker.truth_leaf == pid) & np.isfinite(tracker.time))
            indices = indices[np.argsort(tracker.time[indices], kind='stable')]
            for a, b in zip(indices[:-1], indices[1:]):
                if np.linalg.norm(positions[a]-positions[b]) > 1e-12:
                    tracker_segments.append((positions[a], positions[b]))
    for suffix, scene in [('blobs', root), ('hits', scene_xml(xyz, hit_colors if args.color_by == 'energy' else colors, args.size, args.spp, extent, True, centre))]:
        for start, end in tracker_segments:
            shape = ET.SubElement(scene, 'shape', type='cylinder')
            ET.SubElement(shape, 'point', name='p0', value=','.join(map(str,start)))
            ET.SubElement(shape, 'point', name='p1', value=','.join(map(str,end)))
            ET.SubElement(shape, 'float', name='radius', value='0.00065')
            bsdf = ET.SubElement(shape, 'bsdf', type='diffuse')
            ET.SubElement(bsdf, 'rgb', name='reflectance', value='.18,.18,.18')
        stem = args.name or f'event_{args.event_id}_{args.color_by}'
        output = args.output_dir / f'{stem}_{suffix}_xy.png'
        xml = output.with_suffix('.xml')
        ET.ElementTree(scene).write(xml, encoding='unicode')
        r.render_views(xml, output, ('custom',), 0., 'white', None, False, True, False)
        if energy_range is not None:
            with Image.open(output) as image:
                r.add_energy_legend(image, energy_range, 'white', label='Energy (log, shared)')
                image.save(output)
    settings = vars(args).copy()
    settings.update(context_showers=context_shown, detector_radii=extras['radii'].tolist(), unit_audit=unit_audit, energy_range_GeV=energy_range, tracker_segments=len(tracker_segments), scale=scale, envelope_padding_physical=r.DEFAULT_HIT_RADIUS*scale, groups=records,
        unassigned_hits=unit_audit['unassigned_hits'], projection='physical XY; same +Z camera as hit render',
        method='One smoothed envelope per boundary_highest_deposited_v1 unit, fitted to central retained fraction by iteratively trimmed ellipsoidal distance; summed unit contributions; joint hit-and-unit energy range')
    (args.output_dir/f'{args.name or "settings"}{"_settings" if args.name else ""}.json').write_text(json.dumps(settings, default=str, indent=2))


if __name__ == '__main__':
    main()
