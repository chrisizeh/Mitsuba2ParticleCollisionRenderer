#!/usr/bin/env python3
"""Render a model's real hit embeddings in the geometry of its loss, on a sphere, with Mitsuba 3.

The light_gram loss pulls every pure hit of a truth shower onto that shower's unit centre
``c_k = normalize(sum_pure E_h z_h)``, makes the centres of different showers orthogonal (Gram
dot products 0) and puts a shared hit at the fraction-weighted mixture of its showers' centres,
inside the sphere. This script measures exactly those dot products on the trained embedding,
``a_hk = max(z_h . c_k, 0)``, for the shown showers, and draws each hit at ``sum_k a_hk A_k``,
where the anchors ``A_k`` are spread over the visible cap of a unit sphere. A perfect embedding
puts pure hits on their anchors and shared hits on the straight chords between them; whatever
the model gets wrong appears as hits drifting towards a foreign anchor, inside the sphere, or
off it (norm above 1).

Input is the ``scripts.paper.figure1_export`` collision file of TICL-TDL (``energy``,
``truth_hit/obj/fraction``, ``truth_colour``, ``n_colors`` and ``<label>/z``).
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

import render_colliderml_event as r


def cap_anchors(count, cap_degrees=62.0, iterations=300):
    """``count`` unit vectors spread over a cap around +z (the view axis), by tangent-plane repulsion."""
    if count == 1:
        return np.array([[0., 0., 1.]])
    i = np.arange(count)
    radius = np.sqrt((i + .5) / count)
    azimuth = i * np.pi * (3 - np.sqrt(5))
    half = np.radians(cap_degrees)
    theta = radius * half
    xyz = np.column_stack((np.sin(theta) * np.cos(azimuth), np.sin(theta) * np.sin(azimuth), np.cos(theta)))
    for step in range(iterations):
        delta = xyz[:, None] - xyz[None]
        d2 = (delta ** 2).sum(-1)
        np.fill_diagonal(d2, np.inf)
        force = (delta / d2[..., None] ** 1.5).sum(1)
        force -= (force * xyz).sum(1, keepdims=True) * xyz
        xyz += .002 * (1 - step / iterations) * force / np.abs(force).max()
        xyz /= np.linalg.norm(xyz, axis=1, keepdims=True)
        # Stay inside the cap.
        angle = np.arccos(np.clip(xyz[:, 2], -1, 1))
        over = angle > half
        if over.any():
            flat = xyz[over, :2] / np.linalg.norm(xyz[over, :2], axis=1, keepdims=True)
            xyz[over] = np.column_stack((np.sin(half) * flat, np.full(over.sum(), np.cos(half))))
    return xyz


def gram_positions(data, label, anchors_for):
    energy = data['energy']
    z = data[f'{label}/z'].astype(np.float64)
    hit, obj, frac = data['truth_hit'], data['truth_obj'], data['truth_fraction']
    colour_of_truth = data['truth_colour']
    shown = np.flatnonzero(colour_of_truth >= 0)
    shown = shown[np.argsort(colour_of_truth[shown])]
    n_truth_per_hit = np.bincount(hit, minlength=len(energy))
    pure = n_truth_per_hit == 1
    centres = []
    for t in shown:
        members = hit[(obj == t) & pure[hit]]
        c = (z[members] * energy[members, None]).sum(0)
        centres.append(c / np.linalg.norm(c))
    centres = np.array(centres)
    is_shown = np.isin(obj, shown)
    hits = np.unique(hit[is_shown])
    dots = np.clip(z[hits] @ centres.T, 0, None)
    anchors = anchors_for(len(shown))
    xyz = dots @ anchors
    # Colour: the truth fractions of the shown showers mix the shower colours (shared hits look mixed).
    palette = r.truth_palette(int(data['n_colors']))[colour_of_truth[shown]]
    f = np.zeros((len(energy), len(shown)))
    column = {t: k for k, t in enumerate(shown)}
    keep = is_shown
    f[hit[keep], [column[t] for t in obj[keep]]] = frac[keep]
    weights = f[hits] / np.maximum(f[hits].sum(1, keepdims=True), 1e-12)
    colors = weights @ palette
    shared = (f[hits] > 0).sum(1) > 1
    gram = centres @ centres.T
    stats = dict(hits=len(hits), shared_hits=int(shared.sum()), pure_hits=int(pure[hits].sum()),
                 centre_gram_offdiag_max=float(np.max(gram - np.eye(len(gram)))),
                 own_dot_median_pure=float(np.median([dots[k, colour] for k, colour in enumerate(np.argmax(weights, 1)) if pure[hits[k]]])),
                 norm_quantiles=np.quantile(np.linalg.norm(z[hits], axis=1), [.05, .5, .95]).tolist())
    return xyz, colors, energy[hits], anchors, palette, shared, stats


def vec(v):
    return ','.join(f'{x:.6g}' for x in v)


def scene(xyz, colors, radii, anchors, palette, size, spp, origin, show_grid):
    root = ET.Element('scene', version='3.0.0')
    integrator = ET.SubElement(root, 'integrator', type='path')
    ET.SubElement(integrator, 'integer', name='max_depth', value='8')
    ET.SubElement(integrator, 'boolean', name='hide_emitters', value='true')  # transparent background
    sensor = ET.SubElement(root, 'sensor', type='perspective')
    ET.SubElement(sensor, 'float', name='fov', value='31')
    tr = ET.SubElement(sensor, 'transform', name='to_world')
    ET.SubElement(tr, 'lookat', origin=vec(origin), target='0,0,0', up='0,1,0')
    ET.SubElement(ET.SubElement(sensor, 'sampler', type='multijitter'), 'integer', name='sample_count', value=str(spp))
    film = ET.SubElement(sensor, 'film', type='hdrfilm')
    ET.SubElement(film, 'integer', name='width', value=str(size))
    ET.SubElement(film, 'integer', name='height', value=str(size))
    ET.SubElement(film, 'string', name='pixel_format', value='rgba')
    ET.SubElement(film, 'rfilter', type='gaussian')
    # Soft studio light: a dim white environment for fill, a large key light upper left, a rim light behind.
    env = ET.SubElement(root, 'emitter', type='constant')
    ET.SubElement(env, 'rgb', name='radiance', value='0.32,0.32,0.34')
    for position, power, width in (((-3.5, 4., 5.), 7., 3.), ((4., -1., 3.), 2., 4.), ((0., 3., -5.), 4., 4.)):
        light = ET.SubElement(root, 'shape', type='rectangle')
        t = ET.SubElement(light, 'transform', name='to_world')
        ET.SubElement(t, 'scale', x=str(width), y=str(width), z='1')
        ET.SubElement(t, 'lookat', origin=vec(position), target='0,0,0', up='0,1,0')
        ET.SubElement(ET.SubElement(light, 'emitter', type='area'), 'rgb', name='radiance', value=','.join([str(power)] * 3))
        ET.SubElement(light, 'bsdf', type='null')

    def plastic(parent, rgb, roughness=.25):
        b = ET.SubElement(parent, 'bsdf', type='roughplastic')
        ET.SubElement(b, 'rgb', name='diffuse_reflectance', value=vec(rgb))
        ET.SubElement(b, 'float', name='alpha', value=str(roughness))
        ET.SubElement(b, 'float', name='int_ior', value='1.45')

    def sphere(center, radius, rgb, roughness=.25):
        s = ET.SubElement(root, 'shape', type='sphere')
        ET.SubElement(s, 'point', name='center', value=vec(center))
        ET.SubElement(s, 'float', name='radius', value=f'{radius:.6g}')
        plastic(s, rgb, roughness)

    def cylinder(a, b, radius, rgb):
        s = ET.SubElement(root, 'shape', type='cylinder')
        ET.SubElement(s, 'point', name='p0', value=vec(a))
        ET.SubElement(s, 'point', name='p1', value=vec(b))
        ET.SubElement(s, 'float', name='radius', value=f'{radius:.6g}')
        b_ = ET.SubElement(s, 'bsdf', type='diffuse')
        ET.SubElement(b_, 'rgb', name='reflectance', value=vec(rgb))

    if show_grid:
        # Wire sphere like a globe: an outline, latitudes and meridians, thin and light grey.
        t = np.linspace(0, 2 * np.pi, 121)
        grey = (.55, .57, .6)
        circles = [np.column_stack((np.cos(t), np.sin(t), 0 * t))]
        for lat in (-60, -30, 30, 60):
            rr, zz = np.cos(np.radians(lat)), np.sin(np.radians(lat))
            circles.append(np.column_stack((rr * np.cos(t), rr * np.sin(t), np.full_like(t, zz))))
        for lon in range(0, 180, 30):
            a = np.radians(lon)
            circles.append(np.column_stack((np.cos(t) * np.cos(a), np.cos(t) * np.sin(a), np.sin(t))))
        for c in circles:
            c = c[:, [0, 2, 1]]  # equator in the x-z plane, pole along y (up)
            for p, q in zip(c[:-1], c[1:]):
                cylinder(p, q, .0022, grey)
    for k, a in enumerate(anchors):
        cylinder((0, 0, 0), a, .0035, (.35, .37, .4))
    order = np.argsort(-radii)
    for p, c, rad in zip(xyz[order], colors[order], radii[order]):
        sphere(p, rad, c)
    return root


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('collision', type=Path, help='figure1_export collision .npz')
    p.add_argument('--label', default='rank_transformer_e13', help='method whose embedding z is drawn')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cap-degrees', type=float, default=62.)
    p.add_argument('--radius', type=float, default=.009, help='sphere radius of a median-energy hit')
    p.add_argument('--max-hits', type=int, default=12000, help='keep the most energetic hits')
    p.add_argument('--size', type=int, default=1400)
    p.add_argument('--spp', type=int, default=256)
    p.add_argument('--no-grid', dest='grid', action='store_false')
    args = p.parse_args()
    with np.load(args.collision, allow_pickle=False) as d:
        data = {k: d[k] for k in d.files}
    xyz, colors, energy, anchors, palette, shared, stats = gram_positions(data, args.label, lambda n: cap_anchors(n, args.cap_degrees))
    if len(xyz) > args.max_hits:
        keep = np.argsort(-energy)[:args.max_hits]
        xyz, colors, energy, shared = xyz[keep], colors[keep], energy[keep], shared[keep]
    radii = args.radius * np.clip((energy / np.median(energy)) ** (1 / 3), .5, 2.5)
    # The anchor cap is centred on +z; the camera looks at it from slightly above, y up.
    view = np.array([0., .25, 1.])
    origin = view / np.linalg.norm(view) * 4.6
    root = scene(xyz, colors, radii, anchors, palette, args.size, args.spp, origin, args.grid)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    xml = args.output.with_suffix('.xml')
    ET.ElementTree(root).write(xml, encoding='unicode')
    import mitsuba as mi
    for variant in ('llvm_ad_rgb', 'scalar_rgb'):
        try:
            mi.set_variant(variant)
            break
        except Exception:
            continue
    image = np.array(mi.render(mi.load_file(str(xml))))
    # Composite the transparent background onto white, then tone-map to sRGB.
    rgb, alpha = image[..., :3], image[..., 3:4]
    rgb = rgb + (1 - alpha)
    srgb = np.where(rgb <= .0031308, 12.92 * rgb, 1.055 * np.clip(rgb, 0, None) ** (1 / 2.4) - .055)
    from PIL import Image
    Image.fromarray((np.clip(srgb, 0, 1) * 255).round().astype(np.uint8)).save(args.output)
    stats.update(label=args.label, rendered_hits=len(xyz), anchors=anchors.tolist(), cap_degrees=args.cap_degrees,
                 placement='a_hk = max(z_h . c_k, 0) on the loss centres c_k of the shown truth showers; position sum_k a_hk A_k')
    args.output.with_suffix('.json').write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == '__main__':
    main()
