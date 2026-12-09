#!/usr/bin/env python3
"""Reduce a saved embedding to 3D UMAP and render it as Mitsuba spheres."""
import argparse
import hashlib
import json
import importlib.metadata
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import umap
from sklearn.manifold import trustworthiness
import render_colliderml_event as r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path,help='.pt dict or .npz containing z and optional energy')
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--neighbors',type=int,default=15)
    p.add_argument('--min-dist',type=float,default=0.1)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--spp',type=int,default=256)
    p.add_argument('--size',type=int,default=1200)
    p.add_argument('--radius',type=float,default=0.012)
    p.add_argument('--color-by',choices=('auto','energy','labels','uniform'),default='auto')
    args=p.parse_args()
    if args.input.suffix=='.pt':
        import torch
        data=torch.load(args.input,map_location='cpu',weights_only=True)
        z=data['z'].float().numpy()
        energy=data['energy'].float().numpy() if 'energy' in data else None
        labels=np.asarray(data['labels']) if 'labels' in data else None
    else:
        with np.load(args.input,allow_pickle=False) as data:
            z=np.asarray(data['z'],dtype=np.float32)
            energy=np.asarray(data['energy'],dtype=float) if 'energy' in data else None
            labels=np.asarray(data['labels']) if 'labels' in data else None
    if z.ndim!=2 or len(z)<4 or not np.isfinite(z).all():
        raise ValueError('Expected at least four finite embedding rows')
    if energy is not None and (energy.shape!=(len(z),) or not np.isfinite(energy).all()):
        raise ValueError('Energy must contain one finite value per embedding row')
    if labels is not None and (labels.shape!=(len(z),) or not np.issubdtype(labels.dtype,np.integer)):
        raise ValueError('Labels must contain one integer per embedding row')
    if not np.isfinite(args.radius) or args.radius<=0:
        raise ValueError('Radius must be positive and finite')
    if args.neighbors<2 or not 0<=args.min_dist<=1 or min(args.spp,args.size)<=0:
        raise ValueError('Invalid neighbors, min-dist, spp, or size')
    args.output_dir.mkdir(parents=True,exist_ok=True)
    neighbors=min(args.neighbors,len(z)-1)
    print(f'Reducing {z.shape} to three dimensions with UMAP...',flush=True)
    coords=umap.UMAP(n_components=3,n_neighbors=neighbors,min_dist=args.min_dist,
                    metric='euclidean',random_state=args.seed,n_jobs=1).fit_transform(z)
    if not np.isfinite(coords).all():
        raise ValueError('UMAP returned nonfinite coordinates')
    center=(coords.min(axis=0)+coords.max(axis=0))/2
    scale=float(np.max(np.abs(coords-center)))
    if scale<=0:
        raise ValueError('UMAP has zero spatial extent')
    xyz=(coords-center)/scale
    energy_norm,energy_range=r.normalized_energy(energy,len(xyz))
    colors=r.energy_colors(energy_norm)
    color_mode='energy' if energy is not None else 'uniform'
    label_colors={}
    if args.color_by == 'uniform':
        colors=np.tile(np.array([0.32,0.32,0.32]),(len(z),1))
        color_mode='uniform'
    elif args.color_by == 'energy' and energy is None:
        raise ValueError('Energy coloring requires per-point energies')
    elif args.color_by == 'labels' and labels is None:
        raise ValueError('Label coloring requires per-point labels')
    elif args.color_by == 'labels' or (args.color_by == 'auto' and energy is None and labels is not None):
        color_mode='labels'
        unique=np.unique(labels[labels>=0])
        palette=r.truth_palette(len(unique))
        label_colors={int(label):color for label,color in zip(unique,palette)}
        colors=np.asarray([label_colors.get(int(label),r.TRACKER_COLOR) for label in labels])
    np.savez_compressed(args.output_dir/'embedding_3d.npz',umap_xyz=coords,
                        render_xyz=xyz,source_row=np.arange(len(z)),
                        **({'energy':energy} if energy is not None else {}),
                        **({'labels':labels} if labels is not None else {}))
    radius=args.radius
    outputs=[]
    for name,origin,up,ortho in (
        ('umap_3d',np.array([3.,-4.,2.8]),np.array([0.,0.,1.]),False),
        ('umap_xy_projection',np.array([0.,0.,4.]),np.array([0.,1.,0.]),True)):
        root=ET.fromstring(r.make_scene_xml(xyz,colors,np.full(len(xyz),radius),
            np.ones(len(xyz)),args.size,args.size,args.spp,('custom',),1.,'white',32,
            False,True,np.zeros(3),origin,np.zeros(3),32.))
        sensor=root.find('sensor')
        sensor.find('transform/lookat').set('up',r.vector_text(up))
        if ortho:
            sensor.set('type','orthographic')
            for node in list(sensor):
                if node.get('name') in ('fov','fovAxis'):
                    sensor.remove(node)
            transform=sensor.find('transform')
            transform.insert(0,ET.Element('scale',x='1.12',y='1.12',z='1'))
        for shape in list(root.findall('shape')):
            if shape.get('type')=='rectangle':
                root.remove(shape)
        forward=-origin/np.linalg.norm(origin)
        right=np.cross(forward,up);right/=np.linalg.norm(right)
        vertical=np.cross(right,forward)
        for location,radiance,width in ((origin+2.5*right+3*vertical,2.5,3),
                                       (origin-2*right-0.5*vertical,0.7,4)):
            shape=ET.SubElement(root,'shape',type='rectangle')
            tr=ET.SubElement(shape,'transform',name='toWorld')
            ET.SubElement(tr,'scale',x=str(width),y=str(width),z='1')
            ET.SubElement(tr,'lookat',origin=r.vector_text(location),target='0,0,0',up=r.vector_text(up))
            light=ET.SubElement(shape,'emitter',type='area')
            ET.SubElement(light,'rgb',name='radiance',value=','.join([str(radiance)]*3))
        png=args.output_dir/f'{name}.png'
        xml=png.with_suffix('.xml');ET.ElementTree(root).write(xml,encoding='unicode')
        r.render_views(xml,png,('custom',),0.,'white',None,False,True,False)
        outputs.append(str(png.resolve()))
        print(png.resolve(),flush=True)
    # Bound the quadratic memory cost of this diagnostic for large events.
    metric_rows=np.sort(np.random.default_rng(args.seed).choice(len(z),min(2000,len(z)),replace=False))
    metric_neighbors=min(15,(len(metric_rows)-1)//2)
    settings={'source':str(args.input.resolve()),'source_sha256':hashlib.sha256(args.input.read_bytes()).hexdigest(),
              'input_shape':list(z.shape),'output_shape':list(coords.shape),'umap':{
                  'n_neighbors':neighbors,'min_dist':args.min_dist,'metric':'euclidean','seed':args.seed,'n_jobs':1},
              'standardized':False,'points_dropped':0,'energy_range':energy_range,
              'color_mode':color_mode,'label_colors_linear_rgb':{str(k):v.tolist() for k,v in label_colors.items()},
              'package_versions':{name:importlib.metadata.version(name) for name in ('umap-learn','numpy','scikit-learn','mitsuba')},
              'trustworthiness':float(trustworthiness(z[metric_rows],coords[metric_rows],n_neighbors=metric_neighbors)),
              'trustworthiness_neighbors':metric_neighbors,'trustworthiness_sample_size':len(metric_rows),'render_center':center.tolist(),
              'render_scale':scale,'radius':radius,'spp':args.spp,'size':args.size,'images':outputs,
              'axes':'UMAP dimensions; not physical detector coordinates',
              'projection':'orthographic along UMAP dimension 3; spheres can occlude'}
    (args.output_dir/'umap_settings.json').write_text(json.dumps(settings,indent=2))
    print(f'Trustworthiness: {settings["trustworthiness"]:.4f}',flush=True)


if __name__=='__main__':
    main()
