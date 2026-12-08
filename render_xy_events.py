#!/usr/bin/env python3
"""Render comparable orthographic detector XY projections for multiple events."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
import render_colliderml_event as r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calo', type=Path, required=True)
    p.add_argument('--tracker', type=Path, required=True)
    p.add_argument('--events', type=int, nargs='+', default=[0, 9, 15, 17, 42, 73])
    p.add_argument('--output-dir', type=Path, default=Path('mitsuba_preview/xy_energy_events'))
    p.add_argument('--size', type=int, default=1200)
    p.add_argument('--spp', type=int, default=128)
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    events = [(eid, r.filter_finite(r.load_hits(args.calo, eid)),
               r.filter_finite(r.load_tracker_hits(args.tracker, eid))) for eid in args.events]
    energies = np.concatenate([cloud.energy for _,cloud,_ in events])
    _, energy_range = r.normalized_energy(energies, len(energies))
    low,high = np.log10(energy_range)
    scale = max(float(np.abs(cloud.xyz).max()) for _,cloud,_ in events)
    bounds = np.vstack([r.display_coordinates(cloud.xyz,scale)
                        for _,calo,tracker in events for cloud in (calo,tracker)])
    extent = float(np.abs(bounds[:,1:]).max())*1.10
    outputs=[];summary=[]
    for eid,calo,tracker in events:
        xyz = r.display_coordinates(np.vstack((calo.xyz,tracker.xyz)),scale)
        norm = np.clip((np.log10(np.maximum(calo.energy,0)+1e-12)-low)/(high-low),0,1)
        colors = np.vstack((r.energy_colors(norm),np.tile(r.TRACKER_COLOR,(len(tracker.xyz),1))))
        radii = np.r_[np.full(len(calo.xyz),r.DEFAULT_HIT_RADIUS),np.full(len(tracker.xyz),r.DEFAULT_TRACKER_RADIUS)]
        opacity = np.r_[np.ones(len(calo.xyz)),np.full(len(tracker.xyz),0.72)]
        root = ET.fromstring(r.make_scene_xml(xyz,colors,radii,opacity,args.size,args.size,
                         args.spp,('custom',),1.,'white',24,False,True,
                         np.zeros(3),np.array([3.,0,0]),np.zeros(3),60.))
        sensor=root.find('sensor');sensor.set('type','orthographic')
        for node in list(sensor):
            if node.get('name') in ('fov','fovAxis'):
                sensor.remove(node)
        transform=sensor.find('transform');transform.clear();transform.set('name','toWorld')
        ET.SubElement(transform,'scale',x=str(extent),y=str(extent),z='1')
        ET.SubElement(transform,'lookat',origin='3,0,0',target='0,0,0',up='0,0,1')
        for shape in list(root.findall("shape[@type='rectangle']")):
            if shape.find("ref[@id='floor_material']") is not None:
                root.remove(shape)
        # The original overhead light is nearly sideways to this camera.
        # Replace it with an upper-right key and soft area fill; no visible environment.
        for emitter in list(root.findall('emitter')):
            root.remove(emitter)
        for shape in list(root.findall('shape')):
            if shape.find('emitter') is not None:
                root.remove(shape)
        light = ET.SubElement(root,'shape',type='rectangle')
        lt = ET.SubElement(light,'transform',name='toWorld')
        ET.SubElement(lt,'scale',x='3',y='3',z='1')
        ET.SubElement(lt,'lookat',origin='3,2.5,3',target='0,0,0',up='0,0,1')
        le = ET.SubElement(light,'emitter',type='area')
        ET.SubElement(le,'rgb',name='radiance',value='2.5,2.5,2.5')
        fill = ET.SubElement(root,'shape',type='rectangle')
        ft = ET.SubElement(fill,'transform',name='toWorld')
        ET.SubElement(ft,'scale',x='4',y='4',z='1')
        ET.SubElement(ft,'lookat',origin='3,-2,-0.5',target='0,0,0',up='0,0,1')
        fe = ET.SubElement(fill,'emitter',type='area')
        ET.SubElement(fe,'rgb',name='radiance',value='0.7,0.7,0.7')
        output=args.output_dir/f'event_{eid}_energy_xy.png'
        xml=output.with_suffix('.xml');ET.ElementTree(root).write(xml,encoding='unicode')
        r.render_views(xml,output,('custom',),0.,'white',None,False,True,False)
        outputs.append(output)
        summary.append({'event':eid,'calo_hits':len(calo.xyz),'tracker_hits':len(tracker.xyz)})
        print(f'Completed event {eid}: {output}',flush=True)
    # Overview with labels; originals retain the full 1200-pixel resolution.
    thumb=480; cols=3; rows=(len(outputs)+cols-1)//cols
    sheet=Image.new('RGB',(cols*thumb,rows*(thumb+34)+85),'white')
    draw=ImageDraw.Draw(sheet)
    for i,(eid,path) in enumerate(zip(args.events,outputs)):
        x=(i%cols)*thumb;y=(i//cols)*(thumb+34)
        draw.text((x+15,y+8),f'Event {eid}',fill=(30,30,30),font_size=22)
        with Image.open(path) as im:
            sheet.paste(im.convert('RGB').resize((thumb,thumb),Image.Resampling.LANCZOS),(x,y+34))
    y=rows*(thumb+34)+12
    draw.text((18,y),'Calorimeter energy (log scale); tracker hits gray',fill=(30,30,30),font_size=19)
    bar=np.uint8(r.energy_colors(np.linspace(0,1,420))*255)[None,:,:]
    sheet.paste(Image.fromarray(np.repeat(bar,18,axis=0)),(18,y+32))
    draw.text((455,y+29),f'{energy_range[0]:.3g} to {energy_range[1]:.3g} GeV; shared scale and framing',fill=(30,30,30),font_size=18)
    sheet.save(args.output_dir/'overview.png')
    (args.output_dir/'render_settings.json').write_text(json.dumps({
        'events':summary,'energy_range_GeV':energy_range,'quantiles':[0.05,0.995],
        'projection':'physical XY, orthographic along beam/Z','shared_coordinate_scale':scale,
        'film_half_extent':extent,'spp':args.spp,'tracker_time_filter':False,'lighting':'upper-right area key plus soft area fill, white background'},indent=2))
    print(args.output_dir.resolve(),flush=True)


if __name__=='__main__':
    main()
