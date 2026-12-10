#!/usr/bin/env python3
"""Render comparable orthographic detector XY projections for multiple events."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageDraw
import render_colliderml_event as r


# Original cinema-inspired palettes, ordered from low to high energy.
PALETTE_HEX = {
    'navy-sage': ['011936', '465362', '82A3A1', '9FC490', 'C0DFA1'],
    # One-hue slate ramp (light, low energy, to dark, high energy) that leaves colour to the shower panels.
    'slate': ['D6DCE2', 'A9B6C3', '7A8EA2', '4D6680', '22374D'],
    'grand-hotel': ['493054', '764773', 'B16B8A', 'D997AA', 'E5B278', 'EDCA89'],
    'fox-autumn': ['384D43', '69734B', 'A8994F', 'D1AC52', 'D77C45', 'B64B34'],
    'ocean-adventure': ['25445C', '447C91', '79A8AB', 'C5C5A2', 'E9B269', 'D65B4D'],
    'grand-hotel-bold': ['65359A', '9951BC', 'D73878', 'EF87A6', 'F0BD38', 'DE592D'],
    'fox-autumn-bold': ['246C58', '78A749', 'C3C52A', 'EEA43D', 'D85C2E', 'AB294B'],
    'ocean-adventure-bold': ['286EA3', '2EA6B5', '91C7AD', 'E9C548', 'EF8648', 'CD4059'],
}


def palette_colors(values, name='default', saturation=None, minimum_value=None):
    if name == 'default':
        result = r.energy_colors(values)
    else:
        srgb = np.array([[int(color[i:i+2],16)/255 for i in (0,2,4)]
                         for color in PALETTE_HEX[name]])
        # Mitsuba reflectance is linear RGB; palette definitions are display sRGB.
        linear = np.where(srgb <= 0.04045, srgb/12.92, ((srgb+0.055)/1.055)**2.4)
        stops = np.linspace(0,1,len(linear))
        result = np.column_stack([np.interp(values,stops,linear[:,channel]) for channel in range(3)])
    if saturation is not None or minimum_value is not None:
        if saturation is not None and (not np.isfinite(saturation) or not 0 <= saturation <= 1):
            raise ValueError('Saturation must be between 0 and 1')
        if minimum_value is not None and (not np.isfinite(minimum_value) or not 0 <= minimum_value <= 1):
            raise ValueError('Minimum value must be between 0 and 1')
        # Set display-space HSV saturation after interpolation. Preserve hue/value.
        srgb = np.where(result <= 0.0031308, 12.92*result,
                        1.055*result**(1/2.4)-0.055)
        low = srgb.min(axis=1,keepdims=True)
        high = srgb.max(axis=1,keepdims=True)
        delta = high-low
        hue_rgb = np.divide(srgb-low,delta,out=np.zeros_like(srgb),where=delta>1e-12)
        sat = saturation if saturation is not None else np.divide(delta,high,out=np.zeros_like(delta),where=high>0)
        value = high if minimum_value is None else minimum_value+(1-minimum_value)*high
        saturated = value*(1-sat+sat*hue_rgb)
        srgb = np.where(delta>1e-12,saturated,np.repeat(value,3,axis=1))
        result = np.where(srgb <= 0.04045,srgb/12.92,((srgb+0.055)/1.055)**2.4)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--calo', type=Path, required=True)
    p.add_argument('--tracker', type=Path, required=True)
    p.add_argument('--events', type=int, nargs='+', default=[0, 9, 15, 17, 42, 73])
    p.add_argument('--output-dir', type=Path, default=Path('mitsuba_preview/xy_energy_events'))
    p.add_argument('--size', type=int, default=1200)
    p.add_argument('--spp', type=int, default=128)
    p.add_argument('--palette',choices=('default',*PALETTE_HEX),default='default')
    p.add_argument('--saturation',type=float,help='Override palette HSV saturation (0 to 1); 1 is fully saturated')
    p.add_argument('--minimum-value',type=float,help='Lift palette HSV brightness into this minimum-to-1 range')
    p.add_argument('--energy-mapping',choices=('log','quantile-bands'),default='log',
                   help='Log energy or six equally populated, discrete energy bands')
    p.add_argument('--reference-settings',type=Path,
                   help='Reuse energy range and framing from an earlier render_settings.json')
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    events = [(eid, r.filter_finite(r.load_hits(args.calo, eid)),
               r.filter_finite(r.load_tracker_hits(args.tracker, eid))) for eid in args.events]
    energies = np.concatenate([cloud.energy for _,cloud,_ in events])
    _, energy_range = r.normalized_energy(energies, len(energies))
    scale = max(float(np.abs(cloud.xyz).max()) for _,cloud,_ in events)
    bounds = np.vstack([r.display_coordinates(cloud.xyz,scale)
                        for _,calo,tracker in events for cloud in (calo,tracker)])
    extent = float(np.abs(bounds[:,1:]).max())*1.10
    if args.reference_settings:
        reference = json.loads(args.reference_settings.read_text())
        energy_range = reference['energy_range_GeV']
        scale = float(reference['shared_coordinate_scale'])
        extent = float(reference['film_half_extent'])
    if not (np.isfinite([*energy_range,scale,extent]).all()
            and 0 < energy_range[0] < energy_range[1] and scale > 0 and extent > 0):
        raise ValueError('Energy limits, coordinate scale, and film extent must be positive and finite')
    low,high = np.log10(energy_range)
    band_edges = None
    if args.energy_mapping == 'quantile-bands':
        band_edges = np.quantile(energies[np.isfinite(energies)],np.arange(1,6)/6)
        if args.reference_settings and reference.get('energy_band_edges_GeV') is not None:
            band_edges = np.asarray(reference['energy_band_edges_GeV'],dtype=float)
        if band_edges.shape != (5,) or not np.isfinite(band_edges).all() or np.any(np.diff(band_edges)<0):
            raise ValueError('Energy band edges must be five finite nondecreasing values')
    outputs=[];summary=[]
    for eid,calo,tracker in events:
        xyz = r.display_coordinates(np.vstack((calo.xyz,tracker.xyz)),scale)
        norm = np.clip((np.log10(np.maximum(calo.energy,0)+1e-12)-low)/(high-low),0,1)
        if band_edges is not None:
            norm = np.searchsorted(band_edges,calo.energy,side='right')/5.
        colors = np.vstack((palette_colors(norm,args.palette,args.saturation,args.minimum_value),np.tile(r.TRACKER_COLOR,(len(tracker.xyz),1))))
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
    mapping_label = 'six quantile bands' if band_edges is not None else 'log scale'
    draw.text((18,y),f'Calorimeter energy ({mapping_label}); tracker hits gray',fill=(30,30,30),font_size=19)
    bar_values = np.linspace(0,1,420)
    if band_edges is not None:
        bar_values = np.minimum((bar_values*6).astype(int),5)/5.
    bar_colors = palette_colors(bar_values,args.palette,args.saturation,args.minimum_value)
    if args.palette != 'default' or args.saturation is not None or args.minimum_value is not None:
        bar_colors = np.where(bar_colors <= 0.0031308, 12.92*bar_colors,
                              1.055*bar_colors**(1/2.4)-0.055)
    bar=np.uint8(np.clip(bar_colors,0,1)*255)[None,:,:]
    sheet.paste(Image.fromarray(np.repeat(bar,18,axis=0)),(18,y+32))
    legend_text = (f'Boundaries: {", ".join(f"{e*1000:.3g}" for e in band_edges)} MeV'
                   if band_edges is not None else
                   f'{energy_range[0]:.3g} to {energy_range[1]:.3g} GeV; shared scale and framing')
    draw.text((455,y+29),legend_text,fill=(30,30,30),font_size=18)
    sheet.save(args.output_dir/'overview.png')
    (args.output_dir/'render_settings.json').write_text(json.dumps({
        'events':summary,'palette':args.palette,'saturation':args.saturation,'minimum_value':args.minimum_value,'energy_mapping':args.energy_mapping,
        'energy_band_edges_GeV':band_edges.tolist() if band_edges is not None else None,
        'energy_range_GeV':energy_range,'quantiles':[0.05,0.995],
        'projection':'physical XY, orthographic along beam/Z','shared_coordinate_scale':scale,
        'film_half_extent':extent,'spp':args.spp,'tracker_time_filter':False,'lighting':'upper-right area key plus soft area fill, white background'},indent=2))
    print(args.output_dir.resolve(),flush=True)


if __name__=='__main__':
    main()
