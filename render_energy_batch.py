#!/usr/bin/env python3
"""Render the matched six-event energy projection and branching-video set."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import polars as pl


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--spp',type=int,default=256)
    p.add_argument('--projection-size',type=int,default=1200)
    p.add_argument('--video-width',type=int,default=960)
    p.add_argument('--video-height',type=int,default=540)
    p.add_argument('--reference-scene',type=Path,required=True)
    p.add_argument('--events',nargs='+',type=int,default=[0,9,15,17,42,73])
    args=p.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    calo=args.dataset/'calo_hits/calo_hits.events0-99.parquet'
    tracker=args.dataset/'tracker_hits/tracker_hits.events0-99.parquet'
    particles=args.dataset/'particles/particles.events0-99.parquet'
    table=pl.scan_parquet(particles).filter(pl.col('event_id').is_in(args.events)).select('energy').collect()
    energy=table.get_column('energy').explode(empty_as_null=True).to_numpy()
    energy=energy[np.isfinite(energy)&(energy>0)]
    limits=np.exp(np.quantile(np.log(energy),(0.05,0.995)))
    settings={'events':args.events,'spp':args.spp,'projection_size':args.projection_size,
              'video_dimensions':[args.video_width,args.video_height],
              'particle_energy_range_GeV':limits.tolist(),'frames':120,'fps':24,
              'projection_energy':'cell deposited energy','video_energy':'stored truth-particle energy'}
    (args.output_dir/'batch_settings.json').write_text(json.dumps(settings,indent=2))
    script_dir=Path(__file__).resolve().parent
    common=[sys.executable,'-u']
    print('Rendering projections',flush=True)
    with (args.output_dir/'projections.log').open('w') as log:
        subprocess.run(common+[str(script_dir/'render_xy_events.py'),'--calo',str(calo),'--tracker',str(tracker),
            '--events',*map(str,args.events),'--spp',str(args.spp),'--size',str(args.projection_size),
            '--output-dir',str(args.output_dir/'projections')],stdout=log,stderr=subprocess.STDOUT,check=True)
    for eid in args.events:
        print(f'Rendering energy video for event {eid}',flush=True)
        with (args.output_dir/f'event_{eid}_video.log').open('w') as log:
            subprocess.run(common+[str(script_dir/'render_particle_motion.py'),'--calo',str(calo),'--tracker',str(tracker),
                '--particles',str(particles),'--event-id',str(eid),'--color-by','energy',
                '--energy-range',*map(str,limits),'--spp',str(args.spp),'--width',str(args.video_width),
                '--height',str(args.video_height),'--reference-scene',str(args.reference_scene),
                '--output',str(args.output_dir/f'event_{eid}_energy_branching.mp4')],
                stdout=log,stderr=subprocess.STDOUT,check=True)
        print(f'Completed event {eid}',flush=True)
    print(f'Completed batch: {args.output_dir.resolve()}',flush=True)


if __name__=='__main__':
    main()
