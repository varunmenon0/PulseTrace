"""Summarize paired numeric tracking observations; no motion/pulse verdict."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from pulsetrace.regions import REGIONS
from pulsetrace.sample_archive import SampleReader


def run(source,output):
    source,output=Path(source),Path(output)
    if output.resolve()==source.parent.resolve():
        raise ValueError('Choose a separate output folder to preserve the recording')
    records=[json.loads(line) for line in source.read_text().splitlines()]
    if not records or records[0].get('type')!='tracking_session' or records[0].get('configuration',{}).get('version')!=1:
        raise ValueError('Unsupported tracking observation header')
    summary=json.loads((source.parent/'stream-summary.json').read_text())
    config=summary.get('tracking_diagnostics',{})
    samples_path=source.parent/'samples.jsonl'
    for path,key in ((source,'log_sha256'),(samples_path,'samples_sha256')):
        if config.get(key)!=hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError('Tracking log and sample archive do not match the completed session checksums')
    with SampleReader(samples_path) as reader:
        sample_times=[s.time for s in reader]
    rows=records[1:]
    if len(rows)!=len(sample_times) or any(r.get('type')!='tracking_observation' or r.get('time_s')!=t
                                         for r,t in zip(rows,sample_times)):
        raise ValueError('Tracking observations must match consumed sample timestamps exactly')
    regions={}
    for name in REGIONS:
        available=[(r,r.get('regions',{}).get(name,{})) for r in rows
                   if r.get('regions',{}).get(name,{}).get('status')=='observed']
        metrics={}
        for field in ('image_displacement_face_units','landmark_displacement_face_units','landmark_image_residual_face_units'):
            values=np.array([v[field] for _,v in available])
            if not np.isfinite(values).all() or (values<0).any():raise ValueError('Invalid observation metrics')
            metrics[field]=None if not len(values) else dict(zip(('median','p90','p99','maximum'),
                                                               map(float,np.quantile(values,[.5,.9,.99,1.]))))
        unavailable=Counter(r.get('regions',{}).get(name,{}).get('reason') or r.get('reason') or 'region_missing'
                            for r in rows if r.get('regions',{}).get(name,{}).get('status')!='observed')
        top=sorted(available,key=lambda pair:pair[1]['landmark_image_residual_face_units'],reverse=True)[:10]
        regions[name]=dict(observed_pairs=len(available),unavailable_pairs=len(rows)-len(available),
            unavailable_reasons=dict(unavailable),metrics=metrics,
            largest_residuals=[dict(time_s=r['time_s'],previous_time_s=r['previous_time_s'],**v) for r,v in top])
    report=dict(type='tracking_observation_summary',paired_samples_verified=True,consumed_samples=len(rows),
        frames_saved=False,observation_header=records[0],capture_timing=summary.get('capture_timing'),
        source_sha256=config['log_sha256'],samples_sha256=config['samples_sha256'],regions=regions,
        limitation='Observations only; optical flow is not motion ground truth, and this report scores no pulse accuracy or classifier.')
    output.mkdir(parents=True,exist_ok=True)
    (output/'tracking-summary.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tracking_log',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();report=run(args.tracking_log,args.output)
    print(json.dumps({n:dict(observed_pairs=v['observed_pairs'],unavailable_pairs=v['unavailable_pairs'])
                      for n,v in report['regions'].items()},indent=2))


if __name__=='__main__':main()
