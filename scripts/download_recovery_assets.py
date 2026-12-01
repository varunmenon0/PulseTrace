"""Fetch checksum-pinned optional model assets; public videos require --regression-data."""
import argparse
import json
from pathlib import Path

from download_ubfc_sample import fetch_manifest


UPSTREAM_PATHS={
    'EfficientPhys.py':'neural_methods/model/EfficientPhys.py',
    'EfficientPhysTrainer.py':'neural_methods/trainer/EfficientPhysTrainer.py',
    'BaseLoader.py':'dataset/data_loader/BaseLoader.py',
    'PURE_UBFC-rPPG_EFFICIENTPHYS.yaml':'configs/infer_configs/PURE_UBFC-rPPG_EFFICIENTPHYS.yaml',
    'PURE_EfficientPhys.pth':'final_model_release/PURE_EfficientPhys.pth',
    'haarcascade_frontalface_default.xml':'dataset/haarcascade_frontalface_default.xml',
    'LICENSE':'LICENSE',
}


def main():
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--registry',type=Path,default=root/'examples/extraction-experiments/recovery-runtime.json')
    p.add_argument('--assets',type=Path,default=Path('models/recovery'))
    p.add_argument('--regression-data',type=Path,help='Also download all five public development videos (about 9 GB)')
    args=p.parse_args();registry=json.loads(args.registry.read_text())
    base='https://raw.githubusercontent.com/ubicomplab/rPPG-Toolbox/'+registry['upstream_commit']+'/'
    manifest=dict(recording='optional-recovery-runtime',upstream_commit=registry['upstream_commit'],
        files={name:dict(meta,url=base+UPSTREAM_PATHS[name]) for name,meta in registry['assets'].items()})
    fetch_manifest(manifest,args.assets)
    if args.regression_data:
        for number in registry['regression_cohort']:
            name='subject'+str(number)
            manifest=json.loads((root/'examples/public-demonstration'/name/'source.json').read_text())
            fetch_manifest(manifest,args.regression_data/name)


if __name__=='__main__':main()
