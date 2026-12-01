"""Check the optional adapter against checksum-pinned upstream preprocessing."""
import argparse
import ast
import hashlib
import json
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from pulsetrace.recovery import EfficientPhysBackend,crop_face,first_face_box,standardize
from pulsetrace.video import VideoReader


def upstream_loader(root,registry):
    for name in ('BaseLoader.py','haarcascade_frontalface_default.xml'):
        if hashlib.sha256((root/name).read_bytes()).hexdigest()!=registry['assets'][name]['sha256']:
            raise ValueError('Upstream asset checksum mismatch: '+name)
    tree=ast.parse((root/'BaseLoader.py').read_text())
    original=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='BaseLoader')
    methods=[n for n in original.body if isinstance(n,ast.FunctionDef) and n.name in
             ('face_detection','crop_face_resize','standardized_data')]
    cls=ast.ClassDef(name='PinnedLoader',bases=[],keywords=[],body=methods,decorator_list=[])
    module=ast.fix_missing_locations(ast.Module(body=[cls],type_ignores=[]))
    proxy=SimpleNamespace(**{n:getattr(cv2,n) for n in ('resize','INTER_AREA')})
    def cascade(path):
        if path!='./dataset/haarcascade_frontalface_default.xml':raise ValueError('Unexpected upstream cascade')
        return cv2.CascadeClassifier(str(root/'haarcascade_frontalface_default.xml'))
    proxy.CascadeClassifier=cascade
    namespace=dict(np=np,cv2=proxy,ceil=ceil)
    exec(compile(module,'checksum-verified-BaseLoader','exec'),namespace)
    return namespace['PinnedLoader']()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,default=Path('models/recovery'))
    p.add_argument('--registry',type=Path,default=Path('examples/extraction-experiments/recovery-runtime.json'))
    p.add_argument('--video',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();registry=json.loads(args.registry.read_text())
    frames=[]
    with VideoReader(args.video) as reader:
        for frame in reader:
            frames.append(cv2.cvtColor(frame.bgr,cv2.COLOR_BGR2RGB))
            if len(frames)==20:break
    rgb=np.array(frames);loader=upstream_loader(args.assets,registry)
    reference=loader.crop_face_resize(rgb,True,'HC',True,1.5,False,30,False,72,72)
    box=first_face_box(rgb[0],cv2.CascadeClassifier(str(args.assets/'haarcascade_frontalface_default.xml')))
    crops=np.array([crop_face(x,box) for x in rgb])
    expected=loader.standardized_data(reference).astype(np.float32)
    actual=standardize(crops)
    if not np.array_equal(crops,reference) or not np.array_equal(expected,actual):
        raise ValueError('Native crop/normalization parity failed')
    backend=EfficientPhysBackend(args.assets,registry)
    backend.torch.set_num_threads(2)
    adapted=backend.predict_standardized(actual)
    # Reproduce the pinned trainer's NDCHW flatten, frame-depth trim, and
    # single terminal frame. This is one subject/batch, not per-chunk padding.
    tensor=backend.torch.from_numpy(expected.transpose(0,3,1,2).copy())
    tensor=backend.torch.cat((tensor,tensor[-1:]),0)
    with backend.torch.inference_mode():direct=backend.model(tensor).numpy().ravel()
    if not np.array_equal(adapted,direct):raise ValueError('Native inference adapter parity failed')
    result=dict(crop_exact=True,standardization_float32_exact=True,inference_exact=True,
        tested_frames=len(rgb),first_face_box=box.tolist(),torch=backend.torch.__version__,
        upstream_commit=registry['upstream_commit'],registry_sha256=hashlib.sha256(args.registry.read_bytes()).hexdigest(),
        scope='Native single-batch preprocessing/model contract; not HR accuracy or causal equivalence')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
