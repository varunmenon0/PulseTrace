"""Verify contact peak conventions against pinned external NeuroKit source."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy

from audit_recovery_reference import contact_waveform
from benchmark_recovery import write_json
from pulsetrace.contact_reference import clean_contact,contact_segments,elgendi_peaks


def detector(root,registry):
    namespace=dict(np=np,scipy=scipy,pd=SimpleNamespace(Series=type('UnusedSeries',(),{})))
    for name,function in (('signal_smooth.py','signal_smooth'),('ppg_findpeaks.py','_ppg_findpeaks_elgendi')):
        data=(root/name).read_bytes()
        if hashlib.sha256(data).hexdigest()!=registry['files'][name]:raise ValueError('Upstream checksum mismatch')
        tree=ast.parse(data)
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==function)
        module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
        exec(compile(module,'checksum-verified-neurokit','exec'),namespace)
    return namespace['_ppg_findpeaks_elgendi']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--upstream',type=Path,default=Path('outputs/reference-validity/upstream'))
    p.add_argument('--registry',type=Path,default=Path('examples/extraction-experiments/beat-source.json'))
    p.add_argument('--data',type=Path,default=Path('outputs/recovery-data'))
    p.add_argument('--output',type=Path,default=Path('outputs/reference-validity/detector-parity.json'))
    p.add_argument('--download',action='store_true',help='Fetch checksum-pinned public source snapshots for parity only')
    args=p.parse_args();registry=json.loads(args.registry.read_text())
    if args.download:
        from urllib.request import urlopen
        paths={'ppg_findpeaks.py':'neurokit2/ppg/ppg_findpeaks.py',
               'ppg_clean.py':'neurokit2/ppg/ppg_clean.py','signal_smooth.py':'neurokit2/signal/signal_smooth.py'}
        args.upstream.mkdir(parents=True,exist_ok=True)
        for name,path in paths.items():
            target=args.upstream/name;expected=registry['files'][name]
            if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest()==expected:continue
            url='https://raw.githubusercontent.com/neuropsychology/NeuroKit/'+registry['revision']+'/'+path
            with urlopen(url,timeout=60) as response:data=response.read()
            if hashlib.sha256(data).hexdigest()!=expected:raise ValueError('Downloaded source checksum mismatch')
            target.write_bytes(data)
    reference=detector(args.upstream,registry)
    checks=[]
    for bpm in (48,90,120,180):
        t=np.arange(1200)/60
        x=clean_contact(np.sin(2*np.pi*bpm/60*t)+.1*np.sin(2*np.pi*2*bpm/60*t)+.01*t)
        expected=reference(x,sampling_rate=60)
        np.testing.assert_array_equal(elgendi_peaks(x),expected)
        checks.append(dict(synthetic=True,bpm=bpm,peaks=len(expected)))
    for n in (20,22,23,24,25):
        t,x=contact_waveform(args.data/f'subject{n}'/'ground_truth.txt')
        for i,s in enumerate(contact_segments(t,x)):
            expected=reference(s.cleaned,sampling_rate=60)
            np.testing.assert_array_equal(elgendi_peaks(s.cleaned),expected)
            checks.append(dict(synthetic=False,recording=f'subject{n}',segment=i,peaks=len(expected)))
    result=dict(upstream_revision=registry['revision'],peak_indices_exact=True,checks=checks,
                scope='Peak detector parity on identically cleaned signals; not human annotation or synchronization validation',
                empty_signal_guard='Local implementation returns no beats; upstream can index an empty wave list')
    write_json(args.output,result);print(json.dumps(result),flush=True)


if __name__=='__main__':main()
