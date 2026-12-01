"""Check source-waveform fidelity against inspected, hash-pinned upstream files.

Files are supplied locally, not downloaded by this script. Only the named math
functions are loaded; upstream package imports/initializers are not executed.
"""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import signal,sparse,linalg

from pulsetrace.reference_sources import pos_reference_source,chrom_reference_source


BLOBS={'POS_WANG.py':'3a66a40d84453678a95aa1988dcfd25bd74a6e0c',
       'CHROME_DEHAAN.py':'238ff1bf96164aba3b9d6695e7b0701d9b4aed66',
       'utils.py':'a2c1614ef56c875ae317d33800e08cf01a8cc06c'}


class NumpyCompatibility:
    """Upstream np.mat is removed in NumPy 2; keep the change local to its namespace."""
    def __getattr__(self,name):return np.asmatrix if name=='mat' else getattr(np,name)


def load_functions(path,names,namespace):
    data=path.read_bytes()
    digest=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
    if BLOBS.get(path.name)!=digest:raise ValueError('Upstream source does not match pinned Git blob: '+path.name)
    tree=ast.parse(data)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes}!=set(names):raise ValueError('Missing upstream functions')
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)


def verify(folder):
    namespace=dict(np=NumpyCompatibility(),sparse=sparse)
    load_functions(folder/'utils.py',('detrend',),namespace)
    captured={}
    def spy(data,value):
        captured['raw']=np.asarray(data).ravel().copy()
        return namespace['detrend'](data,value)
    pos=dict(np=NumpyCompatibility(),math=math,signal=signal,utils=SimpleNamespace(detrend=spy))
    load_functions(folder/'POS_WANG.py',('_process_video','POS_WANG'),pos)
    chrom=dict(np=np,math=math,signal=signal)
    load_functions(folder/'CHROME_DEHAAN.py',('process_video','CHROME_DEHAAN'),chrom)
    cases=[]
    for fs in (15.,29.97,30.):
        for bpm in (48.,100.,174.):
            t=np.arange(round(12.3*fs))/fs
            pulse=np.sin(2*np.pi*bpm/60*t)
            rgb=np.array([160.,110.,80.])+pulse[:,None]*np.array([.6,3.,.2])
            rgb+=np.sin(2*np.pi*.12*t)[:,None]*[4.,4.,4.]
            rgb+=np.random.default_rng(37).normal(0,.05,rgb.shape)
            frames=rgb[:,None,None,:]
            upstream_pos=pos['POS_WANG'](frames,fs)
            local_pos=pos_reference_source(rgb,fs)
            np.testing.assert_allclose(local_pos,captured['raw'],rtol=1e-7,atol=1e-10)
            # Independent solve of the smoothness-prior system for an additional
            # full-POS-function check. This filter is NOT used by the paired study.
            d=np.diff(np.eye(len(t)),n=2,axis=0)
            detrended=local_pos-linalg.solve(np.eye(len(t))+100**2*d.T@d,local_pos,assume_a='pos')
            b,a=signal.butter(1,[.75,3.],fs=fs,btype='bandpass')
            local_full=signal.filtfilt(b,a,detrended)
            np.testing.assert_allclose(local_full,upstream_pos,rtol=1e-7,atol=1e-10)
            upstream_chrom=chrom['CHROME_DEHAAN'](frames,fs)
            local_chrom=chrom_reference_source(rgb,fs)
            np.testing.assert_allclose(local_chrom,upstream_chrom,rtol=1e-7,atol=1e-10)
            cases.append(dict(fs=fs,injected_bpm=bpm,pos_source_max_abs_difference=float(np.max(abs(local_pos-captured['raw']))),
                pos_full_function_max_abs_difference=float(np.max(abs(local_full-upstream_pos))),
                chrom_source_max_abs_difference=float(np.max(abs(local_chrom-upstream_chrom))),
                original_samples=len(t),chrom_supported_samples=len(local_chrom)))
    return dict(passed=True,upstream_commit='b7500b848f84ad7f86e277b4612563b69f4f88f9',git_blob_sha=BLOBS,
        numpy_compatibility='Only upstream np.mat mapped to np.asmatrix in an isolated namespace',
        scope='Finite synthetic source-waveform checks; not a complete pipeline or human pulse benchmark',cases=cases)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--upstream-dir',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();result=verify(args.upstream_dir)
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'source-parity.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(dict(passed=True,cases=len(result['cases']))))


if __name__=='__main__':main()
