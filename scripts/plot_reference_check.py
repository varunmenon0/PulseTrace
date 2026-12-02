"""Render a contact-reference discrepancy without fitting a timing offset."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from audit_recovery_reference import contact_waveform
from benchmark_ubfc import sha256_file
from pulsetrace.contact_reference import contact_segments


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('outputs/recovery-data'))
    p.add_argument('--report',type=Path,default=Path('outputs/reference-validity/summary.json'))
    p.add_argument('--output',type=Path,default=Path('outputs/reference-validity/reference-check.png'))
    args=p.parse_args();report=json.loads(args.report.read_text())
    record=next(r for r in report['records'] if r['recording']=='subject24')
    row=next(r for r in record['windows'] if r['start_s']==6.)
    path=args.data/'subject24/ground_truth.txt'
    if sha256_file(path)!=record['reference_sha256']:raise ValueError('Reference identity changed')
    t,wave=contact_waveform(path);raw=np.loadtxt(path)
    segments=contact_segments(t,wave);beats=np.concatenate([s.beats for s in segments])
    selected=(t>=3)&(t<=21);peak_mask=(beats>=3)&(beats<=21)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,(ax,rate)=plt.subplots(2,1,figsize=(10,6.2),sharex=True,gridspec_kw={'height_ratios':[1.1,1]})
    fig.suptitle('Contact waveform versus reported sensor BPM',x=.08,ha='left',fontsize=17)
    ax.set_title('UBFC subject 24, original elapsed clocks; no fitted lag',loc='left',fontsize=10,color='#666666',pad=15)
    ax.plot(t[selected],wave[selected],color='#303238',linewidth=1,label='Contact PPG waveform')
    ax.scatter(beats[peak_mask],np.interp(beats[peak_mask],t,wave),s=22,color='#c73e3e',label='Automatic systolic beats',zorder=3)
    ax.set_ylabel('PPG amplitude')
    rate.step(raw[2],raw[1],where='post',color='#7f858e',linewidth=1.3,label='Reported sensor BPM')
    for segment in segments:
        rr=np.diff(segment.beats);mid=(segment.beats[:-1]+segment.beats[1:])/2
        rate.plot(mid,60/rr,color='#2b6a9a',linewidth=1,alpha=.75,label='Contact beat intervals' if segment is segments[0] else None)
    contact=row['actual_support_contact']['bpm'];camera=row['estimates']['face_skin_POS/baseline']['raw']['bpm']
    if contact is not None:rate.hlines(contact,6,18,color='#2b6a9a',linewidth=2.4,label=f'Contact window mean: {contact:.1f} BPM')
    if camera is not None:rate.hlines(camera,6,18,color='#c73e3e',linewidth=2.4,linestyles='--',label=f'Camera POS: {camera:.1f} BPM')
    rate.set(xlim=(3,21),ylim=(40,145),xlabel='Elapsed time (seconds)',ylabel='BPM')
    for panel in (ax,rate):
        panel.axvspan(6,18,color='#e9edf1',alpha=.35,zorder=0)
        panel.grid(axis='y',color='#e7e8eb',linewidth=.6)
        panel.legend(loc='upper left',frameon=False,fontsize=8,ncol=2)
    fig.text(.08,.025,'Automatic beats are unreviewed. Clock mapping remains assumed. Original device-label scores are preserved.',fontsize=8,color='#666666')
    fig.tight_layout(rect=(.02,.055,1,.95));args.output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output,dpi=180);fig.savefig(args.output.with_suffix('.pdf'));plt.close(fig)
    print(args.output)


if __name__=='__main__':main()
