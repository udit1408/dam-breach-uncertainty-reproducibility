"""Newdale (HA-565) high-water marks, read by eye from the plate (pixel positions, feet NGVD29) against the model maximum water surface. Usage: teton_hwm.py RESULT_NAME...  Feet to metres x0.3048, plus 1.075 m NGVD29 to NAVD88 (NGS VERTCON, 1.071-1.100 m at four points); model level in the cell containing the mark."""
import os, sys, numpy as np
from pathlib import Path
sys.path.insert(0,'.')
from teton_atlas import *
from teton_hwm_marks import HW
FRAMES={'565':SHEETS['565']['frame'],'568':(621,5534,354,7192)}
TETON_DIR = Path(os.environ.get('DAMASTRA_TETON_DIR', Path.home() / 'DamAstra_runs' / 'teton'))
for name in sys.argv[1:]:
    c=SpecCase(str(TETON_DIR / f'{name}.json')); c.use_own_mesh(); E=np.load(RUNS/(name+'.npz')); m=c.mesh
    print('==',name); print('%-7s %-9s %-9s %-9s %-7s'%('mark ft','obs m','model m','diff m','ground m'))
    xy=np.column_stack([m.xc,m.yc]); real=m.area>=1; d_=[]
    for sh,px,py,ft in HW:
        cfg=SHEETS[sh]; l,r,t,b=FRAMES[sh]
        lon=cfg['lon'][0]+(px-l)/(r-l)*(cfg['lon'][1]-cfg['lon'][0]); lat=cfg['lat'][0]-(py-t)/(b-t)*(cfg['lat'][0]-cfg['lat'][1])
        x,y=transform('EPSG:4267','EPSG:32612',[lon],[lat]); d=np.hypot(xy[:,0]-x[0],xy[:,1]-y[0]); d[~real]=1e9
        i=int(np.argmin(d)); dep=E['wmax'][i]-E['zmin'][i]                       # the cell that contains the mark (nearest cell point), not the highest of several
        o=ft*0.3048+1.075; mod=E['wmax'][i] if dep>0.05 else np.nan
        print('%s %-7.1f %-9.1f %-9.1f %-+9.1f %-7.1f %s'%(sh,ft,o,E['wmax'][i],E['wmax'][i]-o,E['zmin'][i],'' if dep>.05 else 'DRY'))
        if dep>.05 and ((sh=='565' and ft<5030 and px<2300) or sh=='568'): d_.append((sh,E['wmax'][i]-o))
    for sh in ('565','568'):
        v=[x for k,x in d_ if k==sh]
        if v: print('sheet %s: mean diff (wet marks on the plain) %.1f m, sd %.1f, n=%d'%(sh,np.mean(v),np.std(v),len(v)))
