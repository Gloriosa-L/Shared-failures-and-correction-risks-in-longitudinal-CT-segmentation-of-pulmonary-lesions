"""Reproduce the four public statistical figures without scans or linked patient data."""
from pathlib import Path
import csv, hashlib, json, os
for s in ['OMP','MKL','OPENBLAS','NUMEXPR']: os.environ[s+'_NUM_THREADS']='1'
R=Path(__file__).resolve().parent
D=R/'data'
F=Path(os.environ.get('CHART_OUTPUT', R.parent/'Figures')).resolve();P=F
P.mkdir(parents=True,exist_ok=True)

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
import pymupdf as fitz
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.size':8.3,'pdf.fonttype':42,'svg.fonttype':'none','svg.hashsalt':'206_stat','axes.unicode_minus':True,'savefig.facecolor':'white','pdf.compression':7})
INK='#142C3A'; MUTED='#445F70';BLUE='#265893';TEAL='#00796F';WARM='#B94E29'
W=183*72/25.4
C={'five':BLUE,'cross':TEAL,'shared':MUTED}
names={'five':'Five-fold','cross':'Cross-stratum','shared':'Shared'}
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
ledger={'data':{},'panels':{}}
def read(n):
 p=D/(n+'.csv');ledger['data'][n]=sha(p)
 return list(csv.DictReader(p.read_text(encoding='utf-8-sig').splitlines()))
C0={(r['mode'],r['policy']):r for r in read('correction_safety') if r['subset']=='all'}
A={(r['mode'],int(r['arm'])):r for r in read('prompt_comparison')}
B={(r['mode'],int(r['arm'])):r for r in read('prompt_transitions')}
H=read('historical_error_slices')
for d in (A,B):
 for a in range(3):
  assert all(v==d['cross',a][k] for k,v in d['five',a].items() if k!='mode')
for key,r in A.items():
 assert int(r['zero'])==int(r['empty'])+int(r['nonempty'])==36+int(B[key]['lost'])-int(B[key]['recovered'])
 assert int(r['patients'])==71 and int(r['targets'])==390
for a in C0.values():assert int(a['high'])==270 and int(a['targets'])==390
def t(ax,x,y,label,ha='center',color=INK,bold=False,sz=8.3):
 return ax.text(x,y,str(label),ha=ha,va='center',color=color,fontweight='bold' if bold else 'normal',fontsize=sz,linespacing=1.03)
def line(ax,x,y,u,v,c=INK,w=.7):
 ax.add_line(Line2D([x,u],[y,v],color=c,lw=w,solid_capstyle='butt'))
def title(ax,p,lab):
 t(ax,3,6,p,'left',INK,True,10);t(ax,17,6,lab,'left',INK,True,9.1)
def rules(ax,t0,mid,bottom):
 for y,lw in [(t0,.95),(mid,.55),(bottom,.95)]:line(ax,3,y,W-3,y,w=lw)
def numeric(v,places=4):
 return ('{:+.'+str(places)+'f}').format(float(v)).replace('-','−')
def forest(ax,left,right,lo,hi,top,bottom,marks):
 x=lambda v:left+(float(v)-lo)*(right-left)/(hi-lo)
 ax.plot([x(0),x(0)],[top,bottom],ls=(0,(2.4,2.4)),lw=.62,color='#506473',zorder=0)
 for v in marks:
  line(ax,x(v),bottom,x(v),bottom+2.4,INK,.55)
  t(ax,x(v),bottom+8, '0' if v==0 else numeric(v,2),color=MUTED,sz=7.8)
 def plot(y,a,b,c,col):
  assert lo<=float(b)<=float(a)<=float(c)<=hi
  line(ax,x(b),y,x(c),y,col,1.05)
  for i in [b,c]:line(ax,x(i),y-1.9,x(i),y+1.9,col,.75)
  ax.plot(x(a),y,marker={BLUE:'o',TEAL:'s',MUTED:'D'}[col],ms=3.8,mew=0,color=col,zorder=4)
 return plot
def panel_a(ax):
 title(ax,'a','Local edits and patient-mean Dice')
 top=16;mid=36;bottom=144
 rules(ax,top,mid,bottom)
 for x,lab,ha in [(5,'Edit model','left'),(84,'Evaluation','left'),(161,'Edited\n/390','center'),(196,'Better','center'),(230,'Worse','center'),(264,'Harm\n/270','center'),(336,'ΔDice','center'),(450,'ΔDice (95% CI)','center')]:
  t(ax,x,26,lab,ha,bold=True,sz=8.1)
 plot=forest(ax,286,388,-.022,.010,mid,bottom,[-.02,-.01,0,.01])
 for j,(key,name) in enumerate(zip(['occupancy','separate','hierarchy','guarded'],['Occupancy','Split inside/out','Slice model','Guarded choice'])):
  t(ax,5,mid+13.5+j*27,name,'left')
  for i,m in enumerate(['five','cross']):
   y=mid+6.75+27*j+i*13.5
   a=C0[m,key];c=C[m]
   t(ax,84,y,names[m],'left',c)
   for x,n in [(161,'changed'),(196,'higher'),(230,'lower'),(264,'harm_own')]:t(ax,x,y,a[n])
   estimate,low,high=(numeric(a[n])for n in ('patient_delta','patient_lo','patient_hi'))
   t(ax,455,y,f'{estimate} ({low}, {high})',color=c,sz=8.15)
   plot(y,a['patient_delta'],a['patient_lo'],a['patient_hi'],c)
def grouped(first):
 j=0
 for arm in range(first,6):
  for m in (['shared'] if arm<3 else ['five','cross']):
   yield j,arm,m,('five' if m=='shared' else m)
   j+=1
def panel_b(ax):
 title(ax,'b','Overlap changes relative to the native prompt')
 mid=284;u=8.8
 rules(ax,16,30,129)
 t(ax,5,23,'Prompt policy','left',bold=True,sz=8.1)
 t(ax,84,23,'Evaluation','left',bold=True,sz=8.1)
 t(ax,mid-64,23,'Lost out of 354','center',WARM,True,8.1)
 t(ax,mid+104,23,'Recovered out of 36','center',TEAL,True,8.1)
 line(ax,mid,30.3,mid,128.6,'#8499A4',.5)
 for j,arm,m,k in grouped(1):
  a=B[k,arm]; y=36.5+12.25*j
  if m!='cross':t(ax,5,y+(0 if m=='shared' else 6.125),A[k,arm]['label'],'left')
  t(ax,84,y,names[m],'left',C[m])
  for sign,col,key,ha in [(-1,WARM,'lost','right'),(+1,TEAL,'recovered','left')]:
   n=int(a[key]);b=mid+sign*n*u
   line(ax,mid,y,b,y,col,8.1)
   t(ax,b+sign*4,y,n,ha,col,sz=8.3)
def panel_c(ax):
 title(ax,'c','Voxel errors in 172 small targets under the historical composite')
 rules(ax,16,32,61)
 for x,lab,ha in [(5,'Error','left'),(147,'Overlapping masks','center'),(269,'One mask absent','center'),(385,'Disjoint masks','center'),(484,'Total voxels','center')]:
  t(ax,x,24,lab,ha,bold=True,sz=8.15)
 for i,r in enumerate(H):
  y=39.25+14.5*i;n=int(r['total'])
  t(ax,5,y,{'fn':'Missed voxels','fp':'Extra voxels'}[r['error']],'left')
  assert n==sum(int(r[v]) for v in ('overlap','absent','disjoint'))
  for x,k in [(147,'overlap'),(269,'absent'),(385,'disjoint')]:
   t(ax,x-6,y,r[k],ha='right')
   t(ax,x+30,y,f"({100*int(r[k])/n:.1f}%)",ha='right')
  t(ax,484,y,f'{n:,}')
def prompt(ax):
 mid=23;bottom=158
 rules(ax,1.5,mid,bottom)
 for x,lab,ha in [(5,'Prompt policy','left'),(84,'Evaluation','left'),(167,'≤6 mm\n/390','center'),(206,'Dice\nall','center'),(241,'Dice\nsmall','center'),(278,'Misses\n/390','center'),(313,'Empty','center'),(348,'Disjoint','center'),(390,'ΔDice','center'),(465,'95% CI','center')]:
  t(ax,x,12,lab,ha,bold=True,sz=8.1)
 plot=forest(ax,417,505,-.061,.061,mid,bottom,[-.05,0,.05])
 for j,arm,m,k in grouped(0):
  r=A[k,arm]; y=30.5+j*15
  if m!='cross':t(ax,5,y+(0 if m=='shared' else 7.5),r['label'],'left')
  c=C[m]
  t(ax,84,y,names[m],'left',c)
  for x,key in [(167,'hit6'),(206,'dice'),(241,'small'),(278,'zero'),(313,'empty'),(348,'nonempty')]:
   t(ax,x,y,f"{float(r[key]):.3f}" if key in ('dice','small') else r[key])
  if arm==2:t(ax,390,y,'Ref.',color=MUTED)
  else:
   t(ax,390,y,numeric(r['delta_vs_2']),color=c)
   plot(y,r['delta_vs_2'],r['lo'],r['hi'],c)
def render(key,units,p):
 gap=9;h=sum(height for height,draw in units)+(len(units)-1)*gap
 fig=plt.figure(figsize=(W/72,h/72),dpi=144,facecolor='white')
 y=0
 for height,draw in units:
  ax=fig.add_axes([0,1-(y+height)/h,1,height/h]);ax.set_xlim(0,W);ax.set_ylim(height,0);ax.axis('off')
  draw(ax);y+=height+gap
 fig.canvas.draw()
 renderer=fig.canvas.get_renderer()
 for ax in fig.axes:
  prev=[]
  for obj in ax.texts:
   bb=obj.get_window_extent(renderer)
   assert bb.x0>=-.1 and bb.y0>=-.1 and bb.x1<=fig.bbox.x1+.1 and bb.y1<=fig.bbox.y1+.1,(key,obj.get_text(),bb)
   for old,box in prev:assert not bb.overlaps(box),(key,old,obj.get_text(),bb,box)
   prev.append((obj.get_text(),bb))
 for suffix,meta in [('svg',{'Date':None,'Creator':'Longitudinal CT study'}),('pdf',{'CreationDate':None,'ModDate':None,'Creator':'Longitudinal CT study'})]:
  fig.savefig(p/f'{key}.{suffix}',metadata=meta,facecolor='white')
 plt.close(fig)
 with fitz.open(p/f'{key}.pdf') as doc:
  assert abs(doc[0].rect.width-W)<.01
  doc[0].get_pixmap(matrix=fitz.Matrix(2.35,2.35)).save(str(p/f'{key}_preview.png'))
  assert doc[0].get_text().strip()
  assert all(doc.extract_font(t[0])[3] for t in doc[0].get_fonts())
 svg=(p/f'{key}.svg').read_text(encoding='utf-8')
 assert '<text' in svg and '<image' not in svg
 ledger['panels'][key]={'width_mm':round(W*25.4/72,2),'height_mm':round(h*25.4/72,2),'svg':sha(p/f'{key}.svg'),'pdf':sha(p/f'{key}.pdf'),'text_bounds':True,'text_does_not_overlap':True,'font_embedded':True}

def masks(ax):
 rows=read('distinct_masks')
 assert [int(r['distinct_masks']) for r in rows]==list(range(1,7))
 assert sum(int(r['five']) for r in rows)==sum(int(r['cross']) for r in rows)==390
 base=92;left=33;right=W-2;dx=(right-left)/6
 top=lambda v:base-.53*v
 for tick in (0,35,70,105,140):
  y=top(tick);line(ax,left-3,y,left,y,w=.55)
  t(ax,left-5,y,str(tick),'right',MUTED,sz=7.8)
 line(ax,left,base,left,top(149),w=.55)
 ax.text(6,52,"Targets",ha='center',va='center',fontsize=8.3,rotation=90,color=INK)
 for i,r in enumerate(rows):
  x=left+(i+.5)*dx
  v,w=int(r['five']),int(r['cross'])
  for cx,value,col in ((x-5,v,BLUE),(x+5,w,TEAL)):
   if value:line(ax,cx,base,cx,top(value),col,9)
  t(ax,x,top(max(v,w))-5.6,f'{v}/{w}',color=MUTED,sz=7.7)
  t(ax,x,base+7.2,i+1,sz=8)
 line(ax,left,base,right,base,w=.55)
 t(ax,(left+right)/2,111,"Distinct masks per target",sz=8.6)
 for x,col,label in [(68,BLUE,'Five-fold'),(143,TEAL,'Cross-stratum')]:
  line(ax,x,126,x+11,126,col,4)
  t(ax,x+15,126,label,'left',col,sz=8.2)
def paired(ax):
 rows=read('paired_dice')
 v=[float(r['delta_dice']) for r in rows]
 assert [r['localization_group'] for r in rows]==['both']*26+['G16 only']*11
 for a,b in ((0,26),(26,37)):assert v[a:b]==sorted(v[a:b],reverse=True)
 up,tie,down=sum(q>0 for q in v),sum(q==0 for q in v),sum(q<0 for q in v)
 assert (up,tie,down)==(23,1,13)
 t(ax,4,7,'ΔDice  (G16 − 50 steps)','left',INK,True,8.7)
 t(ax,W-4,7,f'{up} higher     {tie} tie     {down} lower','right',MUTED,sz=8.2)
 left=30;right=W-6;dx=(right-left-10)/37
 xat=lambda i:left+dx*(i+.5)+(10 if i>=26 else 0)
 yy=lambda v:103-95*v
 line(ax,left,yy(.86),left,yy(-.2),w=.6)
 for k in [-.2,0,.2,.4,.6,.8]:
  y=yy(k);line(ax,left-3,y,left if k else right,y,w=.5)
  t(ax,left-5,y,'0' if k==0 else f'{k:.1f}'.replace('-','−'),'right',MUTED,sz=8)
 for i,q in enumerate(v):
  if q:line(ax,xat(i),yy(0),xat(i),yy(q),BLUE if i<26 else TEAL,dx*.78)
 for a,b,lbl in [(0,25,'Both within 6 mm  (26)'),(26,36,'G16 only within 6 mm  (11)')]:
  u=xat(a)-.45*dx;k=xat(b)+.45*dx
  line(ax,u,129,k,129,MUTED,.5)
  for s in (u,k):line(ax,s,127,s,129,MUTED,.5)
  t(ax,(u+k)/2,137,lbl,sz=8.3)
if __name__=='__main__':
 W=89*72/25.4
 render('Panel_1e',[(133,masks)],F)
 W=183*72/25.4
 render('Panel_2d',[(144,paired)],F)
 units=[(158,panel_a),(132,panel_b),(62,panel_c)]
 render('Figure_3',units,F)
 render('Figure_4',[(173,prompt)],F)
 (F/'stats_check.json').write_text(json.dumps(ledger,indent=2),encoding='utf-8')
 print('Rendered:', ', '.join(ledger['panels']), 'in', F)
