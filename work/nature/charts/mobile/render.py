"""Rebuild figures 2–12 from archived aggregates and feature/prediction tables only."""
from pathlib import Path
import os,json,hashlib
P=Path(__file__).resolve().parent
W=P.parents[2]
os.environ['MPLCONFIGDIR']=str(P/'mpl')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,colors,font_manager as fm,ticker,lines
from scipy.stats import gaussian_kde
from PIL import Image
import pandas as pd,numpy as np
fm.fontManager.addfont(str(W/'report/sc.otf'))
ink,teal,red,blue,pale,grid,axis='#172C37','#006D77','#C74932','#30568B','#E2F2F2','#DDE5E8','#586F77'
mpl.rcParams.update({'font.family':['DejaVu Sans','Noto Sans CJK SC'],'font.size':11.6,'axes.labelsize':12.5,'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':axis,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True,'grid.color':grid,'grid.linewidth':.75,'axes.linewidth':.95,'axes.labelpad':5,'xtick.major.pad':3,'ytick.major.pad':3,'xtick.major.size':4,'ytick.major.size':4,'legend.frameon':False,'svg.hashsalt':'nature-v2','svg.fonttype':'path','legend.handlelength':1.65,'legend.handletextpad':.6,'legend.labelspacing':.65})
meta={'sources':{},'figures':{}}
def source(s):
 p=W/s
 meta['sources'][s]=hashlib.sha256(p.read_bytes()).hexdigest()
 return p
def canvas(h):
 global fig,H
 H=h
 fig=plt.figure(figsize=(350/72,h/72),dpi=72)
def axes(x=58,y=10,right=338,bot=47,grid_axis='y'):
 a=fig.add_axes([x/350,bot/H,(right-x)/350,(H-y-bot)/H])
 if grid_axis:a.grid(axis=grid_axis)
 return a
def save(n,details):
 fig.canvas.draw()
 for t in fig.findobj(mpl.text.Text):
  if not t.get_visible() or not t.get_text():continue
  box=t.get_window_extent()
  if box.xmin<0 or box.ymin<0 or box.xmax>350 or box.ymax>H:
   print('Inspect',n,t.get_text(),box.bounds)
 out=P/f'fig{n:02}'
 fig.savefig(out.with_suffix('.svg'),dpi=216,metadata={'Date':None})
 fig.savefig(out.with_suffix('.png'),dpi=144)
 plt.close(fig)
 meta['figures'][n]={'dimensions':[350,H],**details}
def panel(l,y=4):fig.text(4/350,1-y/H,l,fontsize=17,fontweight='bold',va='top')
def stripped(a):
 a.tick_params(axis='y',length=0,pad=7)
 a.spines.left.set_visible(False)
def ref(a,v=0,horiz=False):
 (a.axhline if horiz else a.axvline)(v,color=red,ls=(0,(5,3)),lw=1.7)
def hist(a,d,bins,density=False):
 counts,_=np.histogram(d,bins)
 assert counts.sum()==len(d)
 a.hist(d,bins=bins,density=density,color=teal,rwidth=1 if density else .932)
 return counts.tolist()
cols=['pHopt','length','pI','acid_minus_base','charge4_norm','charge7_norm','charge10_norm','gravy','aromaticity']
tr=pd.read_csv(source('models/train.csv'),usecols=cols+['EC'])
h=tr.pHopt
assert len(h)==7124 and (h==7.5).sum()==1169
canvas(276)
a=axes(54,44)
counts=hist(a,h,np.arange(.875,12.2,.25),True)
x=np.linspace(.75,12.25,700)
kde=gaussian_kde(h,bw_method='scott')
a.plot(x,kde(x),color='white',lw=3.3)
a.plot(x,kde(x),color=red,lw=1.8,label='高斯核密度估计')
a.set(xlim=(.75,12.25),ylim=(0,1.11),xticks=range(1,13),yticks=np.arange(0,1.01,.2),xlabel='最适催化 pH',ylabel='概率密度（每 pH 单位）')
a.legend(loc='upper left',frameon=True,facecolor='white',edgecolor='none',framealpha=1)
for j,(label,n) in enumerate([('pH < 5',(h<5).sum()),('5 ≤ pH ≤ 9',h.between(5,9).sum()),('pH > 9',(h>9).sum())]):
 fig.text((65+j*113)/350,1-15/H,f'{label}   {n:,} 条',ha='center',va='center',fontsize=11)
save(2,dict(bin_counts=counts,scott=float(kde.factor)))
canvas(222)
a=axes(60)
counts=hist(a,tr.length,np.arange(0,1051,50))
m=tr.length.median()
a.axvline(m,color='white',lw=3)
ref(a,m)
a.set(xlim=(0,1050),ylim=(0,1050),yticks=range(0,1001,200),xticks=range(0,1001,200),xlabel='序列长度（残基）',ylabel='记录数（条）')
a.text(m+35,940,f'中位数  {m:.0f}',color=red,va='center')
save(3,dict(bin_counts=counts,median=m))
canvas(264)
a=axes(44,10,339,47,'both')
a.scatter(tr.pI,h,c=teal,s=6,alpha=.33,edgecolors='none',rasterized=True)
x=np.array([tr.pI.min(),tr.pI.max()])
fit=np.polyfit(tr.pI,h,1)
a.plot(x,np.polyval(fit,x),color=red,lw=2.1)
a.set(xlim=(3.8,12.2),ylim=(.5,12.5),xticks=range(4,13),yticks=range(2,13,2),xlabel='理论等电点 pI（pH）',ylabel='最适催化 pH')
r=tr.pI.corr(h)
a.text(12,11.65,f'Pearson  $r$ = {r:.3f}',ha='right')
save(4,dict(n=len(tr),ols=fit.tolist(),r=r))
canvas(323)
a=axes(101,4,340,47,'x')
names='氧化还原 转移 水解 裂合 异构 连接 转位'.split()
groups=[y.to_numpy() for k,y in tr.groupby('EC').pHopt]
bp=a.boxplot(groups,orientation='horizontal',widths=.42,patch_artist=True,boxprops=dict(facecolor='#BCDFDE',edgecolor=teal,lw=1.4),whiskerprops=dict(color=teal,lw=1.3),capprops=dict(color=teal,lw=1.3),medianprops=dict(color=red,lw=2.9),flierprops=dict(marker='o',markerfacecolor=blue,alpha=.58,markeredgewidth=0,markersize=3.6))
a.set(xlim=(.7,12.3),yticks=range(1,8),yticklabels=[f'{name}酶\n({len(g):,})' for name,g in zip(names,groups)],xticks=range(1,13),xlabel='最适催化 pH')
stripped(a)
for i in range(7):a.text(-.417,i+1,f'EC {i+1}',ha='left',va='center',transform=a.get_yaxis_transform(),fontsize=11,color=teal)
a.invert_yaxis()
save(5,dict(n=[len(g) for g in groups],fliers=[len(f.get_xdata()) for f in bp['fliers']]))
canvas(408)
a=axes(54,58,348,53,None)
labels=['最适 pH','长度','pI','酸碱差','q4','q7','q10','疏水性','芳香性']
c=tr[cols].corr().values
cm=colors.LinearSegmentedColormap.from_list('pearson',['#AE3924','#EDAF94','#F7F9F9','#91C7C8','#005D67'])
im=a.imshow(c,cmap=cm,vmin=-1,vmax=1,aspect='auto')
a.set(xticks=range(9),yticks=range(9),xticklabels=labels,yticklabels=labels)
a.tick_params(length=0,pad=5)
a.tick_params(axis='x',labelrotation=90)
a.xaxis.tick_top()
a.spines[:].set_visible(False)
for i,j in np.ndindex(c.shape):
 a.text(j,i,f'{c[i,j]:.2f}'.replace('-0.00','0.00').replace('-','−'),ha='center',va='center',color='white' if abs(c[i,j])>.73 else ink,fontsize=11,fontfamily='Liberation Sans')
for v in np.arange(.5,8.51):
 a.axvline(v,color='white',lw=1)
 a.axhline(v,color='white',lw=1)
cb=fig.colorbar(im,cax=fig.add_axes([.37,26/H,.51,10/H]),orientation='horizontal',ticks=[-1,-.5,0,.5,1],format='%g')
cb.outline.set_visible(False)
cb.ax.tick_params(length=2,labelsize=11)
fig.text(.33,31/H,'Pearson  $r$',va='center',ha='right')
save(6,dict(pearson=c.tolist()))
scores=pd.read_csv(source('models/scores.csv'))
s=scores.set_index('model')
lock=json.loads(source('models/lock.json').read_text())
assert lock['winner']=='M7' and s.loc['M7','RMSE']==s.loc['M9','RMSE']==s.RMSE.min()
def paired(a,df):
 ii=np.arange(len(df))
 a.hlines(ii,df.MAE,df.RMSE,color='#809BA3',lw=1.7)
 a.scatter(df.MAE,ii,marker='s',color=blue,s=42,zorder=4,label='MAE')
 a.scatter(df.RMSE,ii,marker='o',color=teal,s=56,zorder=4,label='RMSE')
 a.set(yticks=ii,ylim=(len(df)-.5,-.5))
 stripped(a)
def legend(a,x):
 a.legend(loc='upper left',bbox_to_anchor=(x/350,1),bbox_transform=fig.transFigure,ncols=2,columnspacing=.9,handletextpad=.15)
canvas(460)
a=axes(110,31,344,48,'x')
paired(a,scores)
legend(a,102)
a.axhspan(6.5,7.5,xmin=-.46,xmax=1,color=pale,zorder=-2,clip_on=False,lw=0)
labels=['训练均值','岭回归 · pI','岭回归 · 组成与理化','岭回归 · 全传统','Extra Trees','CatBoost','岭回归 · ESM-2','RBF-SVR · ESM-2','岭回归 · 特征拼接','预测融合']
a.set(yticklabels=['']*10,xlim=(.55,1.33),xticks=np.arange(.6,1.31,.2),xlabel='验证误差（pH 单位）')
for i,r in enumerate(scores.itertuples()):
 a.text(-.022,i-.198,r.model,va='center',ha='right',color=teal,transform=a.get_yaxis_transform(),weight='bold')
 a.text(-.022,i+.191,labels[i],va='center',ha='right',fontsize=11.1,transform=a.get_yaxis_transform())
 a.text(r.RMSE+.022,i,f'{r.RMSE:.3f}',va='center',ha='left',fontsize=11.4,color=teal)
save(7,dict(scores=scores[['model','MAE','RMSE']].to_dict('records')))
changes=pd.read_csv(source('models/ablation.csv'))
canvas(400)
a=axes(78,5,346,47,'x')
labels=['仅 pI','组成与理化','加入二肽','极端随机树','梯度提升','预训练表示','径向基核','特征拼接','预测融合']
for i,r in enumerate(changes.itertuples()):
 v=r.reduction
 assert np.isclose(s.loc[r.before,'RMSE']-s.loc[r.after,'RMSE'],v)
 co=teal if v>0 else red if v<0 else ink
 a.barh(i,v,height=.4,color=co)
 a.text(v+(.005 if v>=0 else -.005),i,f'{v:+.4f}'.replace('-','−') if v else '0.0000',ha='left' if v>=0 else 'right',va='center',color=co)
 a.text(-.026,i-.19,f'{r.before} → {r.after}',ha='right',va='center',transform=a.get_yaxis_transform())
 a.text(-.026,i+.195,labels[i],va='center',ha='right',color=teal,transform=a.get_yaxis_transform())
a.axvline(0,color=ink,lw=1.1)
a.set(yticks=range(len(changes)),yticklabels=['']*9,ylim=(8.5,-.5),xlim=(-.084,.198),xticks=[-.05,0,.05,.10,.15],xlabel='验证 RMSE 降幅（pH 单位）')
stripped(a)
save(8,dict(changes=changes.to_dict('records')))
pairs=pd.read_csv(source('evaluation/pairs.csv'),usecols=['pHopt','prediction','error'])
y,z,e=pairs.pHopt,pairs.prediction,pairs.error
assert len(y)==1971 and np.allclose(z-y,e)
canvas(320)
a=axes(44,10,340,117,'both')
density=a.hexbin(y,z,gridsize=(65,12),mincnt=1,norm=colors.LogNorm(vmin=1),cmap=colors.LinearSegmentedColormap.from_list('bin',['#8EBFCA','#168892','#005C6B','#0C2743']))
assert density.get_array().sum()==len(y)
a.plot([1,12],[1,12],ls=(0,(5,3)),c=red,lw=1.8,label='预测值 = 真实值')
a.set(xlabel='真实最适催化 pH',ylabel='预测最适催化 pH',xlim=(.75,12.25),ylim=(.75,12.25),xticks=range(1,13),yticks=range(2,13,2))
a.legend(loc='upper left',frameon=True,facecolor='white',edgecolor='none',framealpha=1)
cb=fig.colorbar(density,cax=fig.add_axes([44/350,47/H,291/350,10/H]),orientation='horizontal',label='每格记录数（条，对数色标）')
mx=int(density.get_array().max())
ticks=[v for v in [1,2,5,10,20,50,100,200] if v<mx*.78]+[mx]
cb.set_ticks(ticks,labels=[str(v) for v in ticks])
cb.outline.set_visible(False);cb.ax.minorticks_off()
save(9,dict(n=len(y),hex_max=mx,occupied=len(density.get_array())))
canvas(492)
panel('a');panel('b',242)
a=axes(58,16,338,302)
b=axes(58,257,338,47,'both')
counts=hist(a,e,np.arange(-5,5.125,.25))
ref(a)
a.set(xlabel='预测误差（pH 单位）',ylabel='记录数（条）',xlim=(-5,5),xticks=range(-4,5,2),ylim=(0,402),yticks=range(0,401,100))
b.scatter(y,e,c=teal,s=15,alpha=.39,linewidth=0,rasterized=True)
ref(b,horiz=True)
b.set(xlabel='真实最适催化 pH',ylabel='预测误差（pH 单位）',xlim=(1,12.4),xticks=range(2,13,2),ylim=(-5.2,5.2),yticks=range(-4,5,2))
save(10,dict(n=len(e),bin_counts=counts,extremes=[e.min(),e.max()]))
groups=pd.read_csv(source('evaluation/groups.csv'))
canvas(420)
panel('a');panel('b',174)
for k,title,x,right in [('pH','真实 pH 区间',85,334),('EC','EC 首位',85,334)]:
 a=axes(x,34,right,283,'x') if k=='pH' else axes(x,203,right,48,'x')
 g=groups[(groups.kind==k)&(groups.n>0)]
 assert g.n.sum()==len(e) and (g.small==(g.n<30)).all()
 paired(a,g)
 a.set(yticklabels=[f"{r.group}  ({r.n:,})"+('*' if r.small else '') for r in g.itertuples()],xlabel='误差（pH 单位）' if k=='EC' else '',xlim=(0,2.4),xticks=np.arange(0,2.41,.6))
 fig.text(26/350,1-(15 if k=='pH' else 185)/H,title,fontsize=12.5,va='center')
 if k=='EC':legend(a,179)
save(11,dict(groups=groups.loc[groups.kind.isin(['EC','pH']),['kind','group','n','small','MAE','RMSE']].to_dict('records')))
d=pd.read_csv(source('models/permutation.csv')).set_index('group')
reps=pd.read_csv(source('models/perm_repeats.csv'))
assert len(reps)==30 and set(d.model)=={'M5'}
names={'other':'其他理化','DPC':'二肽组成','AAC':'氨基酸组成','ionization':'电离特征','basic':'基础特征','AAC+ionization':'组成与电离联合'}
canvas(364)
a=axes(18,2,338,47,'x')
for i,k in enumerate(names):
 r=d.loc[k]
 assert np.isclose(reps[k].mean(),r.increase) and np.isclose(reps[k].std(),r.sd)
 co=teal if i<5 else blue
 a.errorbar(r.increase,i+.185,xerr=r.sd,fmt='o',ms=7.5,capsize=4,capthick=1.7,color=co,lw=1.9)
 a.text(.99,i-.21,f'{r.increase:.4f} ± {r.sd:.4f}',ha='right',va='center',color=co,transform=a.get_yaxis_transform())
 a.text(.01,i-.21,f'{names[k]} ({r.n_features})',ha='left',va='center',color=ink,transform=a.get_yaxis_transform())
a.axhline(4.5,c=axis,lw=1)
a.set(yticks=np.arange(len(names)),yticklabels=['']*6,xlabel='置换导致的验证 RMSE 增量（pH 单位）',xlim=(0,.094),xticks=np.arange(0,.1,.02),ylim=(5.54,-.54))
stripped(a)
save(12,dict(M5=d.to_dict('index')))
baseline=json.loads((P.parent/'checks.json').read_text())
assert baseline['sources']==meta['sources']
for i,v in meta['figures'].items():
 assert json.dumps({k:q for k,q in v.items() if k!="dimensions"},sort_keys=True)==json.dumps({k:q for k,q in baseline["figures"][str(i)].items() if k!="dimensions"},sort_keys=True)
(P/'checks.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2).replace("NaN","null"))
