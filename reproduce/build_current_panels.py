"""Replot current Figure 3d/e and Supplementary Figures 16/17 from saved data.

Figure layout is the approved author generator. The separate final-layout
PPTX/PNG assets are exported by figures.py as manuscript_reference files.
"""
from pathlib import Path
import argparse,sys,json,os
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'reproduce/original_figures/helpers'))
from audit_panel_alignment import require_matplotlib_panel_alignment
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();R=args.output;F=R/'figures';Q=R/'qa'
F.mkdir(parents=True,exist_ok=True);Q.mkdir(parents=True,exist_ok=True)
read=lambda p:pd.read_csv(p,float_precision='round_trip')
A=ROOT/'data/results/result_03/generalization';old=ROOT/'data/results/result_04'
font=Path(os.environ.get('NECTO_FONT_DIR',''))
for name in ['arial.ttf','arialbd.ttf']:
 if (font/name).is_file():matplotlib.font_manager.fontManager.addfont(font/name)
sc=read(A/'source_complex_points.csv');cp=read(A/'complex_points.csv');mc=read(A/'mutated_chain_points.csv')
mb=read(A/'mutated_chain_backgrounds.csv');mb=mb[mb.SPCC.notna()&(mb.mutated_chain_count==1)].copy();mb['num']=mb.n*mb.SPCC
mp=mb.groupby('unit').agg(SPCC=('SPCC','first'),n=('n','sum'),num=('num','sum'),sampled=('sampled','first'),homology_bin=('homology_bin','first')).reset_index();mp.SPCC=mp.num/mp.n
assert len(mp)==223 and mp.n.sum()==4204
plt.rcParams.update({'font.family':'Arial','font.size':7.5,'axes.labelsize':7.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'axes.linewidth':.65,'xtick.major.width':.6,'ytick.major.width':.6,'xtick.major.size':2.5,'ytick.major.size':2.5,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','savefig.facecolor':'white'})
BLUE='#557BA6';ORANGE='#CE853A';INK='#20252A';COL={False:BLUE,True:ORANGE};rng=np.random.default_rng(20261028)
bins=['no_hit_30','30_to_50','50_to_70','70_to_90','90_to_100','aligned_100'];binlabels=['No hit','30–50','50–70','70–90','90–100','100']
marks=[];means=[];counts=[]
def fig_axes(w,h,rects,letters):
 fig=plt.figure(figsize=(w/25.4,h/25.4));axes=[]
 for (x,y,ww,hh),letter in zip(rects,letters):
  ax=fig.add_axes([x/w,1-(y+hh)/h,ww/w,hh/h]);ax.text(-.12,1.09,letter,transform=ax.transAxes,fontsize=9,fontweight='bold',va='top',ha='left');axes.append(ax)
 return fig,axes
def frame(ax):
 ax.set_ylim(-1.06,1.06);ax.set_yticks([-1,0,1]);ax.set_ylabel('SPCC',labelpad=2)
 ax.axhline(0,color='#C6CCD2',lw=.4,zorder=0)
 for s in ax.spines.values():s.set_visible(True);s.set_linewidth(.65)
 ax.tick_params(pad=2)
def box(ax,v,pos,col,width=.42,horizontal=False):
 if len(v)<2:return
 ax.boxplot([v],positions=[pos],widths=width,orientation='horizontal' if horizontal else 'vertical',whis=1.5,showfliers=False,patch_artist=True,manage_ticks=False,boxprops=dict(facecolor=matplotlib.colors.to_rgba(col,.06),edgecolor=col,linewidth=.8),whiskerprops=dict(color=col,linewidth=.65),capprops=dict(color=col,linewidth=.65),medianprops=dict(color='black',linewidth=.9),zorder=3)
def points(ax,g,pos,col,figure,panel,jit=.13):
 j=rng.uniform(-jit,jit,len(g));area=5+14*np.sqrt(g.n.to_numpy()/max(1,cp.n.max()))
 ax.scatter(pos+j,g.SPCC,s=area,c=col,alpha=.4,edgecolors='none',zorder=2)
 for i,(idx,row) in enumerate(g.iterrows()):marks.append(dict(figure=figure,panel=panel,unit=row.get('unit',row.get('context',str(idx))),value=row.SPCC,n=int(row.n),x=float(pos+j[i]),area=float(area[i])))
def mean(ax,g,pos,figure,panel,group):
 if len(g):
  v=g.num.sum()/g.n.sum();ax.scatter([pos],[v],marker='D',s=21,c='black',edgecolors='white',linewidths=.45,zorder=6);means.append(dict(figure=figure,panel=panel,group=group,mean=v,n=int(g.n.sum()),points=len(g)))
def exposures(ax,t,figure,panel):
 for i,source in enumerate(['SKEMPI2','AB-Bind']):
  for flag,offset in [(False,-.21),(True,.21)]:
   g=t[(t.source==source)&(t.sampled==flag)];p=i+offset
   points(ax,g,p,COL[flag],figure,panel,jit=.10);box(ax,g.SPCC,p,COL[flag],.29);mean(ax,g,p,figure,panel,source+'_'+str(flag))
 frame(ax);ax.set_xlim(-.62,1.62);ax.set_xticks([0,1],['SKEMPI2','AB-Bind'])
def homology(ax,t,figure,panel,label):
 for i,b in enumerate(bins):
  g=t[t.homology_bin==b]
  for flag in [False,True]:points(ax,g[g.sampled==flag],i,COL[flag],figure,panel,jit=.20)
  box(ax,g.SPCC,i,INK,.5);mean(ax,g,i,figure,panel,b);counts.append(dict(figure=figure,panel=panel,bin=b,points=len(g),n=int(g.n.sum())))
 frame(ax);ax.set_xlim(-.6,5.6);ax.set_xticks(range(6),binlabels,rotation=35,ha='right',rotation_mode='anchor');ax.set_xlabel(label,labelpad=2)
def legend(ax,loc,anchor):
 leg=ax.legend(handles=[Line2D([],[],marker='o',linestyle='none',markersize=4,color=BLUE,label='Not sampled'),Line2D([],[],marker='o',linestyle='none',markersize=4,color=ORANGE,label='Sampled')],loc=loc,bbox_to_anchor=anchor,ncol=1,frameon=False,handlelength=.8,handletextpad=.5,borderaxespad=0,borderpad=.15,labelspacing=.4)
 ax.figure.canvas.draw();box=leg.get_window_extent(ax.figure.canvas.get_renderer())
 assert ax.bbox.contains(box.x0,box.y0) and ax.bbox.contains(box.x1,box.y1)
 # A legend may occupy only genuine blank plot space, without hiding any data point.
 for collection in ax.collections:
  offsets=np.asarray(collection.get_offsets());centres=ax.transData.transform(offsets)
  if len(centres):assert not any(box.padded(3).contains(x,y) for x,y in centres),'Legend covers a data point'
 return leg
def save(fig,name,axes,letters,groups):
 require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=letters,row_groups=groups,column_groups=[],require_panel_labels=True,json_out=Q/(name+'_alignment.json'))
 fig.canvas.draw()
 for text in fig.findobj(matplotlib.text.Text):
  if text.get_text():assert text.get_color()=='black' or text.get_color()=='#000000';assert text.get_fontsize()>=7.5
 for ext in ['pdf','svg','png']:fig.savefig(F/(name+'.'+ext),dpi=600)
 plt.close(fig)

# Two complementary new main-text panels: reference-complex exposure, then mutation-chain homology.
name='Figure3_generalization_panels';fig,axs=fig_axes(180,68,[(14,9,73,44),(102,9,73,44)],['d','e'])
exposures(axs[0],sc,name,'d');homology(axs[1],mp,name,'e','Mutation-bearing chain identity (%)');legend(axs[0],'lower right',(.97,.04))
legend(axs[1],'lower left',(.04,.04))
save(fig,name,axs,['d','e'],[['d','e']])

# Preset sparse bins remain visible; stronger chain-exposure restrictions and source differences are supplementary.
name='Supplement_generalization';fig,axs=fig_axes(180,140,[(14,10,73,45),(102,10,73,45),(14,83,73,45),(102,83,73,45)],list('abcd'))
homology(axs[0],cp,name,'a','Maximum chain identity (%)')
cx=read(A/'complex_homology.csv')[['context','any_exact_sampled','all_exact_sampled']];t=cp.merge(cx,on='context',validate='one_to_one')
cat=np.where(t.all_exact_sampled,'All',np.where(t.any_exact_sampled,'Some','None'))
for i,(lab,col) in enumerate([('None',BLUE),('Some','#8061A2'),('All',ORANGE)]):
 g=t[cat==lab];points(axs[1],g,i,col,name,'b');box(axs[1],g.SPCC,i,col);mean(axs[1],g,i,name,'b',lab)
frame(axs[1]);axs[1].set_xlim(-.55,2.55);axs[1].set_xticks([0,1,2],['None','Some','All']);axs[1].set_xlabel('Chains sampled',labelpad=2)
exposures(axs[2],mc[mc.mutated_chain_count==1],name,'c')
eff=read(A/'source_exposure_differences.csv');eff=eff[eff.definition=='same_input_sampled'].set_index('scope');ax=axs[3]
for i,s in enumerate(['Pooled','SKEMPI2','AB-Bind']):
 row=eff.loc[s];finite=np.isfinite(row.CI_low)
 if finite:ax.plot([row.CI_low,row.CI_high],[i,i],c=BLUE,lw=1)
 ax.scatter([row.difference],[i],s=24,facecolors=BLUE if finite else 'white',edgecolors=BLUE,linewidth=.9,zorder=3)
ax.axvline(0,color='#B6BEC6',lw=.7);ax.set_yticks(range(3),['Pooled','SKEMPI2','AB-Bind']);ax.set_ylim(2.65,-.65);ax.set_xlim(-.26,.16);ax.set_xticks([-.2,0,.1]);ax.set_xlabel('ΔSPCC\n(sampled − not sampled)',labelpad=3);ax.spines[['top','right']].set_visible(False)
legend(axs[0],'upper left',(.04,.96));save(fig,name,axs,list('abcd'),[['a','b'],['c','d']])

# Former main-panel f is now supplementary only, with all explanatory text in the caption.
name='Supplement_paired_gain';fig,axs=fig_axes(180,124,[(34,9,141,35),(34,66,55,44),(120,66,55,44)],list('abc'))
bg=read(old/'paired_analysis/paired_backgrounds.csv');summary=read(old/'paired_analysis/paired_summary.csv');primary=summary[(summary.scope=='All')&(summary.weighting=='observation')].set_index('contrast')
cols=['Full_minus_FG','Full_minus_I'];clrs=[BLUE,ORANGE]
for i,(col,c) in enumerate(zip(cols,clrs)):
 vals=bg[col].to_numpy();j=rng.uniform(-.15,.15,len(vals));axs[0].scatter(vals,i+j,s=6,c=c,alpha=.38,edgecolors='none');box(axs[0],vals,i,c,.35,True)
 row=primary.loc[col];axs[0].plot([row.CI_low,row.CI_high],[i+.28,i+.28],c='black',lw=1);axs[0].scatter([row.difference],[i+.28],marker='D',s=20,c='black',edgecolors='white',linewidths=.3,zorder=5)
 for k,(v,ident) in enumerate(zip(vals,bg.background)):marks.append(dict(figure=name,panel='a',unit=ident,value=v,n=int(bg.iloc[k].n),x=float(v),area=6))
axs[0].set(xlim=(-2.06,2.06),ylim=(1.58,-.45),yticks=[0,1],yticklabels=['Full − (F + G)','Full − I'],xticks=[-2,-1,0,1,2],xlabel='ΔSPCC');axs[0].axvline(0,color='#B6BEC6',lw=.6)
for ax in axs[1:]:ax.texts[0].set_x(-.12*141/55)
for ax in axs[1:]:ax.axvline(0,color='#B6BEC6',lw=.6);ax.spines[['top','right']].set_visible(False);ax.set_xlabel('ΔSPCC',labelpad=2)
def forest(ax,groups):
 for i,(label,df) in enumerate(groups):
  dd=df.set_index('contrast')
  for k,(col,c) in enumerate(zip(cols,clrs)):
   r=dd.loc[col];y=i+(k-.5)*.20
   if np.isfinite(r.CI_low):ax.plot([r.CI_low,r.CI_high],[y,y],c=c,lw=1)
   ax.scatter([r.difference],[y],s=18,c=c,zorder=4)
 ax.set_yticks(range(len(groups)),[x[0] for x in groups]);ax.set_ylim(len(groups)-.45,-.55);ax.set_xlim(-.10,.23);ax.set_xticks([-.1,0,.1,.2])
forest(axs[1],[(s,summary[(summary.scope==s)&(summary.weighting=='observation')]) for s in ['All','SKEMPI2','AB-Bind']])
rel=read(old/'paired_analysis/related_block_summary.csv')
forest(axs[2],[('Background',summary[(summary.scope=='All')&(summary.weighting=='background')]),('Complex',summary[(summary.scope=='All')&(summary.weighting=='context')]),('Related blocks',rel[(rel.scope=='All')&(rel.weighting=='observation')])])
fig.legend(handles=[Line2D([],[],marker='o',linestyle='none',markersize=4,color=BLUE,label='Full − (F + G)'),Line2D([],[],marker='o',linestyle='none',markersize=4,color=ORANGE,label='Full − I')],loc='lower center',bbox_to_anchor=(.5,-.003),ncol=2,frameon=False)
save(fig,name,axs,list('abc'),[['b','c']])
pd.DataFrame(marks).to_csv(Q/'all_plotted_points.csv',index=False);pd.DataFrame(means).to_csv(Q/'all_plotted_means.csv',index=False);pd.DataFrame(counts).to_csv(Q/'homology_plot_counts.csv',index=False)
(Q/'plot_receipt.json').write_text(json.dumps(dict(all_points=True,point_count=len(marks),new_figure_min_font_pt=7.5,explanatory_titles=False,grey_text=False,backend='matplotlib',jitter_seed=20261028,main_panels=['Figure3d','Figure3e'],Figure4f='supplementary_only'),indent=2))
print('plots complete',len(marks),'points')
