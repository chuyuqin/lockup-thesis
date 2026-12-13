"""Reproduce thesis charts from the stored repository inputs; never downloads data.
Usage: PYTHONPATH=/tmp/lockup-review-deps python explain_thesis.py /path/to/lockup-thesis
Charts are descriptive, use estimated event dates, and are not causal estimates.
"""
from pathlib import Path
import sys, tempfile, shutil, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

repo=Path(sys.argv[1]).resolve()
out=Path(__file__).resolve().parent
scratch=Path(tempfile.mkdtemp(prefix='thesis-explanation-'))
shutil.copytree(repo/'data',scratch/'data')
shutil.copy(repo/'strategy_config.json',scratch/'strategy_config.json')
sys.path.insert(0,str(repo))
ns={'__file__':str(scratch/'build_tracker.py'),'__name__':'research_explanation'}
exec(compile((repo/'build_tracker.py').read_text(),str(repo/'build_tracker.py'),'exec'),ns)
e=ns['closed'].copy()
e['sag_rank']=e.sag.rank();e['bounce_rank']=e['pop'].rank()
e['group_label']=pd.qcut(e.sag,3,labels=['Biggest earlier decline','Middle','Smallest decline / rise'])
e.drop(columns=['path']).to_csv(out/'event-observations.csv',index=False)
corr=e.sag_rank.corr(e.bounce_rank)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#334155','text.color':'#172033','axes.titleweight':'bold','figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','grid.color':'#e2e8f0'})
blue='#2563eb';orange='#c76b2b';gray='#64748b'
foot=f"Stored prices through {ns['iso'](ns['last_day'])} · {len(e)} completed events · {int((e.lockup_source=='180-day rule (verify)').sum())} dates estimated as IPO +180 days.\nReturns subtract beta × QQQ; descriptive in-sample results, before trading costs."
fig,ax=plt.subplots(1,2,figsize=(12,4.8),gridspec_kw={'width_ratios':[.9,1.5]})
means=[e.sag.mean()*100,e['pop'].mean()*100]
bars=ax[0].bar(['Earlier window\nDays −60 to −16','Event window\nDays −1 to +2'],means,color=[orange,blue],width=.55)
ax[0].axhline(0,color=gray,linewidth=.8);ax[0].set_ylim(-9,8);ax[0].yaxis.set_major_formatter(PercentFormatter(100));ax[0].set_title('Average across events',loc='left',pad=20)
for b,v in zip(bars,means):ax[0].text(b.get_x()+b.get_width()/2,v+(.4 if v>=0 else -.5),f'{v:+.2f}%',ha='center',va='bottom' if v>=0 else 'top',weight='bold',fontsize=13)
x=e['pop']*100
ax[1].hist(x,bins=np.arange(-45,66,5),color=blue,alpha=.75,edgecolor='white');ax[1].axvline(0,color=gray,linewidth=1);ax[1].axvline(x.mean(),color=orange,linestyle='--',label=f'Mean {x.mean():+.2f}%')
ax[1].set_title(f'Individual event-window outcomes · {(x>0).sum()}/{len(x)} positive',loc='left',pad=20);ax[1].set_xlabel('Cumulative beta-adjusted return, days −1 to +2');ax[1].set_ylabel('Number of events');ax[1].xaxis.set_major_formatter(PercentFormatter(100));ax[1].legend(frameon=False);ax[1].grid(axis='y',alpha=.4)
fig.suptitle('Earlier weakness, then a short rebound?',x=.07,ha='left',fontsize=19,weight='bold');fig.text(.07,.02,foot,fontsize=9,color=gray);fig.subplots_adjust(top=.78,bottom=.25,left=.07,right=.98,wspace=.34);fig.savefig(out/'event-pattern.png',dpi=180);plt.close(fig)
fig,ax=plt.subplots(1,2,figsize=(12,5.1),gridspec_kw={'width_ratios':[1,1.35]})
g=e.groupby('group_label',observed=True).agg(bounce=('pop','mean'),n=('pop','count'))
bars=ax[0].bar(np.arange(3),g.bounce*100,color=blue,width=.58)
ax[0].set_xticks(range(3),['Biggest\nearlier decline','Middle','Smallest decline\nor earlier rise']);ax[0].set_ylim(0,9);ax[0].yaxis.set_major_formatter(PercentFormatter(100));ax[0].set_ylabel('Average event-window rebound');ax[0].set_title('Three groups of 32 events',loc='left',pad=20)
for b,v,n in zip(bars,g.bounce*100,g.n):ax[0].text(b.get_x()+b.get_width()/2,v+.2,f'{v:.2f}%\nn={n}',ha='center',fontsize=11,weight='bold')
ax[1].scatter(e.sag*100,e['pop']*100,s=28,color=blue,alpha=.65)
ax[1].axvline(0,color=gray,linewidth=.7);ax[1].axhline(0,color=gray,linewidth=.7);ax[1].xaxis.set_major_formatter(PercentFormatter(100));ax[1].yaxis.set_major_formatter(PercentFormatter(100));ax[1].set_xlabel('Earlier beta-adjusted return · days −60 to −16\nMore negative = bigger prior decline');ax[1].set_ylabel('Event-window rebound · days −1 to +2');ax[1].set_title(f'Each dot is one event · rank correlation {corr:.3f}',loc='left',pad=20);ax[1].grid(alpha=.3)
fig.suptitle('Group averages look different; individual outcomes vary widely',x=.07,ha='left',fontsize=17,weight='bold');fig.text(.07,.02,foot,fontsize=9,color=gray);fig.subplots_adjust(top=.77,bottom=.27,left=.07,right=.98,wspace=.34);fig.savefig(out/'decline-vs-bounce.png',dpi=180);plt.close(fig)
# Actual stock + QQQ example with beta exactly as estimated by the trading code.
r=e[e.ticker=='CBRS'].iloc[0]
t=next(t for t in ns['research'] if t['ric']==r.ric)
px=ns['px'];idx=px.index[(px.index>=t['entry'])&(px.index<=t['exit'])]
stock=px.loc[idx,r.ric];qqq=px.loc[idx,ns['HEDGE']]
beta=t['beta'];sp=(stock.iloc[-1]/stock.iloc[0]-1);qp=(qqq.iloc[-1]/qqq.iloc[0]-1)
example={'ticker':r.ticker,'event_date':r.day0,'entry':str(t['entry'].date()),'exit':str(t['exit'].date()),'beta':beta,'stock_entry':float(stock.iloc[0]),'stock_exit':float(stock.iloc[-1]),'qqq_entry':float(qqq.iloc[0]),'qqq_exit':float(qqq.iloc[-1]),'stock_return':sp,'qqq_return':qp,'stock_profit_per_1000':1000*sp,'qqq_short_profit_per_1000_stock':-1000*beta*qp,'hedged_gross_profit_per_1000_stock':1000*(sp-beta*qp),'hedged_net_return':r.trade_net}
summary={'n':len(e),'estimated_dates':int((e.lockup_source=='180-day rule (verify)').sum()),'rank_correlation':corr,'avg_sag':e.sag.mean(),'avg_pop':e['pop'].mean(),'positive_events':int((e['pop']>0).sum()),'median_pop':e['pop'].median(),'bins':g.reset_index().to_dict('records'),'example':example}
(out/'summary.json').write_text(json.dumps(summary,indent=2,default=float))
print(json.dumps(summary,indent=2,default=float))
