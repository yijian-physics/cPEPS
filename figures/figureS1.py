"""Draw the two-parameter sphere spectrum in Fig. S1 from the measured gaps.

Run with Python and Matplotlib from any directory. The plotting conventions
and level offsets follow the sphere panel of Fig. 2.
"""
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

base=Path(__file__).resolve().parent
ink, pale = '#131C29', '#D6E0E8'
with (base/'figureS1.csv').open(encoding='utf-8',newline='') as file:
    data = list(csv.DictReader(file))
assert len(data) == 38
assert all(sum(row["parity"]==p for row in data)==19 for p in ("even","odd"))
assert len({(r['J'],r['parity'],r['rank']) for r in data})==len(data)
assert all(0<float(row['fixed'])<6 and float(row['fixed_se'])>=0 for row in data)

mpl.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix',
    'font.size':8,'axes.labelsize':8.4,'axes.titlesize':9,'axes.titlepad':7,
    'xtick.labelsize':7.2,'ytick.labelsize':7.2,'axes.labelcolor':ink,
    'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':ink,
    'axes.linewidth':.62,'xtick.major.width':.5,'ytick.major.width':.5,
    'xtick.major.size':2.4,'ytick.major.size':2.4,'axes.labelpad':1.9,
    'legend.frameon':False,'legend.borderaxespad':.15,'legend.handlelength':1.3,
    'legend.handletextpad':.24,'legend.columnspacing':.78,'legend.labelspacing':.32,
    'pdf.fonttype':42,'ps.fonttype':42,'pdf.compression':9})

# Axes use the same range and order of spin sectors as Fig. 2(a).
fig=plt.figure(figsize=(268/72,189/72))
a=fig.add_axes((23/268,27/189,238/268,158/189))
a.grid(axis='y',lw=.39,color=pale)
a.set_axisbelow(True)
a.tick_params(direction='in',top=False,right=True,pad=2.2)
a.set_xlim(-.62,11.04)
a.set_ylim(0,7.29)
a.set_xticks(list(range(6))+[6.4+i for i in range(5)],labels=list(range(6))+list(range(5)))
a.set_yticks(range(7))
a.set_xlabel('Angular momentum  $J$')
a.set_ylabel(r'Scaled gap  $3G_a/G_T$')
a.axvspan(5.7,11.1,color='#f6f8fb',zorder=-3)
a.axvline(5.7,color='#a3b4c5',lw=.45)
for x,h in [(2.50,"Odd"),(8.37,"Even")]:
    a.text(x,6.98,h,ha='center',va='center',fontsize=8.15)
styles={'sigma':('#1059A4','o',r'$\sigma$'),"sigma'":('#B52972','s',r"$\sigma'$"),
        'odd2':('#078074','^',r'$\sigma_2$'),'odd3':('#8050B3','D',r'$\sigma_3$'),
        'epsilon':('#D95012','o',r'$\epsilon$'),"epsilon'":('#61841A','v',r"$\epsilon'$"),
        'T':('#1999B7','s',r'$T$'),"T'":('#972C30','P',r"$T'$"),'C':('#C18402','D',r'$C$')}
for key,x in zip(styles,[.05,1.54,3.1,4.66,6.23,7.26,8.30,9.36,10.46]):
    col,m,label=styles[key]
    a.plot(x-.18,6.49,marker=m,ms=3.45,c=col,mew=.35)
    a.text(x+.003,6.48,label,color=col,fontsize=8.6,ha='left',va='center')
assert len(data)==38 and {r['parent'] for r in data if int(r['depth'])==0}==styles.keys()
def plot_level(ax,x,y,s,ref,col,m,w):
    ax.plot([x-w,x+w],[ref,ref],c=ink,lw=.82,zorder=2,solid_capstyle='butt')
    ax.plot([x,x],[ref,y],c=col,lw=.64,zorder=3)
    ax.errorbar(x,y,yerr=s,c=col,fmt='none',elinewidth=.64,capsize=1.03,capthick=.55,zorder=4)
    ax.plot(x,y,marker=m,ms=3.78,markeredgecolor='white',markeredgewidth=.35,c=col,zorder=5)
for r in data:
    even=r['parity']=='even'
    J,rank=int(r['J']),int(r['rank'])
    x=J+6.4*even
    pair=even and (J,rank) in [(2,4),(2,5),(4,1),(4,2)]
    if pair:x+=(-.22 if (J,rank) in [(2,4),(4,1)] else .22)
    ref,y,err=[float(r[k]) for k in ('CFT','fixed','fixed_se')]
    col,m,_=styles[r['parent']]
    plot_level(a,x,y,err,ref,col,m,.207 if pair else .334)
for key,x,y in [('sigma',.58,.56),("sigma'",.08,5.83),('odd2',2.08,3.77),('odd3',3.51,4.34),
                ('epsilon',7.,1.44),("epsilon'",6.42,4.25),('T',9.04,3.),("T'",9.24,5.66),('C',10.58,4.60)]:
    col,m,label=styles[key]
    a.text(x,y,label,color=col,fontsize=8.75,ha='center',va='center')

fig.savefig(base/'figureS1.pdf', metadata={'Title':'Sphere spectrum with a two-parameter vacuum at R = 3', 'CreationDate':None})
plt.close(fig)
