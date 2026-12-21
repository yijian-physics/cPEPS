"""Rebuild Figure 2 of the cTNS Letter. Panel (a) is the original v1 plot."""
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
root = Path(__file__).resolve().parent
base = root / 'data'
blue,orange,green,purple='#115FA1','#C7500A','#007463','#795089'
ink,slate,pale='#131C29','#53687B','#D6E0E8'
def rows(name):
    with (base/name).open() as f:return list(csv.DictReader(f))
mpl.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix',
    'font.size':8,'axes.labelsize':8.4,'axes.titlesize':9,'axes.titlepad':7,
    'xtick.labelsize':7.2,'ytick.labelsize':7.2,'axes.labelcolor':ink,
    'text.color':ink,'xtick.color':ink,'ytick.color':ink,'axes.edgecolor':ink,
    'axes.linewidth':.62,'xtick.major.width':.5,'ytick.major.width':.5,
    'xtick.major.size':2.4,'ytick.major.size':2.4,'axes.labelpad':1.9,
    'legend.frameon':False,'legend.borderaxespad':.15,'legend.handlelength':1.3,
    'legend.handletextpad':.24,'legend.columnspacing':.78,'legend.labelspacing':.32,
    'pdf.fonttype':42,'ps.fonttype':42,'pdf.compression':9})
import json
fig=plt.figure(figsize=(7.02,2.78))
def axis(x,w):
    a=fig.add_axes((x,.142,w,.753))
    a.grid(axis='y',lw=.39,color=pale)
    a.set_axisbelow(True)
    a.tick_params(direction='in',top=False,right=True,pad=2.2)
    return a
a=axis(.043,.333)
a.set_title(r'(a)  Sphere, $R=3$',loc='left',pad=5.7,fontsize=9.25)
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
    a.plot(x-.225,6.49,marker=m,ms=3.45,c=col,mew=.35)
    a.text(x+.003,6.48,label,color=col,fontsize=8.6,ha='left',va='center')
data=rows('tower.csv')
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
    ref,y,err=[float(r[k]) for k in ('CFT','dimension','sampling_se')]
    col,m,_=styles[r['parent']]
    plot_level(a,x,y,err,ref,col,m,.207 if pair else .334)
for key,x,y in [('sigma',.68,.56),("sigma'",.065,5.82),('odd2',2.08,3.77),('odd3',3.51,4.34),
                ('epsilon',7.,1.44),("epsilon'",6.42,4.25),('T',9.04,3.),("T'",9.24,5.66),('C',10.58,4.60)]:
    col,m,label=styles[key]
    a.text(x,y,label,color=col,fontsize=8.75,ha='center',va='center')
F = json.loads((base/'fidelity.json').read_text())['joint']['F']
a.text(.76,.080,r'$F_0\gtrsim %.4f\%%$'%(100*F),transform=a.transAxes,
       ha='center',va='center',fontsize=7.6,color=ink,
       bbox={'boxstyle':'square,pad=.10','fc':'#f6f8fb','ec':'none'})

# (b) The independent local masses carry inverse jackknife variance weights.
sph = rows('sphere_K17.csv')
R, m, se = np.array([[float(v[k]) for k in ('R','mass','mass_se')] for v in sph]).T
assert np.array_equal(R,[2,2.5,3,3.5,4]) and all(v['K']=='17' for v in sph)
assert [int(v['N']) for v in sph] == [65536]*4+[131072]
x = R**-2
X = np.column_stack((np.ones_like(x),x))

def weighted_fit(indices):
    # Use absolute sampling errors. No residual rescaling.
    A = X[indices]/se[indices,None]
    y = m[indices]/se[indices]
    cov = np.linalg.inv(A.T @ A)
    beta = cov @ (A.T @ y)
    chisq = float(np.sum((A@beta-y)**2))
    return beta, cov, chisq

fitted = np.ones(5, dtype=bool)
beta, cov, chisq = weighted_fit(fitted)
err = np.sqrt(np.diag(cov))
dof = int(sum(fitted))-2
summary = dict(radii=R[fitted].tolist(), M=beta[0], c=beta[1], M_se=err[0],
               c_se=err[1], covariance=cov.tolist(), chi2=chisq, dof=dof,
               torus_m=beta[0], torus_m_se=err[0])
(root/'fit.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))

def valerr(value, error, digits):
    return f'{value:.{digits}f}({int(round(error*10**digits))})'

b = axis(.452,.232)
b.set_title(r'(b)  Sphere mass calibration',loc='left',pad=5.7,fontsize=9.25)
b.set_xlim(-.009,.268)
b.set_ylim(.2135,.2601)
b.set_xticks([0,.05,.10,.15,.20,.25], labels=['0','.05','.10','.15','.20','.25'])
b.set_yticks([.22,.23,.24,.25,.26])
b.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
b.set_xlabel(r'$1/R^2$')
b.set_ylabel(r'Pseudocritical mass  $m_\sigma$')
grid = np.linspace(0,.25,201)
D = np.column_stack((np.ones_like(grid),grid))
mean = D @ beta
band = np.sqrt(np.sum((D @ cov)*D, axis=1))
b.fill_between(grid,mean-band,mean+band,color=blue,alpha=.21,lw=0,zorder=2)
b.plot(grid,mean,color=blue,lw=.94,zorder=3)
b.axvline(0,color='#9badbe',lw=.5,ls=(0,(2.2,2)),zorder=0)
for i,rad in enumerate(R):
    b.errorbar(x[i],m[i],se[i],color=blue,fmt='none',elinewidth=.75,capthick=.67,
               capsize=1.9,zorder=4)
    b.plot(x[i],m[i],marker='o',c=blue,ms=3.75,ls='none',
           mfc=blue if fitted[i] else 'white',mec='white' if fitted[i] else blue,
           mew=.36 if fitted[i] else .93,zorder=5)
    b.annotate(r'$R=%g$'%rad,(x[i],m[i]),xytext=((5,-3.7) if rad==4 else (-5,4.5)),textcoords='offset points',
               ha='left' if rad==4 else 'right',va='top' if rad==4 else 'bottom',
               color=ink,fontsize=7.25)
b.text(.074,.899,r'$m_\sigma=m_\infty+c/R^2$',transform=b.transAxes,
       ha='left',va='center',color=ink,fontsize=8.1)
b.text(.93,.173,r'$m_\infty='+valerr(beta[0],err[0],5)+'$',transform=b.transAxes,
       ha='right',va='center',color=blue,fontsize=8.1)
b.text(.93,.084,r'$c='+valerr(beta[1],err[1],4)+'$',transform=b.transAxes,
       ha='right',va='center',color=blue,fontsize=8.1)

# (c) Match spectra by momentum, parity and energy rank. The shared lowest
# odd level at zero momentum sets the normalization in each calculation.
tor = rows('torus_comparison.csv')
sectors = [(0,0),(1,0),(1,1),(2,0),(2,1),(2,2)]
def level_key(r):
    return (int(r['nx']), int(r['ny'])), r['parity'], int(r['rank'])
lat = {level_key(v):float(v['Eb_over_v']) for v in rows('lattice.csv')}
unit = lat[((0,0),'odd',1)]
assert len(tor)==len(lat)==25 and set(map(level_key,tor))==lat.keys()
assert {k[0] for k in lat}==set(sectors)
assert all(float(v['R'])==2 and int(v['K'])==17 and int(v['N'])==65536 for v in tor)
assert all(abs(float(v['m'])-beta[0]) < 1.e-12 for v in tor)

c = axis(.746,.244)
c.set_title(r'(c)  Square torus, $R=2$',loc='left',pad=5.7,fontsize=9.25)
c.set_xlim(-.53,5.53)
c.set_ylim(0.,19.3)
c.set_yticks(range(0,19,3))
c.set_xticks(range(6),labels=[f'({i},{j})' for i,j in sectors])
c.set_xlabel(r'Momentum index  $\mathbf{n}$')
c.set_ylabel(r'Gap ratio  $G_a/G_-$')
for j in (1,3,5):
    c.axvspan(j-.5,j+.53 if j==5 else j+.5,ymax=18/19.3,color='#f6f8fb',lw=0,zorder=-3)
symbols = {'odd':'o','even':'s'}
# Offsets are purely horizontal. They keep close markers and their lattice
# reference ticks distinct, including the three close even levels at (0,0).
offsets = {
    ((0,0),'even',2):-.312, ((0,0),'even',3):0., ((0,0),'even',4):.312,
    ((0,0),'odd',3):-.19,   ((0,0),'even',5):.19,
    ((1,0),'even',2):-.18,  ((1,0),'even',3):.18,
    ((1,1),'odd',2):.18,    ((1,1),'even',2):-.18,
    ((2,0),'odd',1):-.18,   ((2,0),'even',1):.18,
    ((2,1),'odd',1):-.18,   ((2,1),'even',1):.18,
}
for row in tor:
    key = level_key(row)
    n, parity, rank = key
    ref = lat[key]/unit
    value, error = float(row['G17']),float(row['se'])
    assert abs(ref-float(row['lattice']))<1e-10
    xpos = sectors.index(n) + offsets.get(key,0.)
    plot_level(c,xpos,value,error,ref,green,symbols[parity],.142 if key in offsets else .23)
for x0,label in [(.086,'Odd'),(.365,'Even'),(.675,'Lattice')]:
    y0 = .969
    if label=='Lattice':
        c.plot([x0-.035,x0+.035],[y0,y0],transform=c.transAxes,
               c=ink,lw=.88,solid_capstyle='butt')
    else:
        c.plot(x0,y0,transform=c.transAxes,marker=symbols[label.lower()],
               ms=3.78,c=green,markeredgecolor='white',markeredgewidth=.35)
    c.text(x0+.054,y0,label,transform=c.transAxes,va='center',ha='left',fontsize=7.65)
F_tor = json.loads((base/'fidelity_torus.json').read_text())['joint']['F']
c.text(.704,.080,r'$F_0\gtrsim %.4f\%%$'%(100*F_tor),transform=c.transAxes,
       ha='center',va='center',fontsize=7.6,color=ink)

output = root/'figures'/'figure2.pdf'
output.parent.mkdir(exist_ok=True)
fig.savefig(output,metadata={'Title':'Ising spectra and sphere mass calibration','CreationDate':None})
plt.close(fig)
