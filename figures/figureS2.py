"""Recreate Fig. S2 with the recorded finite-width spectrum at R = 3.

Run with Python and Matplotlib from any directory. The columns value, se,
and ref are the scaled gap, its error and the CFT prediction. K and D give
the maximum grade and degree, and rank counts derivatives within the family.
"""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

base = Path(__file__).resolve().parent
with (base / 'figureS2.csv').open(encoding='utf-8', newline='') as file:
    levels = list(csv.DictReader(file))
assert len(levels) == len({row['name'] for row in levels}) == 14
assert all(float(row['se']) >= 0 for row in levels)
assert all(int(row['K']) == (19 if row['spin']=='3' else
           22 if row['name']=='sig22' else 23) for row in levels)

ink, pale = '#131C29', '#D6E0E8'
mpl.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 8,
    'axes.labelsize': 8.4, 'xtick.labelsize': 7.2, 'ytick.labelsize': 7.2,
    'axes.labelcolor':ink, 'text.color':ink, 'xtick.color':ink, 'ytick.color':ink,
    'axes.edgecolor':ink, 'axes.linewidth':.62, 'xtick.major.width':.5,
    'ytick.major.width':.5, 'xtick.major.size':2.4, 'ytick.major.size':2.4,
    'axes.labelpad':1.9, 'pdf.fonttype':42, 'ps.fonttype':42, 'pdf.compression':9
})
fig = plt.figure(figsize=(268/72,176/72))
ax = fig.add_axes((23/268,27/176,238/268,145/176))
ax.set_axisbelow(True)
ax.grid(axis='y', lw=.39, color=pale)
ax.tick_params(direction='in', top=False, right=True, pad=2.2)
ax.set_xlim(-.62,8.02)
ax.set_ylim(0,5.91)
ax.set_xticks([0,1,2,3,4.4,5.4,6.4,7.4], labels=[0,1,2,3]*2)
ax.set_yticks(range(6))
ax.set_xlabel('Angular momentum  $J$')
ax.set_ylabel(r'Scaled gap  $3G_a/G_T$')
ax.axvspan(3.7,8.03,color='#f6f8fb',zorder=-3)
ax.axvline(3.7,color='#a3b4c5',lw=.45)
styles = {
    'sigma': ('#1059A4','o',r'$\sigma$'),
    'epsilon': ('#D95012','o',r'$\epsilon$'),
    'T': ('#1999B7','s',r'$T$')
}
for x,h in [(1.5,"Odd"),(5.9,"Even")]:
    ax.text(x,5.62,h,ha='center',va='center',fontsize=8.15)
for key,x in [('sigma',1.5),('epsilon',5.22),('T',6.58)]:
    col,marker,label=styles[key]
    ax.plot(x-.115,5.245,marker=marker,ms=3.45,c=col,mew=.35)
    ax.text(x+.06,5.24,label,color=col,fontsize=8.6,ha='left',va='center')
for row in levels:
    key=row['family']
    col,marker,label = styles[key]
    x = int(row['spin']) + (0 if key=='sigma' else 4.4)
    y,err,ref = (float(row[k]) for k in ['value','se','ref'])
    ax.plot([x-.304,x+.304],[ref,ref],c=ink,lw=.82,zorder=2,solid_capstyle='butt')
    ax.plot([x,x],[ref,y],c=col,lw=.64,zorder=3)
    ax.errorbar(x,y,yerr=err,c=col,fmt='none',elinewidth=.64,
                capsize=1.03,capthick=.55,zorder=4)
    ax.plot(x,y,marker=marker,ms=3.78,markeredgecolor='white',markeredgewidth=.35,
            c=col,zorder=5)
    if row['rank']=='0':
        ax.text(x+.48,y+.04,label,color=col,fontsize=8.75,ha='center',va='center')
fig.savefig(base/'figureS2.pdf',
            metadata={'Title':'Ising multiplets from auxiliary-field sampling on the R = 3 sphere',
                      'CreationDate': None})
plt.close(fig)
