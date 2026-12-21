"""Plot fresh UV curves. See ctns.gaussian for the equations."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import LogLocator
import numpy as np

base = Path(__file__).resolve().parent
with (base/"data/figure1.csv").open() as f:
    rows = list(csv.DictReader(f))
data = {k:np.array([float(x[k]) for x in rows]) for k in rows[0]}
blue, orange, gray = "#115FA1", "#C7500A", "#53687B"
mpl.rcParams.update({"font.family":"STIXGeneral", "mathtext.fontset":"stix",
                     "axes.linewidth":.62, "pdf.fonttype":42, "font.size":8.4})
fig = plt.figure(figsize=(246/72,102/72))
a = fig.add_axes((28/246,22/102,86/246,66/102))
b = fig.add_axes((153/246,22/102,89.5/246,66/102))
for ax, title in [(a,"(a)  Mode variance"),(b,"(b)  Excess energy")]:
    ax.set_title(title, loc="left", pad=3.4, fontsize=8.6)
    ax.set(xscale="log",yscale="log")
    ax.set_xlabel(r"$\sqrt{q_i}/\Lambda$", labelpad=.2)
    ax.tick_params(direction="in",labelsize=7.6,pad=2,length=2.2,width=.55,top=True,right=True)
    ax.minorticks_off()
    ax.xaxis.set_minor_locator(LogLocator(base=10,subs=(2,5)))
    ax.tick_params(which="minor",direction="in",length=1.2,top=True)
a.set(xlim=(.075,13.5),ylim=(.064,11))
a.set_xticks([.1,1,10],["0.1","1","10"])
a.set_yticks([.1,1,10],["0.1","1","10"])
a.set_ylabel(r"$2\Lambda\,\mathrm{Var}(\phi_i)$",labelpad=1.8)
a.axhspan(.064,1,facecolor="#f1f4f7",zorder=0)
a.axhline(1,color=gray,lw=.78,ls=(0,(2.5,2.2)))
a.plot(data["k_a"],data["regulated"],color=blue,lw=1.28)
a.plot(data["k_a"],data["unregulated"],color=orange,lw=1.13,ls="--")
a.text(.102,.75,"Bound",va="top",color=gray,fontsize=7.1)
a.text(10.7,3.25,"Regulated",ha="right",color=blue,fontsize=7.4)
a.text(.105,.115,"Unregulated",color=orange,fontsize=7.4)
b.set(xlim=(.7,140),ylim=(4.5e-13,1.95e-2))
b.set_xticks([1,10,100],["1","10","100"])
b.set_yticks([1e-12,1e-9,1e-6,1e-3])
b.plot(data["k_b"],data["half"],color=orange,lw=1.12,ls="--")
b.plot(data["k_b"],data["matched"],color=blue,lw=1.28)
b.text(114,5e-4,r"$w=\frac{1}{4}\Lambda(\Lambda^2-\mu^2)$",
       ha="right",va="top",color=orange,fontsize=7.4)
b.text(.91,1.25e-11,r"$w=\frac{1}{2}\Lambda(\Lambda^2-\mu^2)$",
       va="center",color=blue,fontsize=7.4)
fig.savefig(base/"figures/figure1.pdf",metadata={"CreationDate":None})
plt.close(fig)
