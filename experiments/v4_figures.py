"""English figures for V4. Error bars use search blocks unless stated otherwise."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.v4_convergence_report import COLORS, save, sd_curve

NAMES=("Full GEPA","Global random","Local random","No diagnostics","Latest parent","Last candidate")
COLORS=(*COLORS,"#333333")


def draw(rows, outcomes, contrasts, z, arms, seeds):
    def done(fig,name,title):
        fig.suptitle(title,fontsize=11)
        fig.tight_layout(rect=(0,0,1,.92))
        save(fig,name)
    def xy(ax,y,x=None):
        ax.set_ylabel(y)
        if x: ax.set_xlabel(x)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
    def avg(ax, values, labels, cols):
        x=np.arange(len(values))
        m=np.mean(values,axis=1)
        s=np.std(values,axis=1,ddof=1)
        for i,(p,b,c) in enumerate(zip(m,s,cols,strict=True)):
            ax.errorbar(i,p,yerr=b,capsize=5,fmt="o",color=c,label=labels[i])
            ax.scatter([i-.12,i,i+.12],values[i],s=12,color=c,alpha=.6)
        ax.set_xticks(x,labels,rotation=20,ha="right")
    def final(method):
        return outcomes[method,40,40]["search_blocks"]
    actual={m:[next(r for r in rows if (r["epochs"],r["method"],r["search_seed"])==(40,m,s)) for s in seeds]
            for m in arms[:-1]}
    full=actual[arms[0]]
    val=lambda r: r["best_accuracy_pp"]
    test=lambda m: [r["mean_test_accuracy_pct"] for r in final(m)]

    fig,ax=plt.subplots(figsize=(7.5,4.3))
    data=[z[k] for k in "ABCD"]
    avg(ax,data,("A · 20→20","B · 20→40","C · 40→20","D · 40→40"),COLORS[:4])
    ax.axhline(0,color=".55",lw=.9)
    xy(ax,"Test accuracy difference vs. matched baseline (pp)")
    done(fig,"budget_factorial_comparison.png","Search × final training budget · 3 search blocks per cell\nEach point averages 5 paired seeds. Whiskers are sample SD.")

    fig,ax=plt.subplots(figsize=(7.5,4.3))
    for idx,(name,keys) in enumerate((("20-epoch search","AB"),("40-epoch search","CD"))):
        src=np.asarray([z[k] for k in keys])
        ax.errorbar([20,40],src.mean(1),yerr=src.std(1,ddof=1),label=name,color=COLORS[idx],marker="o",capsize=4)
        for col in src.T: ax.plot([20,40],col,color=COLORS[idx],linewidth=.7,alpha=.22)
    ax.set_xticks([20,40])
    ax.axhline(0,color=".55",lw=.9)
    ax.legend(frameon=False)
    xy(ax,"Test accuracy difference vs. matched baseline (pp)","Final training epochs")
    done(fig,"budget_interaction_plot.png","Budget interaction · 3 paired search blocks, 5 paired seeds per block\nThick lines show means ± sample SD. Faint lines show search blocks.")

    fig,axes=plt.subplots(1,2,figsize=(11,4.3),sharex=True)
    for ep,ax in zip((20,40),axes,strict=True):
        for j,m in enumerate(arms[:-1] if ep==40 else arms[:1]):
            runs=[r for r in rows if r["epochs"]==ep and r["method"]==m]
            matrix=[[q["running_best_pp"] for q in r["trajectory"]] for r in runs]
            sd_curve(ax,list(range(1,13)),matrix,NAMES[j],COLORS[j])
            for run in runs:
                points=[q for q in run["trajectory"] if q["status"]!="completed"]
                if points:
                    ax.scatter([q["attempt"] for q in points],[q["running_best_pp"] for q in points],
                               marker="x",label=None,color=COLORS[j],s=27,zorder=4)
        ax.set_title(f"{ep}-epoch search")
        ax.set_xticks([1,3,6,9,12])
        xy(ax,"Best validation accuracy (%)","Real training attempt")
        ax.legend(frameon=False,fontsize=8)
    done(fig,"search_trajectory_mean_std.png","Best-so-far trajectories · 3 searches per method\nBands show sample SD. × flags failed training slots, with the incumbent retained.")

    fig,(a,b)=plt.subplots(1,2,figsize=(10,4.4))
    for ax,values,y in [(a,[[val(r) for r in actual[m]] for m in arms[:3]],"Best validation accuracy (%)"),
                        (b,[test(m) for m in arms[:3]],"Final test accuracy (%)")]:
        avg(ax,values,NAMES[:3],COLORS[:3]); xy(ax,y)
    done(fig,"global_vs_local_vs_gepa.png","Equal-budget search controls · 3 searches per method, 12 attempts each\nTest points average 5 seeds for each search. Whiskers are sample SD across searches.")

    fig,ax=plt.subplots(figsize=(9,4.7))
    avg(ax,[[val(r) for r in actual[m]] for m in arms[:-1]]+[[r["last_accuracy_pp"] for r in full]],NAMES,COLORS[:6])
    xy(ax,"Deployed validation accuracy (%)")
    done(fig,"ablation_validation_accuracy.png","Mechanism contrasts · validation · 3 searches per arm\nWhiskers are sample SD. Last-candidate arm reuses Full GEPA searches.")

    fig,ax=plt.subplots(figsize=(9,4.7))
    avg(ax,[test(m) for m in arms],NAMES,COLORS[:6])
    xy(ax,"Final test accuracy (%)")
    done(fig,"ablation_test_accuracy.png","Mechanism contrasts · 3 search blocks per arm\nPoints average 5 training seeds per block. Whiskers are sample SD across blocks.")

    fig,(a,b)=plt.subplots(1,2,figsize=(11.5,4.5))
    for i,m in enumerate(arms):
        g=final(m)
        a.plot(seeds,test(m),marker="o",label=NAMES[i],color=COLORS[i])
        b.scatter([i-.15,i,i+.15],[q["seed_sample_sd_pp"] for q in g],color=COLORS[i],s=22)
    a.legend(frameon=False,fontsize=7)
    a.set_xticks(seeds)
    b.set_xticks(range(len(arms)),NAMES,rotation=27,ha="right")
    xy(a,"Final test accuracy (%)","Search seed (mean of 5 training seeds)")
    xy(b,"Within-search test accuracy sample SD (pp)")
    done(fig,"search_seed_variability.png","Final results by search block · 3 blocks per arm and 5 training seeds per block")

    fig,ax=plt.subplots(figsize=(10,5.2))
    ax.axvline(0,color=".5",lw=.9)
    for i,r in enumerate(contrasts):
        q=r["mean_pp"]
        l,h=r["ci95_pp"]
        tint=COLORS[0] if r["family"]=="primary" else COLORS[4]
        ax.errorbar(q,i,xerr=[[max(0,q-l)],[max(0,h-q)]],fmt="o",color=tint,capsize=3)
        for j,x in enumerate(r["paired_differences_pp"]):
            ax.scatter(x,i+(.11+.07*j),s=11,color=tint,alpha=.45)
    ax.set_yticks(range(len(contrasts)),
                  [r["name"]+(" *" if r["family"]=="primary" else "") for r in contrasts])
    ax.invert_yaxis()
    ax.set_xlabel("Paired test accuracy effect (percentage points)")
    done(fig,"paired_effect_sizes.png","Paired effects · 3 search blocks · 5 training seeds averaged per block\nWhiskers are unadjusted 95% t intervals. * denotes a primary contrast.")

    fig,axes=plt.subplots(1,2,figsize=(11.5,4.4),sharey=True)
    for i,m in enumerate(arms[:-1]):
        acc=np.asarray(test(m))
        for ax,x in zip(axes,([r["search_wall_time"]/60 for r in actual[m]],
                              [r["api"]["http_attempts"] for r in actual[m]]),strict=True):
            ax.scatter(x,acc,s=15,alpha=.38,color=COLORS[i])
            ax.errorbar(np.mean(x),acc.mean(),xerr=np.std(x,ddof=1),yerr=acc.std(ddof=1),
                        fmt="o",color=COLORS[i],label=NAMES[i],capsize=3)
    xy(axes[0],"Final test accuracy (%)","Search wall time (minutes)")
    axes[1].set_xlabel("HTTP requests per search")
    axes[0].legend(frameon=False,fontsize=7)
    done(fig,"performance_cost_tradeoff.png","Performance and cost · 3 search blocks per method\nTest score is the 5-seed mean per block. Whiskers are across-block sample SD.")

    fig,axes=plt.subplots(1,2,figsize=(10,4.4))
    v=np.array([[r["best_accuracy_pp"],r["last_accuracy_pp"]] for r in full])
    t=np.stack((test(arms[0]),test(arms[-1])),axis=1)
    for ax,arr,y in zip(axes,(v,t),("Deployment validation accuracy (%)","Final test accuracy (%)"),strict=True):
        for i,(pair,s,r) in enumerate(zip(arr,seeds,full,strict=True)):
            offset=(i-1)*.055
            ax.plot(np.arange(2)+offset,pair,marker="o",color=COLORS[i],
                    label=f"{s}"+(" (same config)" if r["same_best_last"] else ""))
        ax.set_xlim(-.28,1.28)
        ax.set_xticks([0,1],["Historical best","Last success"])
        xy(ax,y);ax.legend(frameon=False,fontsize=8)
    done(fig,"best_vs_last_candidate.png","Paired deployments from the same 3 Full GEPA searches\nEach test point averages 5 matched training seeds.")
