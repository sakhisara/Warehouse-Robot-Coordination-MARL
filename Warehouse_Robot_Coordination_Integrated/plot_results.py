"""Aggregate only unique evaluation episodes, then plot each scenario separately."""
import csv,argparse,math
from pathlib import Path
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def main():
    p=argparse.ArgumentParser();p.add_argument("--input",default="results_integrated/evaluation.csv")
    p.add_argument("--output",default="results_integrated/plots")
    args=p.parse_args();output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    with open(args.input,newline="") as f: rows=list(csv.DictReader(f))
    # Avoid silently counting reruns as independent experiments.
    unique={}
    for r in rows:
        key=tuple(r[k] for k in ("layout","arrival_rate","dynamic","steps","method","robots","seed","train_seed","cbs_budget","cbs_node_cap"))
        if key in unique:raise ValueError("Duplicate evaluation episode. Use a fresh CSV for new runs.")
        unique[key]=r
    scenarios=defaultdict(list)
    for r in unique.values():scenarios[(r["layout"],r["arrival_rate"],r["dynamic"],r["steps"])].append(r)
    metrics={"delivered":"Delivered orders / episode","throughput":"Orders / simulation step",
             "conflict_rate":"Rejected conflict involvements / robot-step","deadlock_episode":"Episodes with persistent wait-for cycle (fraction)",
             "stall_episode":"Episodes with fleet-wide stall (fraction)","energy_proxy":"Successful grid movements",
             "moves_per_delivery":"Successful moves / completed order (pooled ratio)",
             "average_delivery_time":"Mean delivery time (steps, delivered orders only)",
             "decision_ms_per_step":"Mean decision time (ms/step)"}
    summary=[]
    for scenario,rs in scenarios.items():
        groups=defaultdict(list)
        for r in rs:groups[(r["method"],int(r["robots"]))].append(r)
        for (method,n),g in sorted(groups.items()):
            line=dict(layout=scenario[0],arrival_rate=scenario[1],dynamic=scenario[2],steps=scenario[3],method=method,robots=n,episodes=len(g))
            for m in metrics:
                vals=np.array([float(r[m]) for r in g]);valid=vals[np.isfinite(vals)]
                if m=="moves_per_delivery":
                    total=sum(float(r["delivered"]) for r in g)
                    line[m]=sum(float(r["energy_proxy"]) for r in g)/total if total else float("nan")
                    line[m+"_std"]=float("nan")
                else:
                    line[m]=float(valid.mean()) if len(valid) else float("nan")
                    line[m+"_std"]=float(valid.std(ddof=1)) if len(valid)>1 else float("nan")
            line["cbs_failed"]=sum(int(r["cbs_failed"]) for r in g if r["cbs_failed"]!="") if method=="cbs" else ""
            summary.append(line)
        subset=[r for r in summary if (r["layout"],r["arrival_rate"],r["dynamic"],r["steps"])==scenario]
        for m,label in metrics.items():
            fig,ax=plt.subplots(figsize=(7,4.2))
            for method in sorted({r["method"] for r in subset}):
                sel=sorted([r for r in subset if r["method"]==method],key=lambda r:r["robots"])
                ax.plot([r["robots"] for r in sel],[r[m] for r in sel],marker="o",label=method)
            ax.set_xlabel("Fleet size (robots)");ax.set_ylabel(label);ax.set_title(" / ".join(scenario));ax.grid(alpha=.25);ax.legend()
            fig.tight_layout();fig.savefig(output/("_".join(scenario)+"_"+m+".png"),dpi=160);plt.close(fig)
    with (output/"summary.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    print("Saved figures and summary:",output)
if __name__=="__main__":main()
