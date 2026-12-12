"""Group gradients, task masks, interaction matrix and effects on guarded descent."""
import json
from pathlib import Path
import sys
import numpy as np
if __package__:
    from .geometry import read_npz, write_csv, ratio, norm
else:
    from geometry import read_npz, write_csv, ratio, norm

BLOCKS = {"local_head":("decode",), "coarse_head":("overlap_decoder",),
          "overlap":("overlap_encoder",), "physical":("fields",),
          "residual":("residual_encoder","coarse_residual"),"graph":("network",),
          "fusion":("kernels","edge_port")}


def cosine(a,b):
    return ratio(a@b,norm(a)*norm(b))


def analyze(out):
    dst=out/"gradient"
    names=json.loads((dst/"names.json").read_bytes())
    weights=json.loads((dst/"weights.json").read_bytes())
    w=np.array(list(weights.values()))
    prefixes=np.repeat([name.split(".")[0] for name,_ in names],[size for _,size in names])
    masks={key:np.isin(prefixes,fields) for key,fields in BLOCKS.items()}
    if not (sum(masks.values())==1).all():
        raise ValueError("unaccounted parameters")
    masks["all"]=np.ones(len(prefixes),dtype=bool)
    stats,terms,pairs,tasks=[],[],[],[]
    for label in ["init","R2B","R2C"]:
        for group in (1104,447,241,2918):
            ident=dict(model=label,group=group)
            files=sorted(dst.glob(f"{group}_{label}_*.npz"))
            if len(files)!=(1 if group==1104 else 4):
                raise ValueError("incomplete group")
            full, actual, counts, losses=[],[],[],[]
            saturation=[]
            for j,path in enumerate(files):
                micro=read_npz(path)
                rows=json.loads(path.with_suffix(".json").read_bytes())
                for index,row in enumerate(rows):
                    tasks.append(dict(**ident,micro=j,index=index,**row))
                full.append(micro["terms"])
                actual.append(micro["total"])
                counts.append(len(rows))
                losses.append(micro["loss"])
                saturation.extend(micro["activation"])
            g=np.average(full,axis=0,weights=counts)
            weighted=w[:,None]*g
            actual_combined=np.average(actual,axis=0,weights=counts)
            # Sum actual FP32 VJPs in the group order with production weights.
            acc=np.zeros(actual_combined.shape,dtype=np.float32)
            for x,n in zip(actual,counts,strict=True):
                acc+=x.astype(np.float32)*np.float32(n/sum(counts))
            loss=np.average(losses,weights=counts)
            snapshot=tasks[-sum(counts):]
            values=np.array([[row[k] for k in weights] for row in snapshot])
            np.testing.assert_allclose(values.mean(0)@w,loss,rtol=2e-15,atol=0.)
            sat=np.asarray(saturation)
            stats.append(dict(**ident,loss=loss,n=sum(counts),total_norm=norm(acc.astype(float)),
                              term_vjp_relative_gap=ratio(norm(actual_combined-weighted.sum(0)),norm(actual_combined)),
                              acc_relative_gap=ratio(norm(actual_combined-acc),norm(actual_combined)),
                              guarded_to_total=cosine(g[1],acc),guarded_to_energy=cosine(g[1],g[4]),
                              silu_count=sat[:,0].sum() if len(sat) else None,
                              silu_abs_ge_8=sat[:,1].sum()/sat[:,0].sum() if len(sat) else None,
                              silu_max=sat[:,2].max() if len(sat) else None))
            for block,take in masks.items():
                vectors=g[:,take]
                mixed=acc[take].astype(float)
                for i,name in enumerate(weights):
                    v=vectors[i]
                    terms.append(dict(**ident,block=block,term=name,weight=w[i],norm=norm(v),
                        weighted_norm=w[i]*norm(v),mean=values[:,i].mean(),zero=int((values[:,i]==0).sum()),
                        enabled=sum(row[name+"_on"] for row in snapshot),weighted_value=w[i]*values[:,i].mean(),
                        contribution=w[i]*values[:,i].mean()/loss, alignment=cosine(v,mixed),
                        guarded_projection=ratio(w[i]*(v@vectors[1]),vectors[1]@vectors[1]),
                        block_total_norm=norm(mixed)))
                    for k,other in enumerate(weights):
                        pairs.append(dict(**ident,block=block,i=name,j=other,cosine=cosine(v,vectors[k])))
    for name,rows in [("groups",stats),("terms",terms),("cosines",pairs),("tasks",tasks)]:
        write_csv(out/("gradient_"+name+".csv"),rows)


if __name__=="__main__":
    analyze(Path(sys.argv[1]))
