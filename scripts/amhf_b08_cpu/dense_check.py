import csv
import sys
from pathlib import Path
from decimal import Decimal as D, localcontext
import numpy as np
from vkm_world.representations.world0 import scale_robust_residual as s

if __name__ == "__main__":
    with open(Path(sys.argv[1]),'x',encoding='utf-8',newline='') as f, localcontext() as ctx:
        ctx.prec = 120
        writer = csv.writer(f)
        writer.writerow('width depth legacy_eps bound_eps direction_eps amplitude_eps unit_norm_eps'.split())
        eps = D(s.EPS)
        for n in (60,61,64,1024,10082,146868,262145):
            rng = np.random.default_rng(n + 6912)
            r = rng.uniform(-5.,5.,n)
            r[::19] = -s.TINY
            r[1::23] = 2.**-555
            p = rng.permutation(n)
            l = np.ldexp(rng.uniform(-1,1,n),rng.integers(-20,21,n))
            w = np.ldexp(rng.uniform(.5,1,n),rng.integers(-20,21,n))
            d,a,valid,b = s.normalize_numpy(r[None],w,lift=l,order=p)
            assert valid[0] and b[0]<=s.RELATIVE_TOLERANCE
            x = [D(float(ri))*D(float(li))*D(float(wi)) for ri,li,wi in zip(r[p],l,w,strict=True)]
            amp = sum(t*t for t in x).sqrt()
            err_d = sum((t / amp - D(float(q)))**2 for t,q in zip(x,d[0],strict=True)).sqrt()
            err_a = abs(D(float(a[0]))/amp-1)
            err_n = abs(sum(D(float(q))**2 for q in d[0]).sqrt()-1)
            assert max(err_d,err_a,err_n)<=D(float(b[0]))
            writer.writerow([n,(n-1).bit_length(),n+4,b[0]/s.EPS,*[float(err/eps) for err in (err_d,err_a,err_n)]])
