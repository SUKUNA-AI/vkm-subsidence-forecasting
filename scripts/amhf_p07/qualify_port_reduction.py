"""P07 B03–B05 fixed-step numerical qualification on pinned native and manufactured supports."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import time

import numpy as np
from scipy import linalg, sparse
from scipy.io import loadmat

from enroll_physical_ports import csr, pin, read, require, source
from vkm_world.representations.world0.energy_reduction import (
    EnergyMetric, RankEvidence, select_energy_rank, weighted_pod,
)
from vkm_world.representations.world0.native_factor_batch import NativeFactorBatch
from vkm_world.representations.world0.physical_influence import (
    directional_influence, fixed_step_influence, signed_cancellation,
)
from vkm_world.representations.world0.physical_port_io import read_signed_packet
from vkm_world.representations.world0.physical_ports import PackedPhysicalPorts, PortBoundary, PortField, PortIncidence
from vkm_world.representations.world0.physical_schur import (
    BoundPhysicalSchur, KernelEnergyTerms, SchurIdentity, audit_owned_energy, operator_digest, port_work_ledger,
)


TINY = np.finfo(float).tiny


def relative(a, b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(b), TINY))


def elapsed(fn):
    start = time.perf_counter()
    answer = fn()
    return answer, time.perf_counter()-start


def repeat(fn, n):
    fn()
    return [elapsed(fn)[1] for _ in range(n)]


def factor(path, operator, seed, tolerance):
    raw = loadmat(path, squeeze_me=True, variable_names=["L", "p", "d"])
    L, p, d = raw["L"].tocsc(), raw["p"] - 1, raw["d"]
    rng = np.random.default_rng(seed)
    q = rng.standard_normal((len(p), 2))
    original = np.empty_like(q)
    original[p] = d[p, None]*q
    defect = relative(L @ (L.T @ q), d[p, None]*(operator @ original)[p])
    require(defect <= tolerance, "Stored native Cholesky does not represent matched original tangent")
    return NativeFactorBatch(L, p, d, compact=True).solve, dict(
        scaled_congruence_relative=defect, original_dimension=len(p), original_factor_nnz=L.nnz)


def owned_blocks(paths, case):
    ownership = read(paths["b23_wedge_scoped"])
    groups = {r["prism_0"]: np.asarray(r["eliminated_free"], dtype=np.int64)
              for r in ownership["owned_prisms"]}
    if case == "B20":
        retained = {x["prism_0"] for x in read(paths["b20_previous_scope"])["patches"]}
        groups = {i:g for i,g in groups.items() if i in retained}
    return groups


def groups_for_schur(groups):
    own = np.concatenate(tuple(groups.values()))
    cuts = np.cumsum([len(x) for x in groups.values()])
    return own, np.split(np.arange(len(own)), cuts[:-1])


def schur_case(A, solve, sources, groups, paths, case, cfg):
    rng = np.random.default_rng(cfg["seed"]+A.shape[0])
    i, indices = groups_for_schur(groups)
    native = case == "B23"
    key = SchurIdentity(
        operator_digest(A), f"{case}:source-owned-scope", cfg["native_durations"][case],
        f"{case}:frozen-factor-native-diagonal", "named_A:Maxwell-BE",
        f"{case}:readback-physical-topology", f"{case}:constrained-axes", f"{case}:original-native")
    block, setup = elapsed(lambda: BoundPhysicalSchur(A, i, indices, key))
    if native:
        static = sources["force_static"] + sources["force_installed"]
        memory = sources["force_affine_memory"] + sources["force_projected_memory"]
        expected = sources["rhs_absolute"]
        rhs_error = relative(static+memory, expected)
        require(rhs_error <= cfg["paired_tolerance"], "Original absolute affine equilibrium RHS differs from P04")
    else:
        d = 1/np.sqrt(A.diagonal())
        static = 100.*rng.standard_normal(A.shape[0])/d
        memory = np.zeros_like(static)
        memory[i] = 100.*rng.standard_normal(len(i))/d[i]
        expected = static+memory
        rhs_error = 0.
    affine, prepare = elapsed(lambda: block.affine_source(static, memory))
    distributed = np.zeros(A.shape[0])
    distributed[block.exterior] = affine.exterior
    reduced, t_reduced = elapsed(lambda: solve(distributed)[block.exterior])
    reconstructed, t_reconstruct = elapsed(lambda: block.recover(reduced, affine))
    reference, t_exact = elapsed(lambda: solve(expected))
    test = rng.standard_normal(len(block.exterior))
    condensed, t_explicit = elapsed(block.explicit)
    s_test = condensed @ test
    s_cached = block.apply(test)
    s_factored = block.apply(test, factored=True)
    residual = relative(A @ reconstructed, expected)
    error = relative(reconstructed, reference)
    missing_affine = block.affine_source(static, np.zeros_like(memory))
    missing_port_lift = relative(missing_affine.exterior, affine.exterior)
    port_idx = block.physical.ports
    balance = 1/np.sqrt(A.diagonal()[block.port_rows])
    active_port_loss = relative(balance*missing_affine.exterior[port_idx], balance*affine.exterior[port_idx])
    action_error = max(relative(s_cached,s_test), relative(s_factored,s_test))
    require(max(residual,error,rhs_error) <= cfg["paired_tolerance"] and action_error <= cfg["operator_action_tolerance"],
            "Original exact Schur parity failed")
    governed_loss = missing_port_lift if native else active_port_loss
    require(governed_loss > cfg["affine_loss_minimum"],
            f"Missing memory source escaped its registered norm: raw={missing_port_lift}, port={active_port_loss}")
    with np.load(paths["b23_axes"],allow_pickle=False) as vectors:
        z_ref = vectors["z_ref"] if native else None
    archived_difference = relative(reconstructed,z_ref) if native else None
    if native:
        require(archived_difference <= cfg["paired_tolerance"], "B23 original reconstruction lost archive parity")
    values = dict(case=case,owned=len(i),unique_ports=len(block.port_rows),opaque_outside=len(block.exterior),
                  computed_affine_rhs_rel=rhs_error,combined_original_residual=residual,solution_rel=error,
                  independent_p04_reference_rel=archived_difference,archived_affine_rhs=native,
                  omission_effect_relative_retained_rhs=missing_port_lift,
                  omission_effect_relative_balanced_port_rhs=active_port_loss,
                  schur_action_rel=action_error,explicit_schur_nnz=condensed.nnz,
                  histories_advanced=False,operator_identity=asdict(key),
                  times=dict(setup=setup,affine_prepare=prepare,t_reduced_solve=t_reduced,
                             reconstruct=t_reconstruct,exact_solve=t_exact,schur_explicit=t_explicit))
    arrays = dict(applied=s_cached,factored=s_factored,explicit=s_test,
                  reference=reference,reconstructed=reconstructed,
                  static=static,memory=memory,affine_remainder=affine.memory_exterior,
                  full_rhs=expected,exterior=block.exterior,port_rows=block.port_rows,interior=i)
    return values, arrays


def local_rank(A, groups, rhs_memory, cfg, case):
    rng = np.random.default_rng(cfg["seed"]+len(groups))
    examined = list(groups.items())
    if case=="B23":
        # Different from W02's single largest group: signed small/medium WEDGE
        # scopes from a deterministic sweep of the admitted local-size range.
        examined.sort(key=lambda t:(len(t[1]), t[0]))
        indices = np.unique(np.linspace(0,len(examined)-1,cfg["b23_patch_count"],dtype=int))
        examined = [examined[index] for index in indices]
    rows = []
    arrays = {}
    for trial, (tag, i) in enumerate(examined):
        boundary = np.setdiff1d(np.unique(A[i,:].nonzero()[1]),i)
        n,s = len(i), len(boundary)
        ii = A[i,:][:,i].toarray()
        ib = A[i,:][:,boundary].toarray()
        bb = A[boundary,:][:,boundary].toarray()
        d = 1/np.sqrt(np.diag(ii))
        e = 1/np.sqrt(np.diag(bb))
        ii = d[:,None]*ii*d
        ib = d[:,None]*ib*e
        bb = e[:,None]*bb*e
        metric = EnergyMetric.from_dense(ii)
        factor = linalg.cho_factor(ii,lower=True)
        rhs = d*rhs_memory[i] if rhs_memory is not None else rng.standard_normal(n)
        u0 = linalg.cho_solve(factor,rhs)
        ext = rng.standard_normal((s,cfg["independent_traces"]))
        shared = rng.standard_normal((s,2))
        port_response = linalg.cho_solve(factor,-ib)
        include = linalg.cho_solve(factor,np.eye(n)[:,n//2])
        # Include port drives and a named local goal response, with dependent
        # duplicate as a rank-revealing control. Never add held-out ext columns.
        protected = np.column_stack((u0, port_response@shared, include))
        protected = np.column_stack((protected, protected[:,0]))
        cases = np.column_stack((np.eye(s), rng.standard_normal((s,5))))
        weights = 1/(1+np.arange(cases.shape[1]))
        snapshots = port_response@cases
        U = u0[:,None]+port_response@ext
        F = bb@ext+ib.T@U
        local_goal = U[n//2,:]
        norm_u = max(np.linalg.norm(metric.whiten(U)),TINY)
        def direct():
            # Identical particular, boundary batch, raw reconstruction work.
            return u0[:,None]+port_response@ext
        time_direct = repeat(direct, cfg["online_repeats"])
        output = {"U_full":U,"reaction_full":F,"signed_input":ext,"source":rhs,"center_goal":local_goal}
        runs = []
        for m, method in enumerate(("SVD", "RRQR", "RAND_SVD")):
            basis, setup = elapsed(lambda: weighted_pod(snapshots,metric,protected,max_rank=n,
                                          weights=weights,method=method,seed=cfg["seed"]))
            order = sorted(set([basis.protected_rank,basis.rank]+[r for r in cfg["candidate_ranks"]
                 if basis.protected_rank <= r <= basis.rank]))
            options = []
            auditions = []
            for rank in order:
                V = basis.vectors(rank)
                coeff = basis.project(port_response,rank)
                def reduced():
                    return u0[:,None]+V@(coeff@ext)
                u = reduced()
                timings = repeat(reduced,cfg["online_repeats"])
                reaction = bb@ext+ib.T@u
                raw = ii@u+ib@ext-rhs[:,None]
                error = np.linalg.norm(metric.whiten(u-U))/norm_u
                work = abs(np.sum((reaction-F)*ext))/max(1.,abs(np.sum(F*ext)))
                goal = np.max(np.abs(u[n//2,:]-local_goal))
                residual = np.linalg.norm(raw)/max(1.,np.linalg.norm(ib@ext)+np.linalg.norm(rhs))
                kept = float(relative(protected,basis.reconstruct(basis.project(protected,rank),rank)))
                require(kept < cfg["protected_tolerance"], "Weighted POD changed the declared native protected span")
                dual = basis.pullback(F[:n,0] if s>=n else ii@u[:,0], rank)
                f = F[:n,0] if s>=n else ii@u[:,0]
                a = coeff @ ext[:,0]
                invariant = abs(f @ (V@a)-dual@a)/max(1.,abs(f@(V@a)))
                require(invariant <= cfg["work_relative"], "Weighted basis lost the exact force dual in represented space")
                profile = RankEvidence(rank, float(residual), float(error), float(work), float(goal),
                                        setup, float(np.median(timings)))
                evidence = asdict(profile)
                evidence.update(work_dual_relative=float(invariant),protected_relative=kept,online_samples_s=timings)
                auditions.append(evidence)
                options.append(profile)
                output[f"{method}_r{rank}"]=u
            full = RankEvidence(n,0.,0.,0.,0.,0.,float(np.median(time_direct)))
            decision = select_energy_rank(options, protected_rank=basis.protected_rank, full_evidence=full,
                                          tolerances=cfg["rank_gates"],remaining_steps=cfg["rank_amortization"],
                                          minimum_relative_gain=cfg["economic_gain"])
            best = auditions[-1]
            require(max(best["original_residual"],best["energy_error"])<=cfg["paired_tolerance"],
                    "Complete qualified weighted range failed original response reconstruction")
            runs.append(dict(method=method, protected_count=basis.protected_rank, prefix_trials=auditions,
                             selected=asdict(decision), spectrum=basis.singular_values.tolist()))
        # Opposite displacement fields yield identical RMS while port effort work
        # reverses. This diagnostic deliberately uses one declared held trace.
        y = ext[:,0]
        covector = F[:,0]
        rms_pair = np.sqrt(np.mean(np.stack((y,-y))**2,axis=1))
        opposed = [float(y@covector),float((-y)@covector)]
        require(rms_pair[0]==rms_pair[1] and np.sign(opposed[0])!=np.sign(opposed[1]),
                "RMS negative control lost its signed force-work witness")
        rows.append(dict(scope_id=str(tag), interior=n, boundary=s,
                         raw_full_available=True, rank_results=runs, rms_same=float(rms_pair[0]),
                         raw_opposing_work=opposed, exact_online_s=time_direct))
        arrays.update({f"patch{trial}_{name}":value for name,value in output.items()})
    return dict(case=case,tests=rows,affine_memory_reduced=False,
                scope="Signed native fixed-tangent interior Galerkin with prescribed retained boundary; cost compares local reconstruction"), arrays


def influence_case(A, solve, paths, sources, cfg, native_schur):
    H = sparse.load_npz(paths["goal"]).tocsr()
    legacy = sources["goals_free"].T
    G = sparse.vstack((sparse.csr_matrix(legacy),H),format="csr")
    z = sources["z_prior"]
    static = sources["force_static"]
    installed = sources["force_installed"]
    affine = sources["force_affine_memory"]
    projected = sources["force_projected_memory"]
    B_total = np.column_stack((static, installed, affine, projected, -(A@z)))
    own = native_schur["interior"]
    masked = np.zeros_like(B_total)
    masked[own] = B_total[own]
    B = np.column_stack((B_total, masked, B_total-masked))
    values,result_seconds=elapsed(lambda: fixed_step_influence(A,B,G,solve,solve))
    action_error=max(values.direct_residual,values.adjoint_residual)
    discrepancy=float(np.max(np.abs(values.direct-values.adjoint)))
    require(action_error <= cfg["paired_tolerance"] and discrepancy <= cfg["influence_abs_m"],
            "Original signed direct/adjoint influence parity failed")
    direct=values.direct[:, :5]
    disjoint=float(np.max(abs(direct-values.direct[:,5:10]-values.direct[:,10:15])))
    require(disjoint <= cfg["influence_abs_m"], "Opaque plus owned algebraic source partition failed")
    reconstructed = np.sum(direct,axis=1)
    true = -G @ sources["x_ref"]
    correction_defect=float(np.max(abs(reconstructed-true)))
    require(correction_defect <= cfg["influence_abs_m"], "Signed components do not recover original B23 correction goals")
    cancel = signed_cancellation(direct, floor=cfg["goal_cancellation_floor_m"],axis=1)
    # Derivative in physical duration holds source history and contact regime fixed.
    other=csr(paths["b23_half"])
    rate=cfg["maxwell_rate_per_s"]
    fraction=lambda dt:rate*dt/(1+rate*dt)
    full=cfg["native_durations"]["B23"]; half=full//2
    shear=(other-A)/(fraction(full)-fraction(half))
    dA=-rate*shear/(1+rate*full)**2
    db=-rate*(affine+projected)/(1+rate*full)
    x=solve(sources["rhs_absolute"])
    adjoint=solve(G.toarray().T)
    derivative=directional_influence(x,adjoint,dA,db,np.zeros(G.shape))
    primal_check=G@solve(db-dA@x)
    derivative_diff=float(np.max(abs(derivative-primal_check)))
    require(derivative_diff <= cfg["directional_derivative_abs_m_per_s"],
            "Native fixed-step tangent derivative failed matching direct action")
    finite = cancel.ratio[np.isfinite(cancel.ratio)]
    return dict(
        scope="Fixed original B23 tangent and actual signed affine loads. No causal sequence, field values, or material attribution.",
        case="B23", goals=G.shape[0],components=["static", "installed", "affine_memory", "projected_memory", "negative_previous_equilibrium"],
        direct_adjoint_max_abs_m=discrepancy, source_partition_max_abs_m=disjoint,
        recovered_correction_max_abs_m=correction_defect,
        direct_original_relative_residual=values.direct_residual,adjoint_original_relative_residual=values.adjoint_residual,
        absolute_floor_m=cfg["goal_cancellation_floor_m"], max_resolved_ratio=float(max(finite)) if finite.size else None,
        unresolved_goal_count=int(np.count_nonzero(~cancel.resolved)), own_dof=len(own), opaque_dof=A.shape[0]-len(own),
        derivative_abs_diff_m_per_s=derivative_diff, maximum_absolute_dt_derivative_m_per_s=float(np.max(abs(derivative))),
        action_seconds=result_seconds,
    ), dict(direct=values.direct,adjoint=values.adjoint,truth=true,summed=reconstructed,
            cancellation_total=cancel.total,cancellation_abs_sum=cancel.sum_abs,cancellation_ratio=cancel.ratio,
            cancellation_resolved=cancel.resolved,derivative=derivative,derivative_primal=primal_check)


def manufactured(number, cfg):
    rng=np.random.default_rng(cfg["seed"]+number)
    context=[]
    rr=[]; cc=[]; val=[]; width=[]
    cursor=0
    dof=4*number
    physical=np.tile([.1,-.2,.3,.4],number)
    root_vectors=rng.standard_normal(dof)
    # A ring plus nonlocal short chords tests repeated owners and ragged row
    # widths simultaneously. The same oriented map is used on both sides.
    for index in range(number):
        for other in ((index+1)%number,(index+7)%number):
            size=1+(index+other)%3
            basis=rng.standard_normal((size,4))
            labels=tuple(f"trace-{j}" for j in range(size))
            port=f"m:{index}:{other}"
            for owner,side in ((index,1),(other,-1)):
                pos=len(rr)
                width.append(size)
                rr.extend(np.repeat(np.arange(cursor,cursor+size),4))
                cursor+=size
                cc.extend(np.tile(4*owner+np.arange(4),size))
                val.extend(basis.ravel())
                context.append(PortIncidence(port,f"k{owner}",port,f"k{owner}:basis","common-sampled-orientation",
                                             side,labels,PortBoundary.TIED))
    offsets=np.r_[0,np.cumsum(width)].astype(np.int64)
    R=sparse.csr_matrix((val,(rr,cc)),shape=(offsets[-1],dof))
    p=PackedPhysicalPorts(R,offsets,context,carrier_id=f"manufactured:{number}")
    y=p.gather(root_vectors)
    force=np.concatenate(tuple(np.r_[f,-f] for f in (rng.normal(size=s) for s in width[::2])))
    work_lhs=float(y@force)
    work_rhs=float(root_vectors@p.scatter_dual(force))
    defect=abs(work_lhs-work_rhs)/max(1.,abs(work_lhs),abs(work_rhs))
    tied=p.gather(physical)
    ledger=port_work_ledger(p,PortField.available(tied,"m"),PortField.available(force,"N"),
                            start_s=0,end_s=1.,method="BE endpoint manufactured",source_ref="declared-ring-chords")
    closure=max(abs(ledger[i].work_J+ledger[i+1].work_J) for i in range(0,len(ledger),2))
    require(max(defect,closure)<=cfg["work_relative"], "Scalable packed tied graph lost exact work or pair cancellation")
    return dict(kernels=number,orientations=len(context),packed_rows=len(force),ragged_widths=sorted(set(width)),
                raw_fp64=True,virtual_work_relative=defect,paired_work_abs_J=float(closure),
                local_effort_available=True,work_scope="Manufactured exact pairwise cancellation over shared physical trace"), dict(
        generalized_displacement=root_vectors,force=force,trace=y,dual=p.scatter_dual(force),offsets=offsets,
        trace_data=R.data,trace_indices=R.indices,trace_indptr=R.indptr,trace_shape=np.array(R.shape))


def scoped_native_work(paths, case, cfg):
    bound = read(paths["original_port_input"])["records"][case]
    packet = read_signed_packet(paths[f"{case}_packet"])
    clock = bound["stage"]["clock_s"]
    work = port_work_ledger(packet.ports, packet.fields["increment"], packet.fields["effort"],
                            start_s=clock, end_s=clock,
                            method="Read-only native snapshot; no time quadrature",
                            source_ref=bound["packet"]["sha256"])
    energy = [audit_owned_energy(row.kernel_id, [row], KernelEnergyTerms(),
              parent_state_id=bound["state"]["sha256"], child_state_id=bound["state"]["sha256"],
              native_guard_ref=bound["stage"]["actual_qualification"]["sha256"], start_s=clock, end_s=clock)
              for row in work]
    require(all(row.work_J is None for row in work) and all(row.residual_J is None for row in energy),
            "Native scope cannot manufacture physical work from a kinematic packet")
    return dict(case=case.upper(), clock_s=clock, port_work=[asdict(row) for row in work],
                local_energy=[asdict(row) for row in energy],
                scope="Actual immutable native snapshot. All time quadrature and opaque assembly energy unavailable.",
                raw_packet=bound["packet"]), dict(offsets=packet.offsets)


def write_case(output, name, measured, arrays):
    path=output/f"{name}.npz"
    with path.open("xb") as stream:
        np.savez_compressed(stream,**arrays)
    doc={**measured,"arrays":pin(path)}
    (output/f"{name}.json").write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,indent=2),encoding="utf-8")
    print(name,flush=True)
    return pin(output/f"{name}.json")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=("manufactured", "B20", "B23", "B24"),
                        default=("manufactured", "B20", "B23", "B24"))
    parser.add_argument("--schur-only", action="store_true")
    parser.add_argument("--binding",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    options=parser.parse_args()
    binding=read(options.binding)
    paths={k:source(v) for k,v in binding["sources"].items()}
    cfg=read(source(binding["program"]))
    options.output.mkdir(parents=True,exist_ok=False)
    report=dict(status="RUNNING",binding=pin(options.binding),receipts=[],implementation=pin(__file__),
                actual_field_observations_loaded=False,calendar_write=False)
    start=time.perf_counter()
    def commit(name,action):
        values,arrays=action()
        report["receipts"].append(write_case(options.output,name,values,arrays))
        report["wall_seconds"]=time.perf_counter()-start
        (options.output/"RESUME.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
        require(report["wall_seconds"]<=cfg["max_wall_seconds"],"Registered B03–B05 CPU budget exhausted")
    try:
        for n in (cfg["synthetic_sizes"] if "manufactured" in options.cases else ()):
            commit(f"MANUFACTURED_{n}",lambda n=n:manufactured(n,cfg))
        for case in (case for case in options.cases if case != "manufactured"):
            label=case.lower()
            A=csr(paths[f"{label}_operator"])
            # B24 alone is a frozen exact guard; its history and all field data stay unopened.
            groups=owned_blocks(paths,case) if case!="B24" else {1:np.arange(146868,A.shape[0],dtype=np.int64)}
            if case!="B24":
                port=read_signed_packet(paths[f"{label}_packet"])
                require(len(port.ports.incidences)==len(groups),"Rank qualification changed the full ragged B01 carrier")
                commit(f"{case}_SCOPED_WORK",lambda:scoped_native_work(paths,label,cfg))
            r=None
            if case=="B23":
                r=np.load(paths["b23_axes"],allow_pickle=False)
            affine=r["force_affine_memory"]+r["force_projected_memory"] if r is not None else None
            if case=="B20":
                q=read(paths["b20_previous_scope"])
                affine=np.zeros(A.shape[0])
                with np.load(paths["b20_thin_arrays"],allow_pickle=False) as local:
                    for idx,row in enumerate(q["patches"]):
                        loc=groups[row["prism_0"]]
                        require(np.array_equal(loc,local[f"wedge{idx}_ids"][:len(loc)]),"B20 signed source changes prism axes")
                        affine[loc]=local[f"wedge{idx}_signed_source"][:len(loc)]
            if not options.schur_only:
                commit(f"{case}_PROTECTED_RANK",lambda:local_rank(A,groups,affine,cfg,case))
            if case=="B20":
                continue
            solve,detail=factor(paths[f"{label}_factor"],A,cfg["seed"],cfg["factor_congruence_rel"])
            schur, arrays=schur_case(A,solve,r,groups,paths,case,cfg)
            commit(f"{case}_PHYSICAL_SCHUR",lambda:({**schur,"original_factor":detail},arrays))
            if case=="B23":
                commit("B23_INFLUENCE",lambda:influence_case(A,solve,paths,r,cfg,arrays))
            del solve, A
        report.update(status="READY_FOR_REVIEW")
    except BaseException as error:
        report.update(status="STOPPED",why=repr(error))
        raise
    finally:
        (options.output/"RESUME.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    (options.output/"REDUCTION_RECEIPT.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")


if __name__=="__main__":
    main()




