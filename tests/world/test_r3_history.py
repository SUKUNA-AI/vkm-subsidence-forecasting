import json
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.sparse import csr_matrix
from vkm_world.observations.operators import leveling
from vkm_world.representations.world0.multiseam import ElasticMesh
from vkm_world.representations.world0.constitutive import DeviatoricMaxwell,Nishihara,Lubby2
from vkm_world.representations.world0.constitutive_history import MaterialGroup,ConstitutiveHistory,StepFailure
from vkm_world.representations.world0.hydromechanics import WaterModel
from vkm_world.representations.world0.checkpoint_storage import write_raw_checkpoint


def make(*,water=False,events=False,strain_limit=.05,variant=1.,laws=None,actuator=None,
         contact_cut=False,birth_energy=None):
    xy=np.array([[0,0],[1,0],[1,1],[0,1]])
    xyz=np.vstack([np.column_stack((xy,np.full(4,z))) for z in (0,1,2)])
    cells=np.array([[0,1,2,3,4,5,6,7],[4,5,6,7,8,9,10,11]])
    mesh=ElasticMesh(xyz,cells,np.full(2,3e7),np.full(2,.25),np.arange(4))
    K=2e7;G=1.2e7
    if laws is None:
        laws=[Nishihara(K,G,K*2,G*2,1e9,1e9,1e10,1e4),
              Lubby2(K,G,G*3,1e9,1e10*variant,mK=1e-7,mM=1e-7)]
    groups=[MaterialGroup(str(i),np.array([i]),m,'SYNTHETIC_NOT_FIELD') for i,m in enumerate(laws)]
    hydro=None
    if water:
        B=csr_matrix(np.full((len(mesh.free_dofs),1),1e-5))
        hydro=WaterModel(B,[1e-8],[1.],[.5],[1e6],np.zeros(len(mesh.free_dofs)),[],0,1e-10,['one'],'synthetic')
    rows=[];meta={}
    if events:
        rows=[dict(time_s=2.,layer_index=0,patch_index=0,action='excavate',increment_volume_fraction=.1,
                   layer_patch_reference_volume_m3=1.,event_id='cut',body_mass_change_kg=-210.),
              dict(time_s=3.,layer_index=0,patch_index=0,action='backfill',increment_volume_fraction=.1,
                   layer_patch_reference_volume_m3=1.,event_id='fill',body_mass_change_kg=0.)]
        meta={'fill':dict(fill_fraction=.7,fill_density_kg_m3=1800.,fill_young_pa=2.8e7)}
        if birth_energy is not None:
            meta['fill']['birth_energy_contract'] = birth_energy
        if contact_cut:
            rows.append(dict(time_s=4.,layer_index=1,patch_index=0,action='excavate',increment_volume_fraction=.6,
                             layer_patch_reference_volume_m3=1.,event_id='upper-cut',body_mass_change_kg=-1320.))
    carriers = np.array([0,1] if contact_cut else [0])
    return ConstitutiveHistory(mesh,groups,density=[2100,2200],gravity=9.81,support_cells=carriers,
        layer_id=[0,1],patch_id=[0,0],event_rows=rows,event_metadata=meta,water=hydro,
        world_identity='synthetic-two-layers',strain_limit=strain_limit,force_atol_n=1e-8,
        quasistatic_actuator=actuator)


def test_actual_joint_tensor_equilibrium_and_memory():
    model=make(water=True)
    state,d=model.initial()
    assert d['force_error_n']<1e-5
    nxt,d=model.advance(state,1.)
    assert d['relative_force_error']<1e-9
    assert d['hydraulic']['global_balance_m3']<1e-8
    assert np.linalg.norm(nxt.materials[0].memory['kelvin'])>0
    assert np.linalg.norm(nxt.materials[1].memory['maxwell'])>0
    assert np.max(abs(state.materials[0].memory['kelvin']))==0
    assert not nxt.displacement_m.flags.writeable
    assert d['material_energy_j']['0']['physical_dissipation']>=0


def test_dry_excavation_actuator_does_nonzero_work_and_scope_is_explicit():
    laws = [DeviatoricMaxwell(2e7, 1.2e7, 1e8) for _ in range(2)]
    model = make(events=True, laws=laws, actuator='synthetic reversible support')
    initial, _ = model.initial()
    pre, _ = model.advance(initial, 2.)
    post, diagnostic = model.apply_events(pre)
    active = post.support
    curve = model.response(pre, pre.displacement_m, 0., active, ())
    holding = curve['force'] - model.body_force(active, ())
    deflection = post.displacement_m - pre.displacement_m
    expected = -.5*float(deflection @ (curve['matrix'] @ deflection))
    ledger = diagnostic['event_energy_j']
    assert ledger['holding_work_j'] < -1e-6
    assert ledger['holding_work_j'] == pytest.approx(expected, rel=1e-10)
    assert ledger['holding_work_j'] == pytest.approx(.5*float(holding @ deflection), rel=1e-10)
    legacy_model = make(events=True, laws=laws)
    legacy_initial, _ = legacy_model.initial()
    legacy_pre, _ = legacy_model.advance(legacy_initial, 2.)
    _, legacy = legacy_model.apply_events(legacy_pre)
    assert legacy['event_energy_status'] == 'OPEN_INSTANTANEOUS_RELEASE_RECIPIENT'
    assert legacy_model.identity != model.identity and diagnostic['physical_admission'] is False
    pre_fill, _ = model.advance(post, 3.)
    with pytest.raises(ValueError, match='explicit birth energy contract'):
        model.apply_events(pre_fill)


def test_dry_birth_and_excavation_through_unilateral_contact_switch(tmp_path):
    laws = [DeviatoricMaxwell(2e7, 1.2e7, 1e8) for _ in range(2)]
    model = make(events=True, laws=laws, actuator='synthetic dry actuator and placement',
                 contact_cut=True, birth_energy='STRESS_FREE_PRE_MASS_IMPORT')
    initial, _ = model.initial()
    pre_cut, _ = model.advance(initial, 2.)
    post_cut, _ = model.apply_events(pre_cut)
    pre_birth, _ = model.advance(post_cut, 3.)
    post_birth, birth_diag = model.apply_events(pre_birth)
    cohort, = post_birth.cohorts
    pre_strain = model.strain(pre_birth.displacement_m)[0,:,2]
    np.testing.assert_array_equal(cohort.reference_strain[0], pre_strain)
    mass = 1800.*.07*float(model.weights[0] @ (1.+pre_strain))
    assert birth_diag['event_added_fill_mass_kg'] == pytest.approx(mass, rel=1e-14)
    assert birth_diag['event_removed_rock_mass_kg'] == 0.
    birth_ledger = birth_diag['event_energy_j']
    assert birth_ledger['added_material_energy_j'] == 0.
    pre_center_z = .5 + float(pre_birth.displacement_m[:24].reshape(8,3)[:,2].mean())
    assert birth_ledger['imported_fill_gravitational_potential_j'] == pytest.approx(mass*9.81*pre_center_z, rel=1e-14)
    assert birth_ledger['relative_residual'] < 1e-10

    pre, _ = model.advance(post_birth, 4.)
    resumed = tmp_path / 'with-fill.npz'
    model.checkpoint(resumed, pre)
    post, diag = model.apply_events(pre)
    restored, _ = model.apply_events(model.reopen(resumed))
    assert post.event_cursor == pre.event_cursor+1 and diag['event_added_fill_mass_kg'] == 0.
    assert diag['event_removed_rock_mass_kg'] == pytest.approx(1320.)
    assert post.cohorts[0] is pre.cohorts[0]
    np.testing.assert_array_equal(post.displacement_m, restored.displacement_m)
    for old, new in zip(pre.materials, post.materials, strict=True):
        for key in old.memory:
            np.testing.assert_array_equal(old.memory[key], new.memory[key])
    for old, new in zip(pre_birth.materials, post_birth.materials, strict=True):
        for key in old.memory:
            np.testing.assert_array_equal(old.memory[key], new.memory[key])
    assert diag['global_reaction_balance_relative'] < 1e-10
    ledger = diag['event_energy_j']
    u0 = pre.displacement_m
    u1 = post.displacement_m
    motion = u1-u0
    g0 = model.strain(u0)[cohort.cells,:,2]-cohort.reference_strain
    g1 = model.strain(u1)[cohort.cells,:,2]-cohort.reference_strain
    crosses = (g0*g1 < 0.)
    assert ledger['fill_contact_crossings'] == np.count_nonzero(crosses) > 0
    cuts = np.unique(-g0[crosses]/(g1[crosses]-g0[crosses]))
    gravity = model.body_force(post.support, post.cohorts)

    def holding_power(fraction):
        force = model.response(pre, u0+fraction*motion, 0., post.support, post.cohorts, tangent=False)['force']
        return float((force-gravity) @ motion)

    exact = quad(holding_power, 0., 1., points=cuts, epsabs=1e-12)[0]
    chord = .5 * (holding_power(0.) + holding_power(1.))
    assert abs(exact-chord) > 1e-8
    assert ledger['holding_work_j'] == pytest.approx(exact, rel=1e-10, abs=1e-12)
    assert ledger['fill_contact_work_correction_j'] == pytest.approx(exact-chord, rel=1e-10, abs=1e-12)
    assert ledger['holding_work_j'] < 0. and ledger['relative_residual'] < 1e-10
    assert ledger['fixed_reaction_work_j'] == 0. and ledger['physical_admission'] is False


def test_restart_matches_uninterrupted_joint_fields(tmp_path):
    model=make(water=True)
    state,_=model.initial(); state,_=model.advance(state,1.)
    path=tmp_path/'state.npz';model.checkpoint(path,state)
    reopened=model.reopen(path)
    one,_=model.advance(state,2.);two,_=model.advance(reopened,2.)
    np.testing.assert_array_equal(one.displacement_m,two.displacement_m)
    for a,b in zip(one.materials,two.materials):
        for k in a.memory: np.testing.assert_array_equal(a.memory[k],b.memory[k])
    np.testing.assert_array_equal(one.water.pressure_pa,two.water.pressure_pa)
    fields=model.fields(two)
    assert fields['strain_engineering'].shape==(2,8,6)
    assert fields['reference_skeleton_stress_engineering_pa'].shape==(2,8,6)


def test_event_keeps_remaining_material_memory_and_birth(tmp_path):
    model=make(water=True,events=True)
    state,_=model.initial(); pre,_=model.advance(state,2.)
    post,diag=model.apply_events(pre)
    assert post.event_cursor==1 and post.support[0]==.9
    assert diag['event_removed_rock_mass_kg']==pytest.approx(210.)
    for a,b in zip(pre.materials,post.materials):
        for k in a.memory: np.testing.assert_array_equal(a.memory[k],b.memory[k])
    state,_=model.advance(post,3.); state,diag=model.apply_events(state)
    assert len(state.cohorts)==1 and diag['event_added_fill_mass_kg']>0
    model.checkpoint(tmp_path/'birth.npz',state)
    restored=model.reopen(tmp_path/'birth.npz')
    np.testing.assert_array_equal(state.cohorts[0].mass_kg,restored.cohorts[0].mass_kg)


def test_forward_observation_preserves_event_and_restart_memory(tmp_path):
    model = make(events=True)
    initial, _ = model.initial()
    direct, _ = model.advance(initial, 1.)
    middle, _ = model.advance(initial, .5)
    split, _ = model.advance(middle, 1.)
    assert not np.array_equal(direct.materials[0].memory["kelvin"], split.materials[0].memory["kelvin"])
    direct_future, _ = model.advance(direct, 1.5)
    split_future, _ = model.advance(split, 1.5)
    assert np.max(np.abs(direct_future.displacement_m - split_future.displacement_m)) > 0.

    pre, _ = model.advance(initial, 2.)
    post, event = model.apply_events(pre)
    assert event["event_energy_status"] == "OPEN_INSTANTANEOUS_RELEASE_RECIPIENT"
    path = tmp_path / "post.npz"
    model.checkpoint(path, post)
    reopened = model.reopen(path)
    expected, _ = model.advance(post, 2.5)
    restored, _ = model.advance(reopened, 2.5)
    for left, right in zip(expected.materials, restored.materials, strict=True):
        for key in left.memory:
            np.testing.assert_array_equal(left.memory[key], right.memory[key])

    series = np.stack([model.fields(s)["displacement_m"] for s in (post, restored)])
    weights = np.eye(len(model.mesh.xyz))[-1:]
    readback = leveling(series, weights, 1, 0, positive_down=True, frame_id="synthetic",
                        observation_frame_id="synthetic", unit="m")
    expected_increment = post.displacement_m[-1] - expected.displacement_m[-1]
    np.testing.assert_array_equal(readback, [expected_increment])


def test_failed_state_keeps_memory_and_candidate(tmp_path):
    model=make(strain_limit=1e-12)
    with pytest.raises(StepFailure) as error: model.initial()
    failure=error.value
    assert 'applicability' in str(failure)
    assert failure.displacement is not None
    assert np.max(abs(failure.previous.materials[0].memory['kelvin']))==0
    assert failure.candidate_state is not None
    model.checkpoint(tmp_path/'rejected.npz',failure.candidate_state,accepted=False)
    with pytest.raises(ValueError,match='rejected trial'):model.reopen(tmp_path/'rejected.npz')


@pytest.mark.parametrize("marker", ["missing", None, 0, 1, "false"])
def test_restart_requires_explicit_boolean_acceptance(tmp_path, marker):
    model = make(strain_limit=1e-12)
    with pytest.raises(StepFailure) as error:
        model.initial()
    path = tmp_path / "rejected.npz"
    model.checkpoint(path, error.value.candidate_state, accepted=False)
    binding = path.with_suffix(".npz.binding.json")
    metadata = json.loads(binding.read_text(encoding="utf-8"))
    if marker == "missing":
        metadata.pop("accepted")
    else:
        metadata["accepted"] = marker
    binding.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="rejected trial"):
        model.reopen(path)


@pytest.mark.parametrize("accepted", [None, 0, 1, "false"])
@pytest.mark.parametrize("raw", [False, True])
def test_checkpoint_writers_reject_non_boolean_before_writing(tmp_path, accepted, raw):
    model = make()
    state, _ = model.initial()
    path = tmp_path / "state.npz"
    with pytest.raises(ValueError, match="accepted must be bool"):
        if raw:
            write_raw_checkpoint(model, path, state, accepted=accepted)
        else:
            model.checkpoint(path, state, accepted=accepted)
    assert not path.exists() and not path.with_suffix(".npz.binding.json").exists()


def test_material_change_invalidates_restart(tmp_path):
    model=make();state,_=model.initial();model.checkpoint(tmp_path/'state.npz',state)
    changed=make(variant=2.)
    with pytest.raises(ValueError,match='dependency'):changed.reopen(tmp_path/'state.npz')


def test_event_stop_exact_and_reject_duplicate():
    model=make(events=True);state,_=model.initial()
    with pytest.raises(ValueError,match='next unapplied'):model.advance(state,2.1)
    with pytest.raises(ValueError,match='unapplied exact'):model.apply_events(state)


def test_reaction_of_other_layer_to_event_is_coupled():
    model=make(events=True);state,_=model.initial();state,_=model.advance(state,2.)
    post,_=model.apply_events(state)
    # Upper layer was not excavated, but its displacement is part of same solve.
    assert np.linalg.norm(post.displacement_m[24:]-state.displacement_m[24:])>1e-8


def test_group_overlap_rejected():
    model=make()
    with pytest.raises(ValueError,match='overlapping'):
        ConstitutiveHistory(model.mesh,[model.groups[0],model.groups[0]],density=[2100,2200],gravity=9.81,
            support_cells=np.array([0]),layer_id=[0,1],patch_id=[0,0],world_identity='bad')


def test_accepted_joint_arrays_cannot_be_unfrozen():
    model=make(water=True);state,_=model.initial()
    for a in (state.displacement_m,state.support,model.groups[0].cells,state.water.pressure_pa,state.water.dilation_m3):
        with pytest.raises(ValueError):a.flags.writeable=True


def test_maxwell_continuation_matches_prior_backward_euler_tensor():
    from vkm_world.representations.world0.constitutive import DeviatoricMaxwell
    from vkm_world.representations.world0.constitutive import H,P
    K,G=2e9,7e8;eta=np.array([1e14,2e14]);dt=7e5
    law=DeviatoricMaxwell(K,G,eta)
    old=law.initial_state((2,3));strain=np.random.default_rng(191).normal(0,.001,(2,3,6))
    prior=law.trial(old,strain,dt).state
    newstrain=strain*.8
    ratio=(dt*G/eta)[:,None,None]
    expected=(prior.memory['creep']+ratio*np.einsum('ij,egj->egi',P,newstrain))/(1+ratio)
    trial=law.trial(prior,newstrain,dt)
    # Equivalent closed-form formulas use different arithmetic/projector
    # orders. At strain~1e-3 their measured roundoff is below1e-17 absolute;
    # this comparison does not assert bitwise identity of those expressions.
    np.testing.assert_allclose(trial.state.memory['creep'],expected,rtol=1e-12,atol=1e-16)
    np.testing.assert_allclose(trial.stress,np.einsum('ij,egj->egi',3*K*H+2*G*P,newstrain-expected),rtol=1e-12,atol=1e-7)
    instant=law.instantaneous(prior,newstrain)
    np.testing.assert_array_equal(instant.state.memory['creep'],prior.memory['creep'])


def test_nishihara_joint_time_refinement_has_convergent_displacement():
    # Fixed same world/load; independent step partitions, including all memories.
    results=[]
    for steps in (2,4,8):
        model=make();state,_=model.initial()
        for t in np.linspace(0,100.,steps+1)[1:]:state,_=model.advance(state,float(t))
        results.append(state.displacement_m)
    coarse=np.linalg.norm(results[1]-results[0]);fine=np.linalg.norm(results[2]-results[1])
    assert coarse>0 and fine/coarse<.8


def test_general_tangent_pressure_schur_matches_independent_dense_system():
    K=np.array([[9.,2.,1.],[-1.,8.,.5],[.1,2.,7.]])
    B=np.array([[.03,.01],[.02,-.01],[.01,.04]])
    water=WaterModel(csr_matrix(B),[.1,.2],[2.,3.],[.4,.5],[1e6,1e6],np.zeros(3),
        [[0,1,.02]],0,.01,['a','b'],'general-synthetic')
    rhs=np.array([.2,.1,.3]);dt=.5
    actual=water.trial(water.initial(),dt,lambda r:np.linalg.solve(K,r),np.diag(K),rhs,symmetric_tangent=False)
    H=np.diag(water.storage)+dt*water.L.toarray()
    full=np.block([[K,-B],[B.T,H]])
    expected=np.linalg.solve(full,np.r_[rhs,np.zeros(2)])
    np.testing.assert_allclose(actual.displacement_free,expected[:3],rtol=1e-11,atol=1e-13)
    np.testing.assert_allclose(actual.state.pressure_pa,expected[3:],rtol=1e-11,atol=1e-13)
    wrong=np.linalg.solve(np.block([[(K+K.T)/2,-B],[B.T,H]]),np.r_[rhs,np.zeros(2)])
    assert np.max(abs(wrong-expected))>1e-3


def test_inplace_operator_mutation_is_rejected_before_state_use(tmp_path):
    model=make(water=True);state,_=model.initial()
    model.water.B.data[0]*=1.1
    with pytest.raises(ValueError,match='operator/input changed'):model.advance(state,1.)
    with pytest.raises(ValueError,match='operator/input changed'):model.checkpoint(tmp_path/'bad.npz',state)


def test_identity_metadata_mutation_does_not_rewrite_binding():
    model=make();before=model.identity_payload
    external=model.identity_payload;external['world']='rewritten'
    assert model.identity_payload==before
