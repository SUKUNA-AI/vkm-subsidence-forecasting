import numpy as np
import pytest
from scipy.sparse.linalg import aslinearoperator

from vkm_world.representations.world0.event_sensitivity import event_chain_jvp, event_chain_vjp


def test_rectangular_event_pullback_includes_old_memory_and_control():
    # The first map exposes one newly registered coordinate. The second map
    # mixes it with retained old memory and one prescribed event control.
    event = aslinearoperator(np.array([[1.,0.,0.],[0.,1.,0.],[.25,-.6,2.]]))
    step = aslinearoperator(np.array([[1.,.2,.3,0.],[.1,1.,-.7,-.5]]))
    path = (event,step)
    direction = np.array([-.31,.7])
    controls = (np.array([.055]),np.array([-.17]))
    objectives = (np.array([.14,-.2]),np.array([0.,.6,-.3]),np.array([.7,-.1]))
    states = event_chain_jvp(path,direction,controls)
    grad_initial,grad_controls = event_chain_vjp(path,objectives)
    computed = grad_initial@direction + sum(g@v for g,v in zip(grad_controls,controls,strict=True))
    expected = sum(g@v for g,v in zip(objectives,states,strict=True))
    assert abs(computed-expected)<1e-14
    assert abs(grad_controls[0][0])>1e-3


def test_event_rejects_stale_input_and_undefined_terminal_layout():
    op = aslinearoperator(np.eye(3))
    with pytest.raises(ValueError,match="input layout"):
        event_chain_jvp([op],np.zeros(1),[np.zeros(1)])
    with pytest.raises(ValueError,match="another state layout"):
        event_chain_vjp([op],[np.zeros(2),np.zeros(2)])
