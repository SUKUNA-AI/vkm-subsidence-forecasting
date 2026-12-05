"""Chronological matrix-free tangent and transpose pullback through events."""
import numpy as np


def _checked_vector(value, name):
    a = np.asarray(value)
    if a.ndim != 1 or a.dtype != np.float64 or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite FP64 vector")
    return a


def event_chain_jvp(steps, initial_direction, control_directions):
    """Apply ordered Jacobians from inputs [state, control] to the next state.

    Each step uses the physical branch on which its Jacobian was bound.
    The state dimensions can differ on either side of an event.
    """
    initial = _checked_vector(initial_direction, "initial direction")
    nodes = [initial.copy()]
    for step, control in zip(steps, control_directions, strict=True):
        controls = _checked_vector(control, "control direction")
        previous = nodes[-1]
        if step.shape[1] != len(previous)+len(controls):
            raise ValueError("the event input layout differs from the preceding state and control")
        updated = _checked_vector(step.matvec(np.r_[previous, controls]), "next direction")
        if len(updated) != step.shape[0]:
            raise ValueError("the event result differs from the successor layout")
        nodes.append(updated)
    return tuple(nodes)


def event_chain_vjp(steps, node_covectors):
    """Return initial-state and control covectors for an additive path goal."""
    steps = tuple(steps)
    partials = tuple(_checked_vector(value, "goal covector") for value in node_covectors)
    if len(partials) != len(steps)+1:
        raise ValueError("one goal covector is required per ordered state")
    accumulated = partials[-1].copy()
    controls = []
    for step, previous in zip(reversed(steps), reversed(partials[:-1]), strict=True):
        if step.shape[0] != len(accumulated) or step.shape[1] < len(previous):
            raise ValueError("the event transpose is bound to another state layout")
        pullback = _checked_vector(step.rmatvec(accumulated), "event pullback")
        if len(pullback) != step.shape[1]:
            raise ValueError("the event transpose returned a different input layout")
        parent = len(previous)
        accumulated = previous + pullback[:parent]
        controls.append(pullback[parent:].copy())
    return accumulated, tuple(reversed(controls))
