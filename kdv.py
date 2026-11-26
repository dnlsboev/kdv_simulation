"""Explicit finite-difference schemes for periodic Korteweg–de Vries (KdV)."""
import numpy as np


def periodic_grid(length: float, 
                  final_time: float, 
                  n: int, 
                  beta: float,
                  dispersive_ratio: float = 0.1):
    """Return periodic spatial nodes and time nodes with beta*dt/dx**3 <= dispersive_ratio.

    The ratio is a step-size heuristic, not a nonlinear stability guarantee.
    """
    if not (all(np.isfinite(v) for v in (length, final_time, beta, dispersive_ratio))
            and length > 0 
            and final_time > 0 
            and isinstance(n, (int, np.integer))
            and n >= 5 
            and beta > 0 
            and dispersive_ratio > 0):
        raise ValueError("Require positive parameters and at least five spatial nodes")
    
    dx = length / n
    
    steps = max(1, int(np.ceil(beta * final_time / (dispersive_ratio * dx**3))))
    
    return np.linspace(0, length, n, endpoint=False), np.linspace(0, final_time, steps + 1)


def lax_wendroff_step(u: np.ndarray, 
                      dx: float, 
                      dt: float, 
                      beta: float) -> np.ndarray:
    """One two-stage step using staggered spatial and temporal half-nodes."""
    # Predictor: half-time layer at x_(j+1/2).
    third = np.roll(u, -2) - 3 * np.roll(u, -1) + 3 * u - np.roll(u, 1)
    
    aux = (np.roll(u, -1) + u) / 2 - dt / (4 * dx) * (
        np.roll(u**2, -1) - u**2 + 2 * beta * third / dx**2
        )
    
    # Corrector: full-time layer at x_j.
    third = np.roll(aux, -1) - 3 * aux + 3 * np.roll(aux, 1) - np.roll(aux, 2)
    return u - dt / (2 * dx) * (
        aux**2 - np.roll(aux**2, 1) + 2 * beta * third / dx**2
    )


def explicit_step(previous: np.ndarray, current: np.ndarray,
                  dx: float, dt: float, beta: float) -> np.ndarray:
    """One centered three-level explicit step."""
    
    third = (np.roll(current, -2) - 2 * np.roll(current, -1)
             + 2 * np.roll(current, 1) - np.roll(current, 2))
    convection = current * (np.roll(current, -1) - np.roll(current, 1))
    
    return previous - dt / dx * convection - beta * dt / dx**3 * third


def solve(u0: np.ndarray, 
          dx: float, 
          dt: float, 
          steps: int, 
          beta: float,
          method: str = "explicit") -> np.ndarray:
    """Return the solution history, including the initial layer.

    The explicit scheme uses one Lax–Wendroff step to initialize its second layer.
    Nonfinite values raise an exception; finite values alone do not imply stability.
    """

    u0 = np.asarray(u0, dtype=float)
    if u0.ndim != 1 or u0.size < 5 or not np.all(np.isfinite(u0)):
        raise ValueError("u0 must be a finite vector with at least five entries")
    
    if not (np.isfinite(dx) 
            and np.isfinite(dt) 
            and np.isfinite(beta)
            and dx > 0 
            and dt > 0 
            and beta > 0 
            and isinstance(steps, (int, np.integer))
            and steps >= 1):
        raise ValueError("Invalid grid or equation parameters")
    
    if method not in ("explicit", "lax-wendroff"):
        raise ValueError(f"Unknown method: {method}")
    
    history = np.empty((steps + 1, u0.size))
    history[0] = u0
    for i in range(1, steps + 1):
        with np.errstate(over="ignore", invalid="ignore"):
            if method == "explicit" and i >= 2:
                layer = explicit_step(history[i-2], history[i-1], dx, dt, beta)
            else:
                layer = lax_wendroff_step(history[i-1], dx, dt, beta)
        
        if not np.all(np.isfinite(layer)):
            raise FloatingPointError(f"Nonfinite solution at time step {i}")
        
        history[i] = layer
    return history


def invariants(history: np.ndarray, 
               dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Periodic quadrature for the continuous mass and squared L2 norm."""

    return dx * np.sum(history, axis=1), dx * np.sum(history**2, axis=1)
