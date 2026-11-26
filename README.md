# KdV Soliton Simulation

A numerical study of the periodic Korteweg–de Vries (KdV) 
equation using two explicit finite-difference schemes implemented 
in Python with NumPy.

The project originated as an university numerical methods assignment 
and has been revised to make the experiments reproducible. 
It includes the original cosine-profile experiment, 
diagnostics of conservation laws.

![Profiles of solution computed by the two schemes](figures/profiles.png)

<div align="center">
![GIF animation of solution](figures/soliton.gif)
<\div>

![Space-time evolution computed by the two schemes](figures/evolution.png)

## Karteveg—de Vries equation

The KdV equation is

$$
u_t + uu_x + \beta u_{xxx}=0,
$$

with periodic boundary conditions. 
The original experiment uses 
$u(x,0)=\cos(\pi x)$, $L=2$, $\beta=4.84\times 10^{-4}$ and $T=6/\pi$.

Two discretizations are implemented:

- **Explicit:** a centered three-level explicit scheme, initialized with a single two-stage step.
- **Lax–Wendroff-type scheme:** a two-stage explicit predictor–corrector scheme on staggered nodes.

The spatial grid excludes the duplicate right endpoint. 
The time step is chosen using the heuristic $\beta\tau/h^3\le 0.1$; 
this is not a general nonlinear stability condition. 
Full solution histories are retained for visualization.

## Numerical results

For the cosine profile on 300 spatial nodes and 31'199 time layers:

| Diagnostic | Explicit | Lax–Wendroff |
|---|---:|---:|
| Maximum absolute solution value | 2.689238 | 2.663209 |
| Maximum absolute mass drift | 1.125e-15 | 6.158e-16 |
| Maximum absolute squared L2-norm drift | 1.187774e-02 | 2.925069e-03 |

![Squared L2 norm conservation](figures/conservation.png)

## Run the experiments

Python 3.10 or newer is recommended.

```sh
python -m venv .venv
# Activate the environment (macOS / Linux):
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter notebook Solitons.ipynb
```

On Windows, activate the environment with 
`.venv\Scripts\activate` (Command Prompt) 
or `.venv\Scripts\Activate.ps1` (PowerShell).

Open the notebook from the repository root and run all cells. 
The static figures and numerical outputs are already included.

## Repository structure

```text
kdv.py             # Finite-difference stencils, grid, and solver
Solitons.ipynb     # Mathematical setup and numerical experiments
figures/           # Reproducible plots
requirements.txt   # Python dependencies
```

## Scope

This is an educational scientific-computing project. 
Both schemes are explicit, and the dispersive term imposes 
a restrictive time step on fine grids. 
The tests demonstrate behavior on selected examples 
rather than general guarantees of convergence or stability.
