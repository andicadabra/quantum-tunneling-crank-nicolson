# Quantum Tunneling – Crank–Nicolson Solver for the 1D Schrödinger Equation

A Gaussian wave packet hits a narrow rectangular potential barrier. Part of the packet is
reflected, part tunnels through, although its mean kinetic energy is below the barrier height.

![Quantum tunneling](media/quantum_tunneling.gif)

## Method

The time-dependent Schrödinger equation (units with ħ = m = 1)

$$ i\,\partial_t \psi = -\tfrac{1}{2}\,\partial_x^2 \psi + V(x)\,\psi $$

is discretised with finite differences in space and the **Crank–Nicolson** scheme in time.
Crank–Nicolson is implicit, second-order accurate in time and unitary, so the norm of the wave
function is conserved. Each time step requires solving a tridiagonal linear system

$$ A\,\psi^{n+1} = B\,\psi^{n}, $$

which is done in O(N) with a self-written **Thomas algorithm**.

| Parameter | Value |
|---|---|
| Domain | x ∈ [0, 20], 250 grid points, ψ = 0 at the boundaries |
| Time step | Δt = 10⁻⁴ |
| Initial state | Gaussian packet, x₀ = 10, σ = 1, wave number p = 14 |
| Barrier | height 110, width 0.2, at x = 12 |

The result is rendered with `matplotlib.animation` and exported as an MP4 video.

## Running

```bash
pip install -r requirements.txt
python quantum_tunneling.py   # writes quantum_tunneling.mp4 (needs ffmpeg)
```

## Author

Andreas Rössler – MSc Physics student, University of Vienna
