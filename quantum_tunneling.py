import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

# -----------------------------
# 1) Space + time grid
# -----------------------------
L = 20.0
nx = 250
dx = L / nx
x = np.linspace(0, L, nx)

dt = 1e-4  # physical timestep

# -----------------------------
# 2) Potential barrier V(x)
# -----------------------------
V = np.zeros_like(x)
w, h = 0.2, 110.0
x_start = 12.0
i0 = int(x_start / dx)
i1 = int((x_start + w) / dx)
V[i0:i1] = h

# -----------------------------
# 3) Initial wavepacket u(x,0)
# -----------------------------
p = 14.0
sigma = 1.0
x0 = L / 2
u = np.exp(-((x - x0) / sigma) ** 2) / 3.0 * np.exp(1j * p * x)
u = u.astype(np.complex128)

# -----------------------------
# 4) Crank–Nicolson setup (interior points only)
# -----------------------------
N = nx - 2
Vint = V[1:-1].astype(np.complex128)

alpha = 1j * dt / (4 * dx**2)
beta  = 1j * dt / 2

# A u^{n+1} = rhs  (tridiagonal)
main_A = (1 + 2 * alpha + beta * Vint).astype(np.complex128)
off_A  = (-alpha) * np.ones(N - 1, dtype=np.complex128)

# rhs = B u^n  (tridiagonal)
main_B = (1 - 2 * alpha - beta * Vint).astype(np.complex128)
off_B  = (alpha) * np.ones(N - 1, dtype=np.complex128)

def thomas_solve(a, b, c, d):
    """Solve tridiagonal system with Thomas algorithm."""
    n = len(b)
    cp = np.empty(n - 1, dtype=np.complex128)
    dp = np.empty(n, dtype=np.complex128)

    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]

    for i in range(1, n - 1):
        denom = b[i] - a[i - 1] * cp[i - 1]
        cp[i] = c[i] / denom
        dp[i] = (d[i] - a[i - 1] * dp[i - 1]) / denom

    dp[n - 1] = (d[n - 1] - a[n - 2] * dp[n - 2]) / (b[n - 1] - a[n - 2] * cp[n - 2])

    xsol = np.empty(n, dtype=np.complex128)
    xsol[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        xsol[i] = dp[i] - cp[i] * xsol[i + 1]

    return xsol

# -----------------------------
# 5) Video settings (THIS CONTROLS "speed" in the final MP4)
# -----------------------------
fps = 80                 # playback FPS of the video
frames = 450             # number of frames in the final video
steps_per_frame = 20    # IMPORTANT: more steps/frame => wave moves faster in the video

# -----------------------------
# 6) Plot setup
# -----------------------------
fig, ax = plt.subplots(figsize=(8, 4))

line_prob, = ax.plot(x, np.abs(u)**2, lw=2, label=r"$|\psi|^2$")
V_scaled = V / (np.max(V) if np.max(V) != 0 else 1.0) * 0.8
ax.plot(x, V_scaled, lw=2, label="V (scaled)")

ax.set_xlim(8, 15)
ax.set_ylim(0, 0.8)
ax.set_xlabel("x")
ax.set_ylabel("Probability density")
ax.set_title("Quantum tunneling (Crank–Nicolson)")
ax.legend(loc="upper left")

# -----------------------------
# 7) Animation step
# -----------------------------
def update(_frame):
    global u

    for _ in range(steps_per_frame):
        u_int = u[1:-1]

        # rhs = B u^n
        rhs = main_B * u_int
        rhs[1:]  += off_B * u_int[:-1]
        rhs[:-1] += off_B * u_int[1:]

        # solve A u^{n+1} = rhs
        u_new_int = thomas_solve(off_A, main_A, off_A, rhs)

        u[1:-1] = u_new_int
        u[0] = 0
        u[-1] = 0

    line_prob.set_ydata(np.abs(u)**2)
    return (line_prob,)

ani = FuncAnimation(fig, update, frames=frames, blit=True)

# -----------------------------
# 8) Save MP4
# -----------------------------
writer = FFMpegWriter(fps=fps, bitrate=2500)
ani.save("quantum_tunneling.mp4", writer=writer)

plt.close(fig)
print("Saved: quantum_tunneling.mp4")
