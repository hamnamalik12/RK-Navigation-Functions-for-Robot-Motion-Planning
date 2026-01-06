import numpy as np
import matplotlib.pyplot as plt
from math import hypot

# Parameters 
start = np.array([-8.0, 0.0])
goal  = np.array([ 8.0, 0.0])
boundary_center = np.array([0.0, 0.0])
boundary_radius = 10.0
obstacles = [
    (np.array([0.0, 4.0]), 3.5),
    (np.array([0.0, -4.0]), 3.5),
]

# Navigation function shaping parameter
k = 50.0  # typical values: 1..8; larger -> sharper near obstacles

# Step size and integration settings (I chose conservative defaults)
alpha = 0.1       # nominal step size (you can change this)
max_iters = 20000
tol_goal = 1e-3
finite_diff_h = 1e-6

# Helper functions
def gamma(q, q_goal):
    """Attractive term: squared distance to goal"""
    return np.sum((q - q_goal)**2)


def beta_i_for_circle(q, center, radius):
    """Obstacle or boundary term for a circle.
       For obstacles (we want positive outside obstacle):
           beta = ||q - c||^2 - r^2  (positive outside, zero on boundary)
       For workspace boundary (we want positive inside workspace):
           beta_boundary = R^2 - ||q - c||^2  (positive inside, zero on boundary)
    """
    return np.sum((q - center)**2) - radius**2


def beta_total(q, boundary_center, boundary_radius, obstacles):
    """Total beta(q) = beta_boundary * product(beta_obstacles)
       We use beta_boundary = R^2 - ||q - c||^2 to be positive inside workspace.
    """
    # boundary term (positive inside workspace)
    beta_boundary = boundary_radius**2 - np.sum((q - boundary_center)**2)
    # product of obstacle terms (positive outside obstacles)
    prod = 1.0
    for (c, r) in obstacles:
        prod *= (np.sum((q - c)**2) - r**2)
    return beta_boundary * prod


def phi(q, q_goal, boundary_center, boundary_radius, obstacles, k=4.0):
    """Rimon-Koditschek navigation function value at point q"""
    g = gamma(q, q_goal)
    b = beta_total(q, boundary_center, boundary_radius, obstacles)
    # To avoid numerical issues, ensure non-negative inside pow; though b may be negative if q inside obstacle
    # The classical NF expects q in free space (inside workspace and outside obstacles).
    denom = (g**k + max(b, 1e-12))**(1.0 / k)
    return g / denom


def grad_phi(q, *args, h=1e-6, **kwargs):
    """Numerical gradient of phi at q using central finite differences."""
    q = np.asarray(q, dtype=float)
    fx = phi(q, *args, **kwargs)
    grad = np.zeros(2)
    for i in range(2):
        dq = np.zeros(2)
        dq[i] = h
        f_plus = phi(q + dq, *args, **kwargs)
        f_minus = phi(q - dq, *args, **kwargs)
        grad[i] = (f_plus - f_minus) / (2*h)
    return grad

# grid for plotting
n = 300
x = np.linspace(-10, 10, n)
y = np.linspace(-10, 10, n)
X, Y = np.meshgrid(x, y)
Z = np.zeros_like(X)

for i in range(n):
    for j in range(n):
        q = np.array([X[i, j], Y[i, j]])
        # If point is outside boundary or inside obstacle, mark with high potential for plotting clarity
        beta_val = beta_total(q, boundary_center, boundary_radius, obstacles)
        # guard: if outside workspace or inside obstacle, set NaN or large
        if beta_val <= 0:
            Z[i, j] = np.nan  # we'll mask this later
        else:
            Z[i, j] = phi(q, goal, boundary_center, boundary_radius, obstacles, k=k)

traj = [start.copy()]
q = start.copy()

for it in range(max_iters):
    # stop if goal reached
    if np.linalg.norm(q - goal) < tol_goal:
        print(f"Converged to goal in {it} iterations.")
        break

    # compute gradient
    grad = grad_phi(q, goal, boundary_center, boundary_radius, obstacles, k)
    normg = np.linalg.norm(grad)

    # hybrid update
    if normg < 1e-6:
        # small step toward goal if gradient tiny
        q += 0.05 * (goal - q) / np.linalg.norm(goal - q)
    else:
        # move proportional to gradient
        q = q - alpha * grad

    traj.append(q.copy())

    # safety: if q goes outside workspace
    if np.sum((q - boundary_center)**2) > (boundary_radius + 1e-6)**2:
        print(f"Left workspace at iteration {it}. Stopping.")
        break
else:
    print(f"Reached max iterations ({max_iters}).")

traj = np.array(traj)


plt.figure(figsize=(8, 8))
# Plot potential contours (masked where NaN)
Z_masked = np.ma.array(Z, mask=np.isnan(Z))
cs = plt.contourf(X, Y, Z_masked, levels=60, cmap='viridis')
plt.colorbar(cs, label='Navigation function φ(q)')

# Draw workspace boundary
theta = np.linspace(0, 2*np.pi, 300)
bx = boundary_center[0] + boundary_radius * np.cos(theta)
by = boundary_center[1] + boundary_radius * np.sin(theta)
plt.plot(bx, by, 'k--', linewidth=1.2, label='workspace boundary')

# Draw obstacles
for (c, r) in obstacles:
    ox = c[0] + r * np.cos(theta)
    oy = c[1] + r * np.sin(theta)
    plt.fill(ox, oy, color='white', edgecolor='red', alpha=0.9, label='obstacle' if 'obstacle' not in plt.gca().get_legend_handles_labels()[1] else '')
    plt.plot(ox, oy, 'r-', linewidth=1.2)

# Plot start and goal
plt.plot(start[0], start[1], 'go', markersize=8, label='start')
plt.plot(goal[0], goal[1], 'bo', markersize=8, label='goal')

# Plot trajectory
plt.plot(traj[:, 0], traj[:, 1], '-w', linewidth=2, label='trajectory')
plt.scatter(traj[::max(1, len(traj)//50), 0], traj[::max(1, len(traj)//50), 1], c='white', s=10)

plt.xlim(-11, 11)
plt.ylim(-11, 11)
plt.gca().set_aspect('equal', 'box')
plt.title('Rimon–Koditschek Navigation Function — Trajectory (no animation)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# Print final status
print(f"Start: {start}, Goal: {goal}")
print(f"Trajectory length (steps): {len(traj)}")
print(f"Final position: {traj[-1]}")
print(f"Distance to goal: {np.linalg.norm(traj[-1] - goal):.6f}")
