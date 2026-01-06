import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # registers 3D projection
import sys

env_obstacles = {
    5: [
        {"ID": "B0", "Type": "sphere", "Center": (0, 0, 0), "Radius": 10, "IsBoundary": True},
        {"ID": "O1", "Type": "sphere", "Center": (-5, -3, 0), "Radius": 2.8, "IsBoundary": False},
        {"ID": "O2", "Type": "sphere", "Center": (0, 0.5, 0.8), "Radius": 2.4, "IsBoundary": False},
        {"ID": "O3", "Type": "sphere", "Center": (5, 3, 0), "Radius": 2.6, "IsBoundary": False},
        {"ID": "O4", "Type": "sphere", "Center": (1.5, -1, 0.8), "Radius": 1.6, "IsBoundary": False},
    ],
    6: [
        {"ID": "B0", "Type": "sphere", "Center": (0, 0, 0), "Radius": 10, "IsBoundary": True},
        {"ID": "O1", "Type": "sphere", "Center": (0, 5, 0), "Radius": 2.2, "IsBoundary": False},
        {"ID": "O2", "Type": "sphere", "Center": (-4, 1, 0), "Radius": 2.2, "IsBoundary": False},
        {"ID": "O3", "Type": "sphere", "Center": (4, 1, 0), "Radius": 2.2, "IsBoundary": False},
        {"ID": "O4", "Type": "sphere", "Center": (0, 0, 4.5), "Radius": 2, "IsBoundary": False},
    ],
    7: [
        {"ID": "B0", "Type": "sphere", "Center": (0, 0, 0), "Radius": 10, "IsBoundary": True},
        {"ID": "O1", "Type": "sphere", "Center": (0, 5, 0), "Radius": 2, "IsBoundary": False},
        {"ID": "O2", "Type": "sphere", "Center": (-4, 1, 0), "Radius": 2, "IsBoundary": False},
        {"ID": "O3", "Type": "sphere", "Center": (4, 1, 0), "Radius": 2, "IsBoundary": False},
        {"ID": "O4", "Type": "sphere", "Center": (0, 0, 5), "Radius": 2, "IsBoundary": False},
        {"ID": "O5", "Type": "sphere", "Center": (0, 0, -5), "Radius": 2, "IsBoundary": False},
    ],
}

start_goal = {
    5: {"Start": (-9, -1, -1), "Goal": (9, 1, 1)},
    6: {"Start": (-6.9, 0, -6.9), "Goal": (6.9, 0, 6.9)},
    7: {"Start": (0,0,-7.3), "Goal": (0,0,7.3)}
}

# Parameters
k = 5        # shaping parameter (higher -> sharper) 
alpha = 0.02     # step size
max_iters = 50000
tol_goal = 1e-3
finite_diff_h = 1e-6
tiny_grad_thresh = 1e-6

# Navigation function (n-D)
def gamma(q, q_goal):
    """Attractive term: squared distance to goal"""
    return np.sum((q - q_goal) ** 2)

def beta_obstacle_term(q, center, radius):
    """For obstacle: positive outside obstacle; zero on obstacle surface."""
    return np.sum((q - center) ** 2) - radius**2

def beta_boundary_term(q, center, radius):
    """For workspace boundary: positive inside workspace (R^2 - ||q-c||^2)"""
    return radius**2 - np.sum((q - center) ** 2)

def beta_total(q, boundary_center, boundary_radius, obstacles_list):
    b_boundary = beta_boundary_term(q, boundary_center, boundary_radius)
    prod = 1.0
    for (c, r) in obstacles_list:
        # strong repulsion inside obstacle
        b_i = beta_obstacle_term(q, c, r)
        if b_i <= 0:
            b_i = 1e-2
        prod *= b_i
    return b_boundary * prod


def phi(q, q_goal, boundary_center, boundary_radius, obstacles_list, k=k):
    """Rimon–Koditschek navigation function for n-D points."""
    g = gamma(q, q_goal)
    b = beta_total(q, boundary_center, boundary_radius, obstacles_list)
    # ensure non-negative in denom to avoid NaNs; classical NF assumes q in free space
    denom = (g**k + max(b, 1e-12))**(1.0 / k)
    return g / denom

def grad_phi(q, q_goal, boundary_center, boundary_radius, obstacles_list, h=finite_diff_h):
    """Numerical gradient via central finite differences in n-D"""
    q = np.asarray(q, dtype=float)
    n = q.size
    grad = np.zeros(n)
    for i in range(n):
        dq = np.zeros(n)
        dq[i] = h
        f_plus = phi(q + dq, q_goal, boundary_center, boundary_radius, obstacles_list)
        f_minus = phi(q - dq, q_goal, boundary_center, boundary_radius, obstacles_list)
        grad[i] = (f_plus - f_minus) / (2 * h)
    return grad

def build_env(env_id):
    if env_id not in env_obstacles:
        raise ValueError(f"Environment {env_id} not available. Choose from: {list(env_obstacles.keys())}")
    raw = env_obstacles[env_id]
    # Extract boundary (assumes exactly one IsBoundary True)
    boundary = [o for o in raw if o.get("IsBoundary", False)]
    if len(boundary) != 1:
        raise ValueError("Expect exactly one boundary sphere per environment.")
    b = boundary[0]
    boundary_center = np.array(b["Center"], dtype=float)
    boundary_radius = float(b["Radius"])
    # obstacles list: exclude boundary
    obs_list = []
    for o in raw:
        if not o.get("IsBoundary", False):
            obs_list.append((np.array(o["Center"], dtype=float), float(o["Radius"])))
    sg = start_goal.get(env_id)
    if sg is None:
        raise ValueError("No start/goal defined for environment {}".format(env_id))
    start = np.array(sg["Start"], dtype=float)
    goal = np.array(sg["Goal"], dtype=float)
    return boundary_center, boundary_radius, obs_list, start, goal

def is_in_free_space(q, boundary_center, boundary_radius, obstacles_list):
    # inside workspace?
    if np.sum((q - boundary_center)**2) > boundary_radius**2:
        return False, "outside boundary"
    # outside all obstacles?
    for c, r in obstacles_list:
        if np.sum((q - c)**2) <= r**2:
            return False, "inside obstacle"
    return True, "free"

def run_planner(boundary_center, boundary_radius, obstacles_list, start, goal):
    """
    Run the Rimon–Koditschek planner safely in 3D.
    Avoids penetrating obstacles using adaptive step size.
    """
    q = start.copy()
    traj = [q.copy()]
    
    for it in range(int(max_iters)):
        # Check convergence
        dist_to_goal = np.linalg.norm(q - goal)
        if dist_to_goal < tol_goal:
            print(f"Converged to goal in {it} iterations.")
            break

        # Compute gradient
        grad = grad_phi(q, goal, boundary_center, boundary_radius, obstacles_list)
        normg = np.linalg.norm(grad)

        if normg < tiny_grad_thresh:
            # small gradient -> direct move toward goal
            direction = goal - q
            nd = np.linalg.norm(direction)
            if nd < 1e-12:
                print("Stuck at goal (numerical).")
                break
            step = 0.05 * direction / nd
        else:
            # adaptive step toward negative gradient
            step = -alpha * grad / (normg + 1e-12)

        # Predict new position
        q_new = q + step

        # Check if new position is in free space
        free, reason = is_in_free_space(q_new, boundary_center, boundary_radius, obstacles_list)
        step_scale = 1.0
        while not free and step_scale > 1e-4:
            # Reduce step until free
            step_scale *= 0.5
            q_new = q + step * step_scale
            free, _ = is_in_free_space(q_new, boundary_center, boundary_radius, obstacles_list)

        if not free:
            # Could not find free step, stay in place and try direct goal
            direction = goal - q
            nd = np.linalg.norm(direction)
            if nd > 1e-12:
                q_new = q + 0.05 * direction / nd
            else:
                print(f"Stuck at iteration {it}.")
                break

        q = q_new
        traj.append(q.copy())

        # Safety: leave workspace?
        if np.sum((q - boundary_center)**2) > (boundary_radius + 1e-6)**2:
            print(f"Left workspace at iteration {it}. Stopping.")
            break

    else:
        print(f"Reached max iterations ({max_iters}).")

    return np.array(traj)

def plot_scene(boundary_center, boundary_radius, obstacles_list, start, goal, traj, elev=30, azim=30):
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    # Draw workspace boundary (wireframe sphere)
    u = np.linspace(0, 2 * np.pi, 60)
    v = np.linspace(0, np.pi, 30)
    x = boundary_radius * np.outer(np.cos(u), np.sin(v)) + boundary_center[0]
    y = boundary_radius * np.outer(np.sin(u), np.sin(v)) + boundary_center[1]
    z = boundary_radius * np.outer(np.ones_like(u), np.cos(v)) + boundary_center[2]
    ax.plot_wireframe(x, y, z, rstride=2, cstride=2, alpha=0.15, linewidth=0.8)

    # Draw obstacles as semi-transparent surfaces
    for idx, (c, r) in enumerate(obstacles_list):
        # sphere surface
        xs = r * np.outer(np.cos(u), np.sin(v)) + c[0]
        ys = r * np.outer(np.sin(u), np.sin(v)) + c[1]
        zs = r * np.outer(np.ones_like(u), np.cos(v)) + c[2]
        ax.plot_surface(xs, ys, zs, alpha=0.6, linewidth=0, antialiased=True)
        # center marker
        ax.scatter([c[0]], [c[1]], [c[2]], s=20)

    # start & goal
    ax.scatter([start[0]], [start[1]], [start[2]], color='green', s=80, label='start')
    ax.scatter([goal[0]], [goal[1]], [goal[2]], color='blue', s=80, label='goal')

    # trajectory
    if traj.shape[0] > 1:
        ax.plot(traj[:,0], traj[:,1], traj[:,2], color='black', linewidth=2, label='trajectory')
        ax.scatter(traj[::max(1, len(traj)//60),0], traj[::max(1, len(traj)//60),1], traj[::max(1, len(traj)//60),2], s=10, color='black')

    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.set_title('Rimon–Koditschek NF — 3D environment')
    ax.legend()
    # nice equal aspect for 3D (approx)
    max_range = max(boundary_radius*2, 
                    np.ptp(traj[:,0]) if traj.shape[0]>0 else 0,
                    np.ptp(traj[:,1]) if traj.shape[0]>0 else 0,
                    np.ptp(traj[:,2]) if traj.shape[0]>0 else 0)
    mid_x = boundary_center[0]; mid_y = boundary_center[1]; mid_z = boundary_center[2]
    ax.set_xlim(mid_x - max_range/2, mid_x + max_range/2)
    ax.set_ylim(mid_y - max_range/2, mid_y + max_range/2)
    ax.set_zlim(mid_z - max_range/2, mid_z + max_range/2)
    ax.view_init(elev=elev, azim=azim)
    plt.show()

def main():
    try:
        choice = input("Choose environment (5, 6, or 7) [default 5]: ").strip()
        if choice == "":
            choice = "5"
        env_id = int(choice)
    except Exception:
        print("Invalid input. Choose 5, 6, or 7.")
        return

    if env_id not in env_obstacles:
        print("Invalid environment. Available:", list(env_obstacles.keys()))
        return

    boundary_center, boundary_radius, obstacles_list, start, goal = build_env(env_id)
    print(f"Environment {env_id} selected.")
    print(f"Boundary center {boundary_center}, radius {boundary_radius}")
    print(f"{len(obstacles_list)} obstacles loaded.")
    print(f"Start: {start}, Goal: {goal}")

    free_start, reason = is_in_free_space(start, boundary_center, boundary_radius, obstacles_list)
    free_goal, reason_g = is_in_free_space(goal, boundary_center, boundary_radius, obstacles_list)
    if not free_start:
        print("WARNING: Start point is not in free space:", reason)
    if not free_goal:
        print("WARNING: Goal point is not in free space:", reason_g)

    traj = run_planner(boundary_center, boundary_radius, obstacles_list, start, goal)
    print(f"Trajectory steps: {len(traj)}")
    print(f"Final position: {traj[-1]}")
    print(f"Distance to goal: {np.linalg.norm(traj[-1] - goal):.6f}")
    plot_scene(boundary_center, boundary_radius, obstacles_list, start, goal, traj)

if __name__ == "__main__":
    main()
