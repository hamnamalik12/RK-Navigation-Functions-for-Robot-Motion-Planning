# navigation_trail.py
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from rk_environments_2d import create_task4a_envs

def navigation_function(q, goal, obstacles, K=3):
    gamma = np.linalg.norm(q - goal)**2
    beta_total = 1.0

    for obs in obstacles:
        c = np.array(obs['center'])
        r = obs['radius']
        if obs['is_boundary']:
            beta_i = r**2 - np.linalg.norm(q - c)**2
        else:
            beta_i = np.linalg.norm(q - c)**2 - r**2
        beta_i = max(beta_i, 1e-4)  # prevent negative or zero
        beta_total *= beta_i

    phi = gamma / (np.abs(gamma**K + beta_total)**(1/K) + 1e-8)
    return phi

def gradient_phi(q, goal, obstacles, K=3, epsilon=1e-4):
    grad = np.zeros_like(q, dtype=float)
    for i in range(len(q)):
        dq = np.zeros_like(q)
        dq[i] = epsilon
        grad[i] = (navigation_function(q + dq, goal, obstacles, K) - 
                   navigation_function(q - dq, goal, obstacles, K)) / (2 * epsilon)
    # Normalize gradient to prevent huge jumps
    norm = np.linalg.norm(grad)
    if norm > 1.0:
        grad = grad / norm
    return grad

# Robot motion simulation
def simulate_motion(env, alpha=0.8, tol=0.05, max_steps=100000):
    q = np.array(env.start, dtype=float)
    goal = np.array(env.goal, dtype=float)
    trajectory = [q.copy()]

    for _ in range(max_steps):
        grad = gradient_phi(q, goal, env.obstacles)
        q = q - alpha * grad
        trajectory.append(q.copy())
        if np.linalg.norm(q - goal) < tol:
            break

    return np.array(trajectory)

# Animated plot with trail
def animate_trajectory(env, trajectory, grid_size=100, K=10): #increase k to speed up the traj
    x = np.linspace(-env.width/2, env.width/2, grid_size)
    y = np.linspace(-env.height/2, env.height/2, grid_size)
    X, Y = np.meshgrid(x, y)
    Z = np.zeros_like(X)

    for i in range(grid_size):
        for j in range(grid_size):
            q = np.array([X[i, j], Y[i, j]])
            Z[i, j] = navigation_function(q, env.goal, env.obstacles, K)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.contourf(X, Y, Z, levels=50, cmap='viridis')
    plt.colorbar(ax.contourf(X, Y, Z, levels=50, cmap='viridis'), ax=ax, label='φ(q)')

    # Draw obstacles
    for obs in env.obstacles:
        color = 'black' if obs['is_boundary'] else 'red'
        circle = plt.Circle(obs['center'], obs['radius'], color=color, alpha=0.5)
        ax.add_patch(circle)

    # Start and goal
    ax.plot(env.start[0], env.start[1], 'go', markersize=8, label='Start')
    ax.plot(env.goal[0], env.goal[1], 'bo', markersize=8, label='Goal')

    # Robot marker and trail line
    robot_dot, = ax.plot([], [], 'wo', markersize=6, label='Robot')
    trail_line, = ax.plot([], [], 'w-', linewidth=2, label='Trajectory')
    info_box = ax.text(0.02, 0.95, '', transform=ax.transAxes, color='white',
                   fontsize=10, verticalalignment='top',
                   bbox=dict(facecolor='black', alpha=0.6, boxstyle='round'))
    
    ax.set_xlim(-env.width/2, env.width/2)
    ax.set_ylim(-env.height/2, env.height/2)
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_title('Navigation Function φ(q) with Robot Trajectory')
    ax.grid(True)
    ax.legend()
    ax.set_aspect('equal')

    # Animation update function
    def update(frame):
        robot_dot.set_data([trajectory[frame,0]], [trajectory[frame,1]])
        trail_line.set_data(trajectory[:frame+1,0], trajectory[:frame+1,1])
        info_text = (f"Start: ({env.start[0]:.2f}, {env.start[1]:.2f})\n"
                 f"Goal: ({env.goal[0]:.2f}, {env.goal[1]:.2f})\n"
                 f"Robot: ({trajectory[frame,0]:.2f}, {trajectory[frame,1]:.2f})")
        info_box.set_text(info_text)
        return robot_dot, trail_line

    ani = animation.FuncAnimation(fig, update, frames=len(trajectory),
                                  interval=50, blit=True, repeat=False)
    plt.show()

# Main execution with user input
if __name__ == "__main__":
    environments = create_task4a_envs()

    while True:
        env_choice = input("Enter environment number (1, 2, 3) or 'q' to quit: ")
        if env_choice.lower() == 'q':
            break
        if env_choice not in ['1', '2', '3']:
            print("Invalid input! Enter 1, 2, or 3.")
            continue

        env_id = int(env_choice)
        env = environments[env_id]
        print(f"Simulating Environment {env_id}...")

        trajectory = simulate_motion(env, alpha=0.5)
        animate_trajectory(env, trajectory)
