import matplotlib.pyplot as plt

class Environment:
    def __init__(self, width=20, height=20):
        self.width = width
        self.height = height
        self.obstacles = []
        self.start = None
        self.goal = None

    def add_obstacle(self, center, radius, is_boundary=False):
        self.obstacles.append({'center': center, 'radius': radius, 'is_boundary': is_boundary})

    def set_start(self, start):
        self.start = start

    def set_goal(self, goal):
        self.goal = goal

    def plot_environment(self):
        fig, ax = plt.subplots()
        ax.set_xlim(-self.width/2, self.width/2)
        ax.set_ylim(-self.height/2, self.height/2)

        for obs in self.obstacles:
            color = 'black' if obs['is_boundary'] else 'red'
            circle = plt.Circle(obs['center'], obs['radius'], color=color, alpha=0.5)
            ax.add_patch(circle)

        if self.start:
            ax.plot(*self.start, 'go', markersize=10, label='Start')
        if self.goal:
            ax.plot(*self.goal, 'bo', markersize=10, label='Goal')

        ax.set_aspect('equal')
        ax.grid(True)
        ax.legend()
        plt.show()

def create_task4a_envs():
    envs = {}

    # Environment 1
    env1 = Environment()
    env1.add_obstacle((0, 0), 10, is_boundary=True)
    env1.add_obstacle((0, 4), 3.5)
    env1.add_obstacle((0, -4), 3.5)
    env1.set_start((-8, 0))
    env1.set_goal((8, 0))
    envs[1] = env1

    # Environment 2
    env2 = Environment()
    env2.add_obstacle((0, 0), 10, is_boundary=True)
    env2.add_obstacle((0, 5), 2)
    env2.add_obstacle((-4, 1), 2)
    env2.add_obstacle((4, 1), 2)
    env2.set_start((0, 0))
    env2.set_goal((0, 9))
    envs[2] = env2

    # Environment 3
    env3 = Environment()
    env3.add_obstacle((0, 0), 10, is_boundary=True)
    env3.add_obstacle((0, 5), 1.5)
    env3.add_obstacle((3, 1), 2)
    env3.add_obstacle((-4, -2), 1)
    env3.add_obstacle((2, -4), 2)
    env3.add_obstacle((-1, -6), 2)
    env3.set_start((-6.8, -6.8))
    env3.set_goal((6.8, 6.8))
    envs[3] = env3

    return envs

if __name__ == "__main__":
    environments = create_task4a_envs()
    for env_id, env in environments.items():
        print(f"Plotting Environment {env_id}")
        env.plot_environment()
