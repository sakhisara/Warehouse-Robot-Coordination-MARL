import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def draw_warehouse(env, paths=None, title="Warehouse Robot Coordination"):
    state = env.get_state()

    size = state["size"]
    robots = state["positions"]
    goals = state["goals"]

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.set_xlim(-0.5, size - 0.5)
    ax.set_ylim(size - 0.5, -0.5)

    ax.set_xticks(range(size))
    ax.set_yticks(range(size))
    ax.grid(True)

    # Static shelves.
    for r, c in state["static_obstacles"]:
        ax.scatter(c, r, marker="s", s=300, color="gray")

    # Dynamic obstacles.
    for r, c in state["dynamic_obstacles"]:
        ax.scatter(c, r, marker="X", s=180, color="black")

    # Planned paths.
    if paths:
        for i, path in enumerate(paths):
            xs = [p[1] for p in path]
            ys = [p[0] for p in path]
            ax.plot(xs, ys, "--", alpha=0.5, label=f"Path {i}")

    # Goals.
    for i, goal in enumerate(goals):
        if goal is None:
            continue
        ax.scatter(
            goal[1], goal[0],
            marker="*", s=200,
            label=f"Goal {i}"
        )

    # Robots.
    for i, position in enumerate(robots):
        ax.scatter(
            position[1], position[0],
            marker="o", s=180,
            edgecolors="black",
            label=f"Robot {i}"
        )

        ax.text(
            position[1], position[0],
            str(i),
            ha="center",
            va="center",
            color="white"
        )

    ax.set_title(title)
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))

    plt.tight_layout()
    return fig, ax


def animate_paths(env, paths, save_path=None):
    """Animate precomputed paths."""

    fig, ax = plt.subplots(figsize=(8, 8))

    size = env.size

    max_time = max(len(path) for path in paths)

    def update(frame):
        ax.clear()

        ax.set_xlim(-0.5, size - 0.5)
        ax.set_ylim(size - 0.5, -0.5)
        ax.set_xticks(range(size))
        ax.set_yticks(range(size))
        ax.grid(True)

        for r, c in env.static_obstacles:
            ax.scatter(c, r, marker="s", s=300, color="gray")

        for i, path in enumerate(paths):
            position = path[min(frame, len(path) - 1)]

            ax.scatter(
                position[1], position[0],
                s=180, label=f"Robot {i}"
            )

        ax.set_title(f"Warehouse simulation — Step {frame}")
        ax.legend()

    animation = FuncAnimation(
        fig,
        update,
        frames=max_time,
        interval=500,
        repeat=False
    )

    if save_path:
        animation.save(save_path, writer="pillow")

    plt.show()

    return animation
