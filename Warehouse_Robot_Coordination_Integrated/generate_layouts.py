from environment import WarehouseEnv
from visualization import draw_warehouse
import matplotlib.pyplot as plt
from pathlib import Path

output = Path("results_integrated")
output.mkdir(exist_ok=True)

for layout in ["standard", "bottleneck"]:

    env = WarehouseEnv(
        num_robots=4,
        layout=layout,
        seed=42
    )

    fig, ax = draw_warehouse(
        env,
        title=f"{layout.title()} Warehouse"
    )

    fig.savefig(
        output / f"{layout}_warehouse.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)