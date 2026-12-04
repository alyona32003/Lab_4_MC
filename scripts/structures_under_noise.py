
import os
import numpy as np
import matplotlib.pyplot as plt


from epidemic import initialize_space, update_grid, create_cmap_and_labels







m, n = 60, 60
num_patients_zero = 200
max_steps = 100
base_seed = 42






configs = [
    {"name": "$q=6,\\ k=2$\n",         "q": 6,  "k": 2, "immunity": 3},
    {"name": "$q=8,\\ k=3$\n",  "q": 8,  "k": 3, "immunity": 3},
    {"name": "$q=20,\\ k=3$\n", "q": 20, "k": 3, "immunity": 3},
]





s_values = [None, 0.1, 0.5, 1.0, 2.0]   






def run_snapshot(cfg, infection_s, seed):
    rng = np.random.default_rng(seed)
    q, k, imm = cfg["q"], cfg["k"], cfg["immunity"]
    grid = initialize_space(m, n, q, num_patients_zero, rng=rng)
    timer = np.zeros_like(grid, dtype=int)
    for _ in range(max_steps):
        grid, timer = update_grid(grid, timer, q, k, imm,
                                  infection_s=infection_s, rng=rng)
    return grid






def label_s(s):
    return "КА" if s is None else f"МК $s={s}$"





def main():
    os.makedirs("results", exist_ok=True)
    n_rows = len(configs)
    n_cols = len(s_values)




    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(2.4 * n_cols, 2.4 * n_rows + 0.5))
    if n_rows == 1:
        axes = axes[np.newaxis, :]






    for i, cfg in enumerate(configs):
        q = cfg["q"]
        cmap, _ = create_cmap_and_labels(q)
        for j, s in enumerate(s_values):
            ax = axes[i, j]
            grid = run_snapshot(cfg, s, seed=base_seed + i * 100)
            ax.imshow(grid, cmap=cmap, vmin=0, vmax=q - 1,
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(label_s(s), fontsize=9)
            if j == 0:
                ax.set_ylabel(cfg["name"], fontsize=8,
                              rotation=0, ha="right", va="center",
                              labelpad=55)





    fig.suptitle(f"Структуры КА под шумом МК  "
                 f"($m=n={m}$, $N_0={num_patients_zero}$, "
                 f"$t={max_steps}$, seed={base_seed}$)",
                 fontsize=10, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig("results/structures_under_noise.png",
                dpi=300, bbox_inches="tight")
    print("Рисунок: results/structures_under_noise.png")






if __name__ == "__main__":
    main()