import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation



from epidemic import initialize_space, update_grid, create_cmap_and_labels


m, n = 60, 60
q = 6                     
k = 2
immunity_duration = 3
num_patients_zero = 200
max_steps = 150
base_seed = 42




MODES = [
    {"label": "КА", "infection_s": None},
    {"label": "МК, s=0.2 (~ КА)",   "infection_s": 0.2},
    {"label": "МК, s=3.5",   "infection_s": 3.5},
]







def main():
    os.makedirs("results", exist_ok=True)
    init_rng = np.random.default_rng(base_seed)
    initial_grid = initialize_space(m, n, q, num_patients_zero, rng=init_rng)




   
    grids = [initial_grid.copy() for _ in MODES]
    timers = [np.zeros_like(g, dtype=int) for g in grids]
    rngs = [np.random.default_rng(base_seed + 100 + i)
            for i in range(len(MODES))]

    max_inf = q // 2
    cmap, labels = create_cmap_and_labels(q)





    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5))
    ims = []
    for ax, mode, g in zip(axes, MODES, grids):
        im = ax.imshow(g, cmap=cmap, interpolation="nearest",
                       vmin=0, vmax=q - 1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(mode["label"], fontsize=11)
        ims.append(im)





    
    cbar = fig.colorbar(ims[0], ax=axes, ticks=range(q),
                        fraction=0.02, pad=0.01)
    cbar.ax.set_yticklabels(labels, fontsize=8)






    def counts(g):
        S = int(np.sum(g == 0))
        I = int(np.sum((g >= 1) & (g <= max_inf)))
        R = int(np.sum(g > max_inf))
        return S, I, R






    def animate(frame):
        for i, mode in enumerate(MODES):
            grids[i], timers[i] = update_grid(
                grids[i], timers[i], q, k, immunity_duration,
                infection_s=mode["infection_s"], rng=rngs[i],
            )
            ims[i].set_array(grids[i])
            S, I, R = counts(grids[i])
            axes[i].set_title(
                f"{mode['label']}\nS={S}  I={I}  R={R}",
                fontsize=10,
            )
        fig.suptitle(f"Шаг {frame + 1} / {max_steps}", fontsize=12)
        return ims
    ani = animation.FuncAnimation(

        fig, animate, frames=max_steps, interval=80, blit=False,
    )



    out = "results/compare_3_modes.gif"
    ani.save(out, writer="pillow", fps=12)
    print(f"GIF сохранён: {out}")
    plt.show()





if __name__ == "__main__":
    main()