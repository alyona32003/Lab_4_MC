import csv
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


from epidemic import initialize_space, update_grid





plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Liberation Serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "axes.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "lines.linewidth": 0.9,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})





m, n = 60, 60
immunity_duration = 3
num_patients_zero = 200
max_steps = 150




configs = [
    {"name": "q=6, k=2", "q": 6, "k": 2},
    {"name": "q=8, k=3", "q": 8, "k": 3},
]





s_values = [None, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7,
            1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0]




num_runs = 100
base_seed = 21






def run_one(seed, q, k, infection_s):


    rng = np.random.default_rng(seed)
    grid = initialize_space(m, n, q, num_patients_zero, rng=rng)
    timer = np.zeros_like(grid, dtype=int)
    max_inf = q // 2
    total = m * n
    I_hist = []
    I_hist.append(int(np.sum((grid >= 1) & (grid <= max_inf))))





    for _ in range(max_steps):
        grid, timer = update_grid(
            grid, timer, q, k, immunity_duration,
            infection_s=infection_s, rng=rng,
        )
        I_hist.append(int(np.sum((grid >= 1) & (grid <= max_inf))))

    I_arr = np.array(I_hist, dtype=float) / total
    R_final = float(np.sum(grid > max_inf) / total)
    nonzero = np.where(I_arr > 0)[0]
    extinction_time = int(nonzero[-1]) if len(nonzero) else 0





    return {
        "max_I_frac": float(I_arr.max()),
        "extinction_time": extinction_time,
        "final_R_frac": R_final,
    }




def run_ensemble(q, k, infection_s):
    return [run_one(base_seed + i, q, k, infection_s)
            for i in range(num_runs)]


def label_for(s):
    return "КА" if s is None else f"МК $s={s}$"


def s_xpos(s):
    return 0.02 if s is None else s





def main():
    os.makedirs("results", exist_ok=True)




    print(f"Шаг 2a")
    print(f"m=n={m}, immunity={immunity_duration}, "
          f"patients0={num_patients_zero}, steps={max_steps}, "
          f"runs={num_runs}")
    print(f"Режимы: {[c['name'] for c in configs]}")
    print(f"s_values: {s_values}\n")



    
    all_results = {}
    for cfg in configs:
        print(f"--- Режим {cfg['name']} ---")
        all_results[cfg["name"]] = {}
        for s in s_values:
            print(f"  {label_for(s):<12} ...", end="", flush=True)
            all_results[cfg["name"]][s] = run_ensemble(
                cfg["q"], cfg["k"], s
            )
            print(" готово")





    
    for cfg in configs:
        name = cfg["name"]
        print(f"\n=== Режим {name} ===")
        print(f"{'режим':<12} {'max_I mean':>12} {'max_I std':>10} "
              f"{'final_R mean':>14} {'final_R std':>12}")
        print("-" * 64)
        for s in s_values:
            res = all_results[name][s]
            mi = np.array([r["max_I_frac"] for r in res])
            fr = np.array([r["final_R_frac"] for r in res])
            print(f"{label_for(s):<12} "
                  f"{mi.mean():>12.4f} {mi.std():>10.4f} "
                  f"{fr.mean():>14.4f} {fr.std():>12.4f}")



       
        mi_means = {s: np.mean([r["max_I_frac"] for r in
                                 all_results[name][s]])
                    for s in s_values if s is not None}
        s_opt = max(mi_means, key=mi_means.get)
        print(f"\n  s_opt (максимум max_I_frac) = {s_opt}, "
              f"max_I = {mi_means[s_opt]:.4f}")





   
    csv_path = "results/compare_dense_runs.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["config", "q", "k", "infection_s", "run", "seed",
                         "max_I_frac", "extinction_time", "final_R_frac"])
        for cfg in configs:
            name = cfg["name"]
            for s in s_values:
                s_csv = "" if s is None else s
                for i, r in enumerate(all_results[name][s]):
                    writer.writerow([name, cfg["q"], cfg["k"], s_csv,
                                     i, base_seed + i,
                                     r["max_I_frac"], r["extinction_time"],
                                     r["final_R_frac"]])
    print(f"\nDанные: {csv_path}")



    
    metric_specs = [
        ("max_I_frac",   "Максимально зараженных $I$"),
        ("final_R_frac", "Конечная доля переболевших $R$"),
    ]
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(s_values)))

    fig, axes = plt.subplots(len(configs), len(metric_specs),
                             figsize=(10, 2.8 * len(configs)))

    for i, cfg in enumerate(configs):
        name = cfg["name"]
        for j, (key, ylab) in enumerate(metric_specs):
            ax = axes[i, j]
            data = [np.array([r[key] for r in all_results[name][s]])
                    for s in s_values]
            bp = ax.boxplot(
                data,
                positions=range(len(s_values)),
                widths=0.6,
                patch_artist=True,
                showfliers=False,
                medianprops=dict(color="black", linewidth=1.0),
                whiskerprops=dict(color="black", linewidth=0.6),
                capprops=dict(color="black", linewidth=0.6),
            )
            for k_idx, patch in enumerate(bp["boxes"]):
                patch.set_facecolor(colors[k_idx])
                patch.set_alpha(0.55)
                patch.set_edgecolor("black")
                patch.set_linewidth(0.5)

            ax.set_xticks(range(len(s_values)))
            ax.set_xticklabels([label_for(s) for s in s_values],
                               rotation=40, ha="right", fontsize=7)
            ax.set_ylabel(ylab)
            if i == 0:
                ax.set_title(metric_specs[j][1], fontsize=9)
            if j == 0:
                ax.annotate(name, xy=(-0.25, 0.5), xycoords="axes fraction",
                            fontsize=9, fontweight="bold",
                            rotation=90, va="center")
            ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)

    fig.suptitle("Шаг 2: $s$ на двух режимах",
                 fontsize=10, y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig("results/compare_dense_distributions.png")
    print("Рисунок 1: results/compare_dense_distributions.png")







    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for ax, key, ylab in zip(
        axes,
        ["max_I_frac",   "final_R_frac"],
        ["$\\max I$ (доля заражённых)",
         "final $R$ (доля переболевших)"],
    ):
        for ci, cfg in enumerate(configs):
            name = cfg["name"]
            xs = [s_xpos(s) for s in s_values]
            means = [np.mean([r[key] for r in all_results[name][s]])
                     for s in s_values]
            stds = [np.std([r[key] for r in all_results[name][s]])
                    for s in s_values]

            color = ["#1f4e2c", "#8b1a1a"][ci]
            marker = ["s", "o"][ci]

            ax.errorbar(xs, means, yerr=stds,
                        fmt=marker + "-", color=color,
                        capsize=3, capthick=0.8, linewidth=1.0,
                        markersize=5, markerfacecolor="white",
                        markeredgewidth=1.1, label=name, zorder=3)

        ax.set_xscale("log")
        ax.set_xlabel("мягкость порога $s$ (log)")
        ax.set_ylabel(ylab)
        ax.grid(linestyle=":", linewidth=0.5, alpha=0.5)
        ax.legend(loc="best", fontsize=8)

    fig.suptitle("Немонотонность $\\max I(s)$ и её универсальность",
                 fontsize=10, y=1.00)
    fig.tight_layout()
    fig.savefig("results/compare_dense_phase.png")
    print("Рисунок 2: results/compare_dense_phase.png")

    plt.show()


if __name__ == "__main__":
    main()