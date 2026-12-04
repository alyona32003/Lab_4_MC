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






m = 60
n = 60
q = 6
k = 2
immunity_duration = 3
num_patients_zero = 200
max_steps = 150






s_values = [None, 3.5, 1.0, 0.5, 0.2, 0.1, 0.05]
num_runs = 200
base_seed = 21









def run_one(seed, infection_s):
    rng = np.random.default_rng(seed)
    grid = initialize_space(m, n, q, num_patients_zero, rng=rng)
    timer = np.zeros_like(grid, dtype=int)

    max_inf = q // 2
    total = m * n
    S_hist, I_hist, R_hist = [], [], []





    def record():
        S_hist.append(int(np.sum(grid == 0)))
        I_hist.append(int(np.sum((grid >= 1) & (grid <= max_inf))))
        R_hist.append(int(np.sum(grid > max_inf)))

    record()



    for _ in range(max_steps):
        grid, timer = update_grid(
            grid, timer, q, k, immunity_duration,
            infection_s=infection_s, rng=rng,
        )
        record()




    S_arr = np.array(S_hist, dtype=float) / total
    I_arr = np.array(I_hist, dtype=float) / total
    R_arr = np.array(R_hist, dtype=float) / total

    nonzero = np.where(I_arr > 0)[0]
    extinction_time = int(nonzero[-1]) if len(nonzero) else 0
    extinct_at_end = bool(I_arr[-1] == 0)





    return {
        "S": S_arr, "I": I_arr, "R": R_arr,
        "max_I_frac": float(I_arr.max()),
        "extinction_time": extinction_time,
        "extinct_at_end": extinct_at_end,
        "final_S_frac": float(S_arr[-1]),
        "final_I_frac": float(I_arr[-1]),
        "final_R_frac": float(R_arr[-1]),
    }





def run_ensemble(infection_s):
    return [run_one(base_seed + i, infection_s) for i in range(num_runs)]





def label_for(s):
    return "КА" if s is None else f"МК $s={s}$"






def bootstrap_ci_diff(a, b, n_boot=2000, alpha=0.05, seed=0):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    obs = a.mean() - b.mean()
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    na, nb = len(a), len(b)
    for i in range(n_boot):
        diffs[i] = (rng.choice(a, na, replace=True).mean()
                    - rng.choice(b, nb, replace=True).mean())
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return obs, float(lo), float(hi)







def academic_colors(s_values):


    
    n_mk = sum(1 for s in s_values if s is not None)
    blues = plt.cm.Blues(np.linspace(0.35, 0.95, n_mk))
    colors = []
    j = 0
    for s in s_values:
        if s is None:
            colors.append("black")
        else:
            colors.append(blues[j])
            j += 1
    return colors






def box_with_points(ax, data_list, colors, labels):
    
    positions = np.arange(len(data_list))
    bp = ax.boxplot(
        data_list,
        positions=positions,
        widths=0.55,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color="black", linewidth=1.1),
        whiskerprops=dict(color="black", linewidth=0.7),
        capprops=dict(color="black", linewidth=0.7),
    )
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(colors[i])
        patch.set_alpha(0.30)
        patch.set_edgecolor(colors[i])
        patch.set_linewidth(0.8)

    rng = np.random.default_rng(0)
    for i, data in enumerate(data_list):
        x = positions[i] + rng.uniform(-0.14, 0.14, size=len(data))
        ax.scatter(x, data, s=3.5, color=colors[i], alpha=0.45,
                   edgecolors="none", zorder=2)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)


def ecdf_step(ax, data, color, label, lw):
    
    x = np.sort(np.asarray(data, dtype=float))
    y = np.arange(1, len(x) + 1) / len(x)
    ax.step(x, y, where="post", color=color, linewidth=lw,
            label=label)



def main():
    os.makedirs("results", exist_ok=True)

    print(f"Параметры: m={m}, n={n}, q={q}, k={k}, "
          f"immunity={immunity_duration}, patients0={num_patients_zero}, "
          f"steps={max_steps}")
    print(f"Прогонов на конфигурацию: {num_runs}")
    print(f"Режимы: {[label_for(s) for s in s_values]}\n")

    all_results = {}
    for s in s_values:
        print(f"  запуск {label_for(s):<16} ...", end="", flush=True)
        all_results[s] = run_ensemble(s)
        print(" готово")


    print("\nСводка по ансамблям (mean ± std):")
    header = (f"{'режим':<14} {'max_I_frac':>18} {'extinction':>16} "
              f"{'final_R_frac':>18} {'выжило':>8}")
    print(header)
    print("-" * len(header))
    for s in s_values:
        res = all_results[s]
        mi = np.array([r["max_I_frac"] for r in res])
        et = np.array([r["extinction_time"] for r in res])
        fr = np.array([r["final_R_frac"] for r in res])
        survived = np.mean([not r["extinct_at_end"] for r in res])
        print(f"{label_for(s):<14} "
              f"{mi.mean():>8.4f} ± {mi.std():.4f}  "
              f"{et.mean():>7.1f} ± {et.std():.1f}   "
              f"{fr.mean():>8.4f} ± {fr.std():.4f}  "
              f"{survived:>6.0%}")




    print("\nРазность средних (МК − КА) с 95%:")
    print("  ≈ — 0 внутри интервала ")
    print("  ≠ — 0 вне интервала \n")





    ka = all_results[s_values[0]]
    metrics_keys = ["max_I_frac", "extinction_time", "final_R_frac"]
    short = {"max_I_frac": "Δmax_I",
             "extinction_time": "Δext",
             "final_R_frac": "Δfinal_R"}

    for s in s_values[1:]:
        res = all_results[s]
        line = f"{label_for(s):<14}"
        for key in metrics_keys:
            ka_vals = np.array([r[key] for r in ka])
            mc_vals = np.array([r[key] for r in res])
            d, lo, hi = bootstrap_ci_diff(mc_vals, ka_vals, seed=42)
            sig = "≠" if (lo > 0 or hi < 0) else "≈"
            line += (f"  {short[key]}={d:+.3f} "
                     f"[{lo:+.3f},{hi:+.3f}]{sig}")
        print(line)





  
    csv_path = "results/compare_runs.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["infection_s", "run", "seed",
                         "max_I_frac", "extinction_time", "extinct_at_end",
                         "final_S_frac", "final_I_frac", "final_R_frac"])
        for s in s_values:
            s_csv = "" if s is None else s
            for i, r in enumerate(all_results[s]):
                writer.writerow([s_csv, i, base_seed + i,
                                 r["max_I_frac"], r["extinction_time"],
                                 r["extinct_at_end"],
                                 r["final_S_frac"], r["final_I_frac"],
                                 r["final_R_frac"]])
    print(f"\nDанные: {csv_path}")

   
    labels = [label_for(s) for s in s_values]
    colors = academic_colors(s_values)




    
    params_line = (f"$m={m},\\ n={n},\\ q={q},\\ k={k},\\ "
                   f"\\tau_{{\\mathrm{{imm}}}}={immunity_duration},\\ "
                   f"N_0={num_patients_zero},\\ runs={num_runs}$")



    metric_specs = [
        ("max_I_frac",      "max $I$ (доля заражённых)"),
        ("extinction_time", "время затухания (шаги)"),
        ("final_R_frac",    "final $R$ (доля переболевших)"),
    ]







    fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.2))

        
    for j, (key, ylab) in enumerate(metric_specs):
        ax = axes[0, j]
        data = [np.array([r[key] for r in all_results[s]]) for s in s_values]
        box_with_points(ax, data, colors, labels)
        ax.set_ylabel(ylab)
        ax.set_xlabel("режим заражения")
        ax.tick_params(axis="x", labelsize=7.5)
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(35)
            lbl.set_ha("right")
        ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.5)

        
    for j, (key, xlab) in enumerate(metric_specs):
        ax = axes[1, j]
        for i, s in enumerate(s_values):
            lw = 1.6 if s is None else 0.9
            ecdf_step(ax, [r[key] for r in all_results[s]],
                      colors[i], labels[i], lw)
        ax.set_xlabel(xlab)
        ax.set_ylabel("эмпирическая CDF")
        ax.grid(linestyle=":", linewidth=0.5, alpha=0.5)

    handles = [Line2D([0], [0], color=colors[i],
                      linewidth=1.6 if s is None else 0.9,
                      label=labels[i])
               for i, s in enumerate(s_values)]
    fig.legend(handles=handles, loc="lower center",
               ncol=len(s_values), fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.02),
               handlelength=2.2, columnspacing=1.2)

    fig.suptitle("Ансамблевые распределения ключевых метрик",
                 fontsize=10, y=0.995)
    fig.text(0.5, -0.075, params_line, ha="center",
             fontsize=7, style="italic", color="0.35")
    fig.tight_layout(rect=[0, 0.02, 1, 0.98])
    fig.savefig("results/compare_distributions.png")
    print("Рисунок 1: results/compare_distributions.png")




    
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4),
                             gridspec_kw={"width_ratios": [1.3, 1.0]})

    # --- 2a. Средняя динамика I(t) ---
    ax = axes[0]
    steps = np.arange(max_steps + 1)
    for i, s in enumerate(s_values):
        arr = np.array([r["I"] for r in all_results[s]])
        mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        if s is None:
            ax.plot(steps, mean, color="black", linewidth=1.6,
                    label=labels[i], zorder=5)
        else:
            ax.plot(steps, mean, color=colors[i], linewidth=0.9,
                    label=labels[i], zorder=3)
            ax.fill_between(steps, mean - std, mean + std,
                            color=colors[i], alpha=0.12,
                            linewidth=0, zorder=2)
    ax.set_xlabel("шаг симуляции $t$")
    ax.set_ylabel("доля заражённых $I(t)$")
    ax.set_xlim(0, max_steps)
    ax.set_ylim(bottom=0)
    ax.grid(linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(loc="upper right", fontsize=7.5, ncol=2,
              handlelength=1.8, columnspacing=1.0)





  
    ax = axes[1]
    x = np.arange(len(s_values))
    for key, color, marker in [
        ("max_I_frac",   "#8b1a1a", "o"),
        ("final_R_frac", "#1f4e2c", "s"),
    ]:
        means = np.array([
            np.array([r[key] for r in all_results[s]]).mean()
            for s in s_values
        ])
        stds = np.array([
            np.array([r[key] for r in all_results[s]]).std()
            for s in s_values
        ])
        ax.errorbar(x, means, yerr=stds, fmt=marker,
                    color=color, capsize=3, capthick=0.8,
                    linewidth=0.9, markersize=5,
                    markerfacecolor="white", markeredgecolor=color,
                    markeredgewidth=1.0, label=key, zorder=3)
        ax.plot(x, means, color=color, linewidth=0.7,
                alpha=0.6, zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=7.5)
    ax.set_ylabel("среднее ± SD")
    ax.set_xlabel("режим заражения")
    ax.grid(linestyle=":", linewidth=0.5, alpha=0.5)
    ax.legend(loc="best", fontsize=7.5, handlelength=1.8)




    fig.suptitle("Динамика заражённых и фазовые итоги",
                 fontsize=10, y=1.00)
    fig.text(0.5, -0.06, params_line, ha="center",
             fontsize=7, style="italic", color="0.35")
    fig.tight_layout()
    fig.savefig("results/compare_dynamics.png")
    print("Рисунок 2: results/compare_dynamics.png")




    plt.show()




if __name__ == "__main__":
    main()