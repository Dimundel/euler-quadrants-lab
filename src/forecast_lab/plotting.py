"""Иллюстрации для отчёта. Все значения берутся из результата запуска."""
import matplotlib.pyplot as plt
import numpy as np

BLUE = "#256388"
ORANGE = "#bb592d"
GRAY = "#535e66"
LIGHT = "#c8d0d5"
TOPICS = {
    1: "Гидродинамика", 2: "Аэродинамика", 3: "Рассеяние и метка", 4: "Поля Максвелла",
    5: "Осциллятор", 6: "Импеданс RLC", 7: "Гиперупругость", 8: "Распространение волн",
    9: "Мембрана и тепло", 10: "Акустика", 11: "Газовая динамика",
}

def plot_scores(metrics):
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True, layout="constrained")
    families = list(metrics["topics"])
    rows = np.arange(len(families))
    for key, name, color, mark, offset in (("gnn", "GNN", BLUE, "o", -.12),
                                           ("ridge", "Ridge", ORANGE, "s", .12)):
        results = [metrics["topics"][f][key] for f in families]
        axes[0].scatter([100*r["n_exact"]/r["n"] for r in results], rows + offset, color=color, marker=mark, label=name)
        axes[1].scatter([100 * r["mean_error_do"] for r in results], rows + offset, color=color, marker=mark)
    axes[0].set(yticks=rows, yticklabels=[f"{f} · {TOPICS[int(f)]}" for f in families], xticks=range(0, 101, 20))
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Полностью восстановленные графы, %")
    axes[1].set_xlabel("Средняя ошибка отклика после вмешательства, %")
    axes[0].legend(loc="best")
    for ax in axes:
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
    return fig


def plot_sequence(metrics):
    example = metrics["example"]
    terms = example["terms"]
    stages = [{"mask": [True] * len(terms)}] + example["stages"]
    fig, axes = plt.subplots(1, len(stages), figsize=(11, 3.9), layout="constrained")
    rows = np.arange(len(terms))[::-1]
    for i, (ax, stage) in enumerate(zip(axes, stages, strict=True)):
        for y, term, included in zip(rows, terms, stage["mask"], strict=True):
            color = (BLUE if i else GRAY) if included else LIGHT
            ax.text(.05, y, term, ha="right", va="center", color=color, fontsize=11)
            ax.scatter(.15, y, s=24, color=color)
            if included:
                ax.annotate("", xy=(.96, rows.mean()), xytext=(.17, y),
                            arrowprops={"arrowstyle": "->", "color": color, "lw": 1.15})
        ax.text(1.02, rows.mean(), "$y$", va="center", fontsize=14)
        ax.set(xlim=(-.48, 1.2), ylim=(-.6, rows.max() + .6))
        ax.set_title("Все кандидаты" if i == 0 else f"{stage['n']} пар наблюдений", fontsize=12)
        ax.axis("off")
    return fig


def plot_approximation(metrics):
    e = metrics["example"]
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.6), layout="constrained")
    for ax, y, yh, title, color in zip(axes[:2], (e["y"], e["y_do"]), (e["y_hat"], e["y_hat_do"]),
                                     ("До вмешательства", "После вмешательства"), (BLUE, ORANGE), strict=True):
        ax.scatter(y, yh, s=20, color=color, alpha=.72)
        limits = [min(min(y), min(yh)), max(max(y), max(yh))]
        ax.plot(limits, limits, "--", c=GRAY, lw=1)
        ax.set(title=title, xlabel="Измеренный отклик", ylabel="Прогноз", aspect="equal")
    estimated = np.asarray(e["stages"][-1]["weights"])
    truth = np.asarray(e["true_weights"])
    chosen = np.flatnonzero((truth != 0) | (estimated != 0))
    indices = np.arange(len(chosen))
    axes[2].bar(indices - .18, truth[chosen], .36, color=GRAY, label="Эталон")
    axes[2].bar(indices + .18, estimated[chosen], .36, color=BLUE, label="МНК")
    axes[2].set(xticks=indices, xticklabels=[e["terms"][i] for i in chosen], ylabel="Коэффициент",
                title="Параметры уравнения")
    axes[2].axhline(0, lw=.7, color=GRAY)
    axes[2].legend()
    return fig


def save_figures(metrics, folder):
    for name, plot in (("scores", plot_scores), ("sequence", plot_sequence), ("approximation", plot_approximation)):
        fig = plot(metrics)
        fig.savefig(folder / f"{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)
