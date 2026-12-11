import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GROUPS = {
    "control": "Control",
    "composition": "Composition",
    "coupling": "Coupling",
    "constants": "Constants",
    "rational": "Rational",
    "diversity": "Multiple terms",
}
METHODS = {
    "FormaGP": ("#0000d8", "o", -0.28, 19),
    "PySR": ("#d60000", "^", 0.0, 23),
    "Operon": ("#008000", "s", 0.28, 18),
}


def plot(input_csv, output_pdf):
    with open(input_csv, newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "axes.labelcolor": "#202124",
            "axes.edgecolor": "#62666a",
            "axes.linewidth": 0.55,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.color": "#202124",
            "ytick.color": "#202124",
            "pdf.fonttype": 42,
        }
    )
    fig = plt.figure(figsize=(7, 7.4), facecolor="white")
    blocks = fig.add_gridspec(3, 2, left=0.135, right=0.985, top=0.897,
                              bottom=0.085, hspace=0.50, wspace=0.165)
    legend = []
    for index, (group, title) in enumerate(GROUPS.items()):
        cells = blocks[index // 2, index % 2].subgridspec(2, 1, hspace=0.10)
        recovery = fig.add_subplot(cells[0])
        error = fig.add_subplot(cells[1], sharex=recovery)
        recovery.set_title(title, x=0.01, loc="left", fontsize=9, pad=4)
        recovery.set_ylim(0.65, 5.35)
        recovery.set_yticks(range(1, 6))
        recovery.tick_params(axis="x", bottom=False, labelbottom=False)
        error.set_yscale("symlog", linthresh=1e-12)
        error.set_ylim(-4e-13, 7)
        error.set_yticks([0, 1e-12, 1e-8, 1e-4, 1],
                         ["0", r"$10^{-12}$", r"$10^{-8}$", r"$10^{-4}$", "1"])
        error.minorticks_off()
        start = 16 * index + 1
        end = start + 15
        error.set_xticks([start, start + 3, start + 7, start + 11, end])
        error.set_xlim(start - 0.64, end + 0.64)
        if index % 2 == 0:
            recovery.set_ylabel("Recovery seeds", labelpad=5)
            error.set_ylabel("Best test NRMSE", labelpad=5)
        else:
            recovery.tick_params(axis="y", labelleft=False)
            error.tick_params(axis="y", labelleft=False)
        for axis in (recovery, error):
            axis.set_axisbelow(True)
            axis.grid(axis="y", color="#e0e3e6", linewidth=0.55)
        for method, (color, marker, offset, size) in METHODS.items():
            subset = [row for row in records
                      if row["group"] == group and row["method"] == method]
            tasks = [int(row["task_id"].removeprefix("R10B")) + offset
                     for row in subset]
            seeds = [int(row["strictly_recovering_seeds"]) for row in subset]
            recovered = [(task, count) for task, count in zip(tasks, seeds) if count > 0]
            points = recovery.scatter(
                [task for task, _ in recovered], [count for _, count in recovered],
                c=color, marker=marker, s=size,
                linewidths=0.35, edgecolors="white", label=method,
            )
            if index == 0:
                legend.append(points)
            field = "best_selected_test_nrmse_if_unrecovered"
            unrecovered = [(task, float(row[field])) for task, row in zip(tasks, subset)
                           if row[field]]
            if unrecovered:
                x, y = zip(*unrecovered)
                error.scatter(x, y, c=color, marker=marker, s=size,
                              linewidths=0.35, edgecolors="white")
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.54, 0.982),
               ncols=3, frameon=False, fontsize=9, markerscale=1.18)
    fig.supxlabel("Task number", x=0.55, y=0.027, fontsize=9)
    fig.savefig(output_pdf, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Plot the frozen 96-task benchmark results.")
    parser.add_argument("input_csv")
    parser.add_argument("output_pdf")
    args = parser.parse_args()
    plot(args.input_csv, args.output_pdf)
