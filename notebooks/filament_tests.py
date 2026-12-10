import sys
from pathlib import Path

nb_dir = Path().resolve()
proj_dir = (nb_dir / "..").resolve()
sys.path.insert(0, str(proj_dir))

import numpy as np
import matplotlib.pyplot as plt
from src_python.time_series import (
    read_time_series,
    plot_log_log_fit,
    log_log_fit,
    round_to,
)

from src_python.pretty_pictures import (
    MATPLOTLIB_COLORS,
    MATPLOTLIB_MARKERS,
    MATPLOTLIB_LINESTYLES,
    to_scinotation_tex,
)

from matplotlib.ticker import LogLocator, NullFormatter

import yaml

# %%


# def get_spatial_convergence_data():
run_dirs = [
    "../output/fil_test_Nv_20_dt_5em4",
    "../output/fil_test_Nv_40_dt_5em4",
    "../output/fil_test_Nv_80_dt_5em4",
]
run_dirs = [Path(run_dir) for run_dir in run_dirs]
Nv_list = []
dt_list = []
B = 0.0
K = 0.0
L0 = 1.0
for run_dir in run_dirs:
    with open(run_dir / "parameters.yaml", "r") as f:
        params = yaml.safe_load(f)
        B = float(params["filament"]["bending_stiffness"])
        K = float(params["filament"]["stretching_stiffness"])
        Nv_list.append(int(params["filament"]["Nv0"]))
        dt_list.append(float(params["dt"]))

xyz_coord_V_paths = [
    run_dir / "raw_data/filament_xyz_coord_V.dat" for run_dir in run_dirs
]
t_paths = [run_dir / "raw_data/t.dat" for run_dir in run_dirs]
t_all = [read_time_series(path) for path in t_paths]
xyz_coord_V_all = [read_time_series(path) for path in xyz_coord_V_paths]


def get_length_E(xyz_coord_V):
    return np.linalg.norm(xyz_coord_V[1:] - xyz_coord_V[:-1], axis=1)


def total_elastic_energy(xyz_coord_V, ref_length_E, B, K):
    # Edge geometry
    edge_E = np.diff(xyz_coord_V, axis=0)
    length_E = np.linalg.norm(edge_E, axis=1)
    tangent_E = edge_E / length_E[:, None]

    # Stretching energy
    stretch_E = length_E / ref_length_E
    E_stretch = 0.5 * K * np.sum(ref_length_E * (stretch_E - 1.0) ** 2)

    # Interior vertex geometry
    length_V = 0.5 * (length_E[:-1] + length_E[1:])
    curvature_vec_V = np.diff(tangent_E, axis=0) / length_V[:, None]

    # Bending energy
    E_bend = 0.5 * B * np.sum(length_V * np.sum(curvature_vec_V**2, axis=1))

    return E_stretch + E_bend


ref_length_E_all = [
    get_length_E(xyz_coord_V_all[_][0]) for _ in range(len(xyz_coord_V_all))
]
E_all = [
    np.array(
        [
            total_elastic_energy(xyz_coord_V, ref_length_E, B, K)
            for xyz_coord_V in xyz_coord_V_samples
        ]
    )
    for xyz_coord_V_samples, ref_length_E in zip(xyz_coord_V_all, ref_length_E_all)
]

L_all = [
    np.array([get_length_E(xyz_coord_V).sum() for xyz_coord_V in xyz_coord_V_samples])
    for xyz_coord_V_samples in xyz_coord_V_all
]

E_exact = 3.0 * np.pi**2 * B / (4.0 * L0)
t = t_all[0]  # they all used the same timesteps


def plot_elastica_trajectories(t, E_all, L_all, Nv_list, L0=1.0):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for E, L, Nv in zip(E_all, L_all, Nv_list):
        label = rf"$N_v={Nv}$"

        axes[0].plot(t, E, label=label)
        axes[1].plot(t, L / L0, label=label)

    axes[0].set_ylabel(r"$E$")
    axes[1].set_ylabel(r"$L/L_0$")

    axes[1].axhline(1.0, color="k", ls="--", alpha=0.4)

    for ax in axes:
        ax.set_xlabel(r"$t$")
        ax.legend(frameon=False)

    fig.tight_layout()
    return fig, axes


plot_elastica_trajectories(t, E_all, L_all, Nv_list, L0)
plt.show()


def plot_initial_state_convergence(E_all, L_all, Nv_list, E_exact, L0=1.0):
    Nv = np.asarray(Nv_list)
    h = L0 / (Nv - 1)

    E0 = np.array([E[0] for E in E_all])
    L_initial = np.array([L[0] for L in L_all])

    E_err = np.abs(E0 - E_exact) / E_exact
    L_err = np.abs(L_initial - L0) / L0

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    for ax, err, ylabel in zip(
        axes,
        [E_err, L_err],
        [
            r"$|E^h(0)-E(0)|/E(0)$",
            r"$|L^h(0)-L_0|/L_0$",
        ],
    ):
        ax.loglog(h, err, "o-", label="Numerical error")

        # Fit convergence order
        valid = err > 0
        p, log_C = np.polyfit(np.log(h[valid]), np.log(err[valid]), 1)

        h_fit = np.geomspace(h.min(), h.max(), 100)

        ax.loglog(
            h_fit,
            np.exp(log_C) * h_fit**p,
            "--",
            label=rf"$O(h^{{{p:.2f}}})$",
        )

        # Second-order reference line
        ax.loglog(
            h,
            err[0] * (h / h[0]) ** 2,
            ":",
            color="k",
            label=r"$O(h^2)$",
        )

        ax.set_xlabel(r"$h$")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)

    fig.tight_layout()
    return fig, axes


plot_initial_state_convergence(E_all, L_all, Nv_list, E_exact, L0)
plt.show()


def plot_trajectory_errors(t, E_all, L_all, Nv_list, E_exact, L0=1.0):
    Nv = np.asarray(Nv_list)
    iref = np.argmax(Nv)

    E_ref = np.asarray(E_all[iref])
    L_ref = np.asarray(L_all[iref])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for i in range(len(Nv)):
        if i == iref:
            continue

        E_err = np.abs(E_all[i] - E_ref) / E_exact
        L_err = np.abs(L_all[i] - L_ref) / L0

        label = rf"$N_v={Nv[i]}$"

        axes[0].semilogy(t, E_err, label=label)
        axes[1].semilogy(t, L_err, label=label)

    axes[0].set_ylabel(r"$|E^h-E^{\mathrm{ref}}|/E(0)$")
    axes[1].set_ylabel(r"$|L^h-L^{\mathrm{ref}}|/L_0$")

    for ax in axes:
        ax.set_xlabel(r"$t$")
        ax.legend(frameon=False)

    fig.tight_layout()
    return fig, axes


plot_trajectory_errors(t, E_all, L_all, Nv_list, E_exact, L0)
plt.show()


def time_rms_error(t, y, y_ref):
    t = np.asarray(t).ravel()
    err_sq = (np.asarray(y) - np.asarray(y_ref)) ** 2

    return np.sqrt(np.trapezoid(err_sq, x=t) / (t[-1] - t[0]))


def plot_spatial_convergence(
    t, E_all, L_all, Nv_list, E_exact, L0=1.0, t_min=None, t_max=None
):
    t = np.asarray(t).ravel()
    Nv = np.asarray(Nv_list)

    E_all = np.asarray(E_all)
    L_all = np.asarray(L_all)

    # Restrict the time interval used to measure convergence
    mask = np.ones(len(t), dtype=bool)

    if t_min is not None:
        mask &= t >= t_min
    if t_max is not None:
        mask &= t <= t_max

    t = t[mask]
    E_all = E_all[:, mask]
    L_all = L_all[:, mask]

    # Use finest resolution as the reference solution
    iref = np.argmax(Nv)
    E_ref = E_all[iref]
    L_ref = L_all[iref]

    indices = np.where(np.arange(len(Nv)) != iref)[0]

    h = L0 / (Nv[indices] - 1)

    E_err = np.array([time_rms_error(t, E_all[i], E_ref) / E_exact for i in indices])

    L_err = np.array([time_rms_error(t, L_all[i], L_ref) / L0 for i in indices])

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))

    for ax, err, ylabel in zip(
        axes,
        [E_err, L_err],
        [
            r"$\overline{\epsilon}_E^h$",
            r"$\overline{\epsilon}_L^h$",
        ],
    ):
        ax.loglog(h, err, "o-", label="RMS error")

        # First- and second-order reference lines
        for p, ls in [(1, "--"), (2, ":")]:
            ax.loglog(
                h,
                err[0] * (h / h[0]) ** p,
                ls,
                color="k",
                label=rf"$O(h^{p})$",
            )

        ax.set_xlabel(r"$h$")
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False)

    fig.tight_layout()
    return fig, axes


plot_spatial_convergence(t, E_all, L_all, Nv_list, E_exact, L0)
plt.show()


# %%
def get_curvature_and_bending_convergence_data():
    output_dir = "../output/bending_force_test"

    Nf = np.array(
        [
            320,
            1280,
            5120,
            20480,
        ]
    )

    L_paths = [
        f"{output_dir}/bending_force_test_{_:0>6}/raw_data/envelope_average_edge_length.dat"
        for _ in Nf
    ]
    H_paths = [
        f"{output_dir}/bending_force_test_{_:0>6}/raw_data/envelope_mean_curvature_V.dat"
        for _ in Nf
    ]
    lapH_paths = [
        f"{output_dir}/bending_force_test_{_:0>6}/raw_data/envelope_lap_mean_curvature_V.dat"
        for _ in Nf
    ]
    K_paths = [
        f"{output_dir}/bending_force_test_{_:0>6}/raw_data/envelope_gaussian_curvature_V.dat"
        for _ in Nf
    ]
    A_paths = [
        f"{output_dir}/bending_force_test_{_:0>6}/raw_data/envelope_area_V.dat"
        for _ in Nf
    ]

    Ne = 3 * Nf / 2
    Nv = 2 + Nf / 2
    mean_edge_length = np.array([read_time_series(path)[0] for path in L_paths])

    H = [read_time_series(path)[0] for path in H_paths]
    lapH = [read_time_series(path)[0] for path in lapH_paths]
    K = [read_time_series(path)[0] for path in K_paths]
    F = [-2 * (laph + 2 * h * (h**2 - k)) for h, laph, k in zip(H, lapH, K)]
    A = [read_time_series(path)[0] for path in A_paths]

    H0 = -1.0
    lapH0 = 0.0
    K0 = 1.0
    F0 = -2 * (lapH0 + 2 * H0 * (H0**2 - K0))
    helfrich_energy0 = 8 * np.pi

    # B = 1.0
    helfrich_energy = np.array(
        [2 * np.einsum("v, v", Hv**2, Av) for Hv, Av in zip(H, A)]
    )
    err_helfrich_energy = np.abs(helfrich_energy - helfrich_energy0)

    eps_H = [np.abs(h - H0) for h in H]
    eps_lapH = [np.abs(laph - lapH0) for laph in lapH]
    eps_K = [np.abs(k - K0) for k in K]
    eps_F = [np.abs(f - F0) for f in F]

    # normalizedL2_err_H used by Belkin
    normalizedL2_err_H = np.array(
        [np.linalg.norm(h - H0) / np.linalg.norm(H0 * np.ones_like(h)) for h in H]
    )

    L2_eps_H = np.array([np.linalg.norm(e, 2) for e in eps_H])
    L2_eps_lapH = np.array([np.linalg.norm(e, 2) for e in eps_lapH])
    L2_eps_K = np.array([np.linalg.norm(e, 2) for e in eps_K])
    L2_eps_F = np.array([np.linalg.norm(e, 2) for e in eps_F])

    Linf_eps_H = np.array([np.linalg.norm(e, np.inf) for e in eps_H])
    Linf_eps_lapH = np.array([np.linalg.norm(e, np.inf) for e in eps_lapH])
    Linf_eps_K = np.array([np.linalg.norm(e, np.inf) for e in eps_K])
    Linf_eps_F = np.array([np.linalg.norm(e, np.inf) for e in eps_F])

    mean_eps_H = np.array([np.mean(e) for e in eps_H])
    mean_eps_lapH = np.array([np.mean(e) for e in eps_lapH])
    mean_eps_K = np.array([np.mean(e) for e in eps_K])
    mean_eps_F = np.array([np.mean(e) for e in eps_F])

    data_dict = {
        "Nf": Nf,
        "Ne": Ne,
        "Nv": Nv,
        "mean_edge_length": mean_edge_length,
        "normalizedL2_err_H": normalizedL2_err_H,
        "L2_eps_H": L2_eps_H,
        "L2_eps_lapH": L2_eps_lapH,
        "L2_eps_K": L2_eps_K,
        "L2_eps_F": L2_eps_F,
        "Linf_eps_H": Linf_eps_H,
        "Linf_eps_lapH": Linf_eps_lapH,
        "Linf_eps_K": Linf_eps_K,
        "Linf_eps_F": Linf_eps_F,
        "mean_eps_H": mean_eps_H,
        "mean_eps_lapH": mean_eps_lapH,
        "mean_eps_K": mean_eps_K,
        "mean_eps_F": mean_eps_F,
        "err_helfrich_energy": err_helfrich_energy,
    }
    return data_dict


def average_mean_curvature_error_plot(err_dict):
    rcparams0 = dict(plt.rcParams)  # save original rcparams
    textsize = 12
    plt.rcParams.update(
        {
            "font.size": textsize,
            "font.family": "serif",
            "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "text.latex.preamble": "",
            "figure.dpi": 300.0,
            "xtick.direction": "in",
            "xtick.labelsize": textsize,
            # "xtick.labeltop": False,
            # "xtick.minor.ndivs": 4,
            "xtick.minor.visible": True,
            # "xtick.top": True,
            "ytick.direction": "in",
            "ytick.labelsize": textsize,
            # "ytick.minor.ndivs": 4,
            "ytick.minor.visible": True,
            # "ytick.right": True,
            # "text.usetex": False,
            "figure.titlesize": textsize,
            "axes.titlesize": textsize,
            "axes.labelsize": textsize,
            # "lines.linewidth": 5,
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": textsize,
            # "legend.handletextpad": 0.2,
            "legend.loc": "upper right",
            "legend.borderaxespad": 0.15,
            "legend.borderpad": 0.0,
            "legend.handlelength": 0.75,
            "legend.handletextpad": 0.1,
            "legend.labelspacing": 0.0,
            "axes.labelpad": 0.0,
            "xtick.major.pad": 1.5,
            "ytick.major.pad": 1.5,
        }
    )

    fit_dict = log_log_fit(err_dict["Nf"], err_dict["mean_eps_H"])
    Xlabel = r"$N_f$"
    Ylabel = r"$\varepsilon_H$"
    error_label = "Average " + r"$\varepsilon_H$"
    style_num = 0

    m = fit_dict["slope"]
    y_fit = fit_dict["fit_samples"]
    y = fit_dict["logY"]
    x = fit_dict["logX"]
    fit_label = r"$O\left(" + "N_f" + r"^{" + f"{round_to(m, n=3)}" + r"}\right)$"
    color = MATPLOTLIB_COLORS[0]
    marker = MATPLOTLIB_MARKERS[0]
    linestyle = MATPLOTLIB_LINESTYLES[2]

    xticks = fit_dict["logX"]
    xticklabels_data = err_dict["Nf"]
    xticklabels = to_scinotation_tex(xticklabels_data)

    yticks = fit_dict["logY"]
    yticklabels_data = np.exp(yticks)
    yticklabels = to_scinotation_tex(yticklabels_data, decimals=1)

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(3.25, 3.25))
    fig.suptitle("Average mean curvature error")

    ax.set_xlabel(Xlabel)
    ax.set_ylabel(error_label)
    # ax.plot(x, y_fit, linestyle=linestyle, color=color, label=fit_label)
    # ax.plot(x, y, marker, color=color)
    # ax.set_xticks(xticks)
    # ax.set_xticklabels(xticklabels, rotation=-45)
    # ax.set_yticks(yticks)
    # ax.set_yticklabels(yticklabels)

    ax.loglog(
        np.exp(x), np.exp(y_fit), linestyle=linestyle, color=color, label=fit_label
    )
    ax.loglog(np.exp(x), np.exp(y), marker, color=color)
    ax.legend()
    plt.tight_layout()
    plt.show()
    plt.rcParams.update(rcparams0)


def average_gaussian_curvature_error_plot(err_dict):
    rcparams0 = dict(plt.rcParams)  # save original rcparams
    textsize = 12
    plt.rcParams.update(
        {
            "font.size": textsize,
            "font.family": "serif",
            "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "text.latex.preamble": "",
            "figure.dpi": 300.0,
            "xtick.direction": "in",
            "xtick.labelsize": textsize,
            # "xtick.labeltop": False,
            # "xtick.minor.ndivs": 4,
            "xtick.minor.visible": True,
            # "xtick.top": True,
            "ytick.direction": "in",
            "ytick.labelsize": textsize,
            # "ytick.minor.ndivs": 4,
            "ytick.minor.visible": True,
            # "ytick.right": True,
            # "text.usetex": False,
            "figure.titlesize": textsize,
            "axes.titlesize": textsize,
            "axes.labelsize": textsize,
            # "lines.linewidth": 5,
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": textsize,
            # "legend.handletextpad": 0.2,
            "legend.loc": "upper right",
            "legend.borderaxespad": 0.15,
            "legend.borderpad": 0.0,
            "legend.handlelength": 0.75,
            "legend.handletextpad": 0.1,
            "legend.labelspacing": 0.0,
            "axes.labelpad": 0.0,
            "xtick.major.pad": 1.5,
            "ytick.major.pad": 1.5,
        }
    )

    fit_dict = log_log_fit(err_dict["Nf"], err_dict["mean_eps_K"])
    Xlabel = r"$N_f$"
    Ylabel = r"$\varepsilon_K$"
    error_label = "Average " + r"$\varepsilon_K$"

    m = fit_dict["slope"]
    y_fit = fit_dict["fit_samples"]
    y = fit_dict["logY"]
    x = fit_dict["logX"]
    fit_label = r"$O\left(" + "N_f" + r"^{" + f"{round_to(m, n=3)}" + r"}\right)$"
    color = MATPLOTLIB_COLORS[0]
    marker = MATPLOTLIB_MARKERS[0]
    linestyle = MATPLOTLIB_LINESTYLES[2]

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(3.25, 3.25))
    fig.suptitle("Average Gaussian curvature error")

    ax.set_xlabel(Xlabel)
    ax.set_ylabel(error_label)
    ax.loglog(
        np.exp(x), np.exp(y_fit), linestyle=linestyle, color=color, label=fit_label
    )
    ax.loglog(np.exp(x), np.exp(y), marker, color=color)
    ax.legend()
    plt.tight_layout()
    plt.show()
    plt.rcParams.update(rcparams0)


def average_bending_stress_error_plot(err_dict):
    rcparams0 = dict(plt.rcParams)  # save original rcparams
    textsize = 12
    plt.rcParams.update(
        {
            "font.size": textsize,
            "font.family": "serif",
            "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "text.latex.preamble": "",
            "figure.dpi": 300.0,
            "xtick.direction": "in",
            "xtick.labelsize": textsize,
            # "xtick.labeltop": False,
            # "xtick.minor.ndivs": 4,
            "xtick.minor.visible": True,
            # "xtick.top": True,
            "ytick.direction": "in",
            "ytick.labelsize": textsize,
            # "ytick.minor.ndivs": 4,
            "ytick.minor.visible": True,
            # "ytick.right": True,
            # "text.usetex": False,
            "figure.titlesize": textsize,
            "axes.titlesize": textsize,
            "axes.labelsize": textsize,
            # "lines.linewidth": 5,
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": textsize,
            # "legend.handletextpad": 0.2,
            "legend.loc": "upper right",
            "legend.borderaxespad": 0.15,
            "legend.borderpad": 0.0,
            "legend.handlelength": 0.75,
            "legend.handletextpad": 0.1,
            "legend.labelspacing": 0.0,
            "axes.labelpad": 0.0,
            "xtick.major.pad": 1.5,
            "ytick.major.pad": 1.5,
        }
    )

    fit_dict = log_log_fit(err_dict["Nf"], err_dict["mean_eps_F"])
    Xlabel = r"$N_f$"
    Ylabel = r"$\varepsilon_f$"
    error_label = "Average " + r"$\varepsilon_f$"

    m = fit_dict["slope"]
    y_fit = fit_dict["fit_samples"]
    y = fit_dict["logY"]
    x = fit_dict["logX"]
    fit_label = r"$O\left(" + "N_f" + r"^{" + f"{round_to(m, n=3)}" + r"}\right)$"
    color = MATPLOTLIB_COLORS[0]
    marker = MATPLOTLIB_MARKERS[0]
    linestyle = MATPLOTLIB_LINESTYLES[2]

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(3.25, 3.25))
    fig.suptitle("Average bending stress error")

    ax.set_xlabel(Xlabel)
    ax.set_ylabel(error_label)
    ax.loglog(
        np.exp(x), np.exp(y_fit), linestyle=linestyle, color=color, label=fit_label
    )
    ax.loglog(np.exp(x), np.exp(y), marker, color=color)
    ax.legend()
    plt.tight_layout()
    plt.show()
    plt.rcParams.update(rcparams0)


def bending_energy_error_plot(err_dict):
    rcparams0 = dict(plt.rcParams)  # save original rcparams
    textsize = 12
    plt.rcParams.update(
        {
            "font.size": textsize,
            "font.family": "serif",
            "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "text.latex.preamble": "",
            "figure.dpi": 300.0,
            "xtick.direction": "in",
            "xtick.labelsize": textsize,
            # "xtick.labeltop": False,
            # "xtick.minor.ndivs": 4,
            "xtick.minor.visible": True,
            # "xtick.top": True,
            "ytick.direction": "in",
            "ytick.labelsize": textsize,
            # "ytick.minor.ndivs": 4,
            "ytick.minor.visible": True,
            # "ytick.right": True,
            # "text.usetex": False,
            "figure.titlesize": textsize,
            "axes.titlesize": textsize,
            "axes.labelsize": textsize,
            # "lines.linewidth": 5,
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": textsize,
            # "legend.handletextpad": 0.2,
            "legend.loc": "upper right",
            "legend.borderaxespad": 0.15,
            "legend.borderpad": 0.0,
            "legend.handlelength": 0.75,
            "legend.handletextpad": 0.1,
            "legend.labelspacing": 0.0,
            "axes.labelpad": 0.0,
            "xtick.major.pad": 1.5,
            "ytick.major.pad": 1.5,
        }
    )

    fit_dict = log_log_fit(err_dict["Nf"], err_dict["err_helfrich_energy"])
    Xlabel = r"$N_f$"
    Ylabel = r"$\varepsilon_f$"
    error_label = r"$U_{\text{bend}}$ error"

    m = fit_dict["slope"]
    y_fit = fit_dict["fit_samples"]
    y = fit_dict["logY"]
    x = fit_dict["logX"]
    fit_label = r"$O\left(" + "N_f" + r"^{" + f"{round_to(m, n=3)}" + r"}\right)$"
    color = MATPLOTLIB_COLORS[0]
    marker = MATPLOTLIB_MARKERS[0]
    linestyle = MATPLOTLIB_LINESTYLES[2]

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(3.25, 3.25))
    fig.suptitle("Bending energy error")

    ax.set_xlabel(Xlabel)
    ax.set_ylabel(error_label)
    ax.loglog(
        np.exp(x), np.exp(y_fit), linestyle=linestyle, color=color, label=fit_label
    )
    ax.loglog(np.exp(x), np.exp(y), marker, color=color)
    ax.legend()
    plt.tight_layout()
    plt.show()
    plt.rcParams.update(rcparams0)


def average_edge_length_vs_num_faces_plot(err_dict):
    rcparams0 = dict(plt.rcParams)  # save original rcparams
    textsize = 12
    plt.rcParams.update(
        {
            "font.size": textsize,
            "font.family": "serif",
            "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "text.latex.preamble": "",
            "figure.dpi": 300.0,
            "xtick.direction": "in",
            "xtick.labelsize": textsize,
            # "xtick.labeltop": False,
            # "xtick.minor.ndivs": 4,
            "xtick.minor.visible": True,
            # "xtick.top": True,
            "ytick.direction": "in",
            "ytick.labelsize": textsize,
            # "ytick.minor.ndivs": 4,
            "ytick.minor.visible": True,
            # "ytick.right": True,
            # "text.usetex": False,
            "figure.titlesize": textsize,
            "axes.titlesize": textsize,
            "axes.labelsize": textsize,
            # "lines.linewidth": 5,
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": textsize,
            # "legend.handletextpad": 0.2,
            "legend.loc": "upper right",
            "legend.borderaxespad": 0.15,
            "legend.borderpad": 0.0,
            "legend.handlelength": 0.75,
            "legend.handletextpad": 0.1,
            "legend.labelspacing": 0.0,
            "axes.labelpad": 0.0,
            "xtick.major.pad": 1.5,
            "ytick.major.pad": 1.5,
        }
    )

    fit_dict = log_log_fit(err_dict["Nf"], err_dict["mean_edge_length"])
    Xlabel = r"$N_f$"
    error_label = r"$h$"

    m = fit_dict["slope"]
    y_fit = fit_dict["fit_samples"]
    y = fit_dict["logY"]
    x = fit_dict["logX"]
    fit_label = r"$O\left(" + "N_f" + r"^{" + f"{round_to(m, n=3)}" + r"}\right)$"
    color = MATPLOTLIB_COLORS[0]
    marker = MATPLOTLIB_MARKERS[0]
    linestyle = MATPLOTLIB_LINESTYLES[2]

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(3.25, 3.25))
    fig.suptitle("Average edge length vs num faces")

    ax.set_xlabel(Xlabel)
    ax.set_ylabel(error_label)
    ax.loglog(
        np.exp(x), np.exp(y_fit), linestyle=linestyle, color=color, label=fit_label
    )
    ax.loglog(np.exp(x), np.exp(y), marker, color=color)
    ax.legend()
    plt.tight_layout()
    plt.show()
    plt.rcParams.update(rcparams0)


def average_combined_error_plot(err_dict):
    fig_path = "../output/average_combined_error_plot.svg"
    rcparams0 = dict(plt.rcParams)  # save original rcparams
    textsize = 12
    plt.rcParams.update(
        {
            "font.size": textsize,
            "font.family": "serif",
            "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "text.latex.preamble": "",
            "figure.dpi": 300.0,
            "xtick.direction": "in",
            "xtick.labelsize": textsize,
            # "xtick.labeltop": False,
            # "xtick.minor.ndivs": 4,
            "xtick.minor.visible": True,
            # "xtick.top": True,
            "ytick.direction": "in",
            "ytick.labelsize": textsize,
            # "ytick.minor.ndivs": 4,
            "ytick.minor.visible": True,
            # "ytick.right": True,
            # "text.usetex": False,
            "figure.titlesize": textsize,
            "axes.titlesize": textsize,
            "axes.labelsize": textsize,
            # "lines.linewidth": 5,
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": textsize,
            # "legend.handletextpad": 0.2,
            # "legend.loc": "upper right",
            # "legend.borderaxespad": 0.15,
            # "legend.borderpad": 0.0,
            "legend.handlelength": 0.75,
            "legend.handletextpad": 0.1,
            "legend.labelspacing": 0.0,
            "axes.labelpad": 0.0,
            "xtick.major.pad": 1.5,
            "ytick.major.pad": 1.5,
        }
    )

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(3.25, 3.25))
    fig.suptitle("Average combined error")
    ax.set_xlabel(r"$N_f$")
    ax.set_ylabel("error")

    # err_keys = ["mean_eps_H", "mean_eps_K", "mean_eps_F", "err_helfrich_energy"]
    # err_labels = [
    #     r"$\varepsilon_H$",
    #     r"$\varepsilon_K$",
    #     r"$\varepsilon_f$",
    #     r"$\varepsilon_U$",
    # ]
    err_keys = [
        "mean_eps_F",
        # "mean_eps_K",
        "mean_eps_H",
    ]
    err_labels = [
        r"$\varepsilon_f$",
        # r"$\varepsilon_K$",
        r"$\varepsilon_H$",
    ]

    for _ in range(len(err_keys)):
        err_key = err_keys[_]
        err_label = err_labels[_]
        color = MATPLOTLIB_COLORS[_]
        marker = MATPLOTLIB_MARKERS[_]
        linestyle = MATPLOTLIB_LINESTYLES[_]

        fit_dict = log_log_fit(err_dict["Nf"], err_dict[err_key])
        m = fit_dict["slope"]
        y_fit = fit_dict["fit_samples"]
        y = fit_dict["logY"]
        x = fit_dict["logX"]

        fit_label = r"$O\left(" + "N_f" + r"^{" + f"{round_to(m, n=3)}" + r"}\right)$"

        ax.loglog(
            np.exp(x), np.exp(y_fit), linestyle=linestyle, color=color, label=fit_label
        )
        ax.loglog(np.exp(x), np.exp(y), marker, color=color, label=err_label)

    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=600)
    plt.show()
    plt.rcParams.update(rcparams0)


def average_combined_h_vs_error_plot(err_dict):
    fig_path = "../output/average_combined_h_vs_error_plot.svg"
    rcparams0 = dict(plt.rcParams)  # save original rcparams
    textsize = 12
    plt.rcParams.update(
        {
            "font.size": textsize,
            "font.family": "serif",
            "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "text.latex.preamble": "",
            "figure.dpi": 300.0,
            "xtick.direction": "in",
            "xtick.labelsize": textsize,
            # "xtick.labeltop": False,
            # "xtick.minor.ndivs": 4,
            "xtick.minor.visible": True,
            # "xtick.top": True,
            "ytick.direction": "in",
            "ytick.labelsize": textsize,
            # "ytick.minor.ndivs": 4,
            "ytick.minor.visible": True,
            # "ytick.right": True,
            # "text.usetex": False,
            "figure.titlesize": textsize,
            "axes.titlesize": textsize,
            "axes.labelsize": textsize,
            # "lines.linewidth": 5,
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": textsize,
            # "legend.handletextpad": 0.2,
            # "legend.loc": "upper right",
            # "legend.borderaxespad": 0.15,
            # "legend.borderpad": 0.0,
            "legend.handlelength": 0.75,
            "legend.handletextpad": 0.1,
            "legend.labelspacing": 0.0,
            "axes.labelpad": 0.0,
            "xtick.major.pad": 1.5,
            "ytick.major.pad": 1.5,
        }
    )

    fig, ax = plt.subplots(nrows=1, ncols=1, figsize=(3.25, 3.25))
    fig.suptitle("Vertex-averaged bending traction and mean curvature error ")
    ax.set_xlabel(r"$h$")
    ax.set_ylabel("error")

    err_keys = [
        "mean_eps_F",
        "mean_eps_H",
    ]
    # err_labels = [
    #     r"$\varepsilon_f$",
    #     r"$\varepsilon_H$",
    # ]
    err_labels = [
        r"$f_{\text{bend}}$",
        r"$H$",
    ]

    for _ in range(len(err_keys)):
        err_key = err_keys[_]
        err_label = err_labels[_]
        color = MATPLOTLIB_COLORS[_]
        marker = MATPLOTLIB_MARKERS[_]
        linestyle = MATPLOTLIB_LINESTYLES[_]

        fit_dict = log_log_fit(err_dict["mean_edge_length"], err_dict[err_key])
        m = fit_dict["slope"]
        y_fit = fit_dict["fit_samples"]
        y = fit_dict["logY"]
        x = fit_dict["logX"]

        fit_label = r"$O\left(" + "h" + r"^{" + f"{round_to(m, n=3)}" + r"}\right)$"

        ax.loglog(
            np.exp(x), np.exp(y_fit), linestyle=linestyle, color=color, label=fit_label
        )
        ax.loglog(np.exp(x), np.exp(y), marker, color=color, label=err_label)

    # ax.set_xticks([0.05, 0.1, 0.2])
    # ax.set_xticklabels(['0.05', '0.1', '0.2'])
    # ax.xaxis.set_minor_formatter(NullFormatter())

    # ax.set_xscale("log", base=2)
    # ax.xaxis.set_minor_formatter(NullFormatter())
    # ax.set_xlim(0.03, 0.35)

    ax.set_xscale("log", base=2)
    ax.xaxis.set_minor_locator(LogLocator(base=2, subs=np.arange(1.2, 2, 0.1)))
    ax.xaxis.set_minor_formatter(NullFormatter())

    # xticks = np.exp(fit_dict["logX"])
    # xticklabels_data = err_dict["mean_edge_length"]
    # xticklabels = to_scinotation_tex(xticklabels_data, decimals=1)
    # ax.set_xticks(xticks)
    # ax.set_xticklabels(xticklabels)
    ax.tick_params(axis="x", which="minor", labelbottom=False)
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=600)
    plt.show()
    plt.rcParams.update(rcparams0)


#

err_dict = get_curvature_and_bending_convergence_data()

# average_gaussian_curvature_error_plot(err_dict)
# average_bending_stress_error_plot(err_dict)
# bending_energy_error_plot(err_dict)
# average_edge_length_vs_num_faces_plot(err_dict)

# average_mean_curvature_error_plot(err_dict)
#
# average_combined_error_plot(err_dict)

average_combined_h_vs_error_plot(err_dict)
# np.log(err_dict["mean_edge_length"])
