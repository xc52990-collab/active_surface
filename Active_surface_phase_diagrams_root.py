# -*- coding: utf-8 -*-
"""
Temperature-dependent chemical equilibrium calculation + convex hull phase diagram.

Main change:
    The equilibrium solver is changed from scan-based solving to scipy.optimize.root.

Unknowns:
    x = [phi_AR, phi_BR]

Equilibrium equations:
    eq1 = mu_A_bulk + mu_R - mu_AR = 0
    eq2 = mu_B_bulk + mu_R - mu_BR = 0
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import root
import time


# =============================================================================
# Parameters
# =============================================================================

para = {
    # -------------------------------------------------------------------------
    # Temperature model
    # -------------------------------------------------------------------------
    "T_tilde": 2.05,
    "chiS": 1.5,
    "chiH_over_T0": 4.0,

    # -------------------------------------------------------------------------
    # Bulk phase
    # -------------------------------------------------------------------------
    "phi_A_bulk": 0.25,
    "phi_B_bulk": 0.25,

    "eps_A_bulk": 1.0,
    "eps_B_bulk": 1.0,

    "chi_AS_bulk": 0.0,
    "chi_BS_bulk": 0.0,
    "chi_AB_bulk": 0.0,

    "w_A_bulk": np.log(2.0),
    "w_B_bulk": 0.0,
    "w_S_bulk": 0.0,

    # -------------------------------------------------------------------------
    # Solver domain
    # -------------------------------------------------------------------------
    "eps_AR_min": 1e-3,
    "eps_AR_max": 1.0 - 1e-3,

    "eps_BR_min": 1e-14,
    "eps_BR_max": 1e-6,

    "eps_RT_min": 1e-3,
    "eps_RT_max": 1.0 - 1e-3,

    # -------------------------------------------------------------------------
    # Root solver settings
    # -------------------------------------------------------------------------
    "n_phi_RT": 180,
    "n_AR_root": 25,
    "n_BR_root": 25,

    "root_tol": 1e-8,
    "residual_tol": 1e-6,

    "unique_tol_AR": 1e-6,
    "unique_tol_BR": 1e-10,

    "verbose_solver": False,
}


# =============================================================================
# Temperature-dependent membrane parameters
# =============================================================================

def update_T_dependent_params(para):
    """
    Update temperature-dependent membrane parameters.
    """

    T_tilde = para["T_tilde"]

    chi_value = para["chiS"] + para["chiH_over_T0"] / T_tilde

    # Entropy
    para["eps_AR_mem"] = 1.0
    para["eps_BR_mem"] = 1.0
    para["eps_R_mem"] = 1.0

    # Interaction
    para["chi_AR_R_mem"] = chi_value
    para["chi_AR_S_mem"] = chi_value

    para["chi_BR_R_mem"] = 0.0
    para["chi_BR_S_mem"] = 0.0
    para["chi_AR_BR_mem"] = 0.0
    para["chi_RS_mem"] = 0.0

    # Internal fields
    para["w_AR_mem"] = 7.0  - chi_value * T_tilde
    para["w_BR_mem"] = 12.0
    para["w_R_mem"] = 0.0
    para["w_S_mem"] = 0.0

    return para


# =============================================================================
# State variables
# =============================================================================

def calc_phi_R_S(phi_RT, phi_AR, phi_BR):
    phi_R = phi_RT - phi_AR - phi_BR
    phi_S = 1.0 - phi_RT
    return phi_R, phi_S


def is_valid_state(phi_RT, phi_AR, phi_BR):
    phi_R, phi_S = calc_phi_R_S(phi_RT, phi_AR, phi_BR)

    return (
        phi_AR > 0.0
        and phi_BR > 0.0
        and phi_R > 0.0
        and phi_S > 0.0
    )


# =============================================================================
# Bulk chemical potentials
# =============================================================================

def chemical_potential_bulk(para):
    phi_A = para["phi_A_bulk"]
    phi_B = para["phi_B_bulk"]
    phi_S = 1.0 - phi_A - phi_B

    if phi_A <= 0.0 or phi_B <= 0.0 or phi_S <= 0.0:
        return np.nan, np.nan

    mu_A = (
        para["eps_A_bulk"] * (np.log(phi_A) + 1.0)
        - np.log(phi_S) - 1.0
        + para["chi_AS_bulk"] * (phi_S - phi_A)
        - para["chi_BS_bulk"] * phi_B
        + para["chi_AB_bulk"] * phi_B
        + para["w_A_bulk"] - para["w_S_bulk"]
    )

    mu_B = (
        para["eps_B_bulk"] * (np.log(phi_B) + 1.0)
        - np.log(phi_S) - 1.0
        + para["chi_BS_bulk"] * (phi_S - phi_B)
        - para["chi_AS_bulk"] * phi_A
        + para["chi_AB_bulk"] * phi_A
        + para["w_B_bulk"] - para["w_S_bulk"]
    )

    return mu_A, mu_B


# =============================================================================
# Membrane free energy and chemical potentials
# =============================================================================

def free_energy_membrane(phi_RT, phi_AR, phi_BR, para):
    phi_R, phi_S = calc_phi_R_S(phi_RT, phi_AR, phi_BR)

    if not is_valid_state(phi_RT, phi_AR, phi_BR):
        return np.nan

    entropy = (
        para["eps_AR_mem"] * phi_AR * np.log(phi_AR)
        + para["eps_BR_mem"] * phi_BR * np.log(phi_BR)
        + para["eps_R_mem"] * phi_R * np.log(phi_R)
        + phi_S * np.log(phi_S)
    )

    interaction = (
        para["chi_AR_R_mem"] * phi_AR * phi_R
        + para["chi_AR_S_mem"] * phi_AR * phi_S
        + para["chi_BR_R_mem"] * phi_BR * phi_R
        + para["chi_BR_S_mem"] * phi_BR * phi_S
        + para["chi_AR_BR_mem"] * phi_AR * phi_BR
        + para["chi_RS_mem"] * phi_R * phi_S
    )

    internal = (
        para["w_AR_mem"] * phi_AR
        + para["w_BR_mem"] * phi_BR
        + para["w_R_mem"] * phi_R
        + para["w_S_mem"] * phi_S
    )

    T_tilde = para["T_tilde"]

    return T_tilde * (entropy + interaction) + internal


def chemical_potential_membrane(phi_RT, phi_AR, phi_BR, para):
    phi_R, phi_S = calc_phi_R_S(phi_RT, phi_AR, phi_BR)

    if not is_valid_state(phi_RT, phi_AR, phi_BR):
        return np.nan, np.nan, np.nan

    T_tilde = para["T_tilde"]

    mu_AR = (
        T_tilde * (para["eps_AR_mem"] * (np.log(phi_AR) + 1.0)
        - np.log(phi_S) - 1.0
        + para["chi_AR_R_mem"] * phi_R
        + para["chi_AR_S_mem"] * (phi_S - phi_AR)
        - para["chi_BR_S_mem"] * phi_BR
        + para["chi_AR_BR_mem"] * phi_BR
        - para["chi_RS_mem"] * phi_R)
        + para["w_AR_mem"] - para["w_S_mem"]
    )

    mu_BR = (
        T_tilde * (para["eps_BR_mem"] * (np.log(phi_BR) + 1.0)
        - np.log(phi_S) - 1.0
        + para["chi_BR_R_mem"] * phi_R
        + para["chi_BR_S_mem"] * (phi_S - phi_BR)
        - para["chi_AR_S_mem"] * phi_AR
        + para["chi_AR_BR_mem"] * phi_AR
        - para["chi_RS_mem"] * phi_R)
        + para["w_BR_mem"] - para["w_S_mem"]
    )

    mu_R = (
        T_tilde * (para["eps_R_mem"] * (np.log(phi_R) + 1.0)
        - np.log(phi_S) - 1.0
        + para["chi_AR_R_mem"] * phi_AR
        + para["chi_BR_R_mem"] * phi_BR
        - para["chi_AR_S_mem"] * phi_AR
        - para["chi_BR_S_mem"] * phi_BR
        + para["chi_RS_mem"] * (phi_S - phi_R))
        + para["w_R_mem"] - para["w_S_mem"]
    )

    return mu_AR, mu_BR, mu_R


# =============================================================================
# Equilibrium equations
# =============================================================================

def eq1(phi_RT, phi_AR, phi_BR, mu_A_bulk, para):
    mu_AR, _, mu_R = chemical_potential_membrane(
        phi_RT, phi_AR, phi_BR, para
    )

    if np.isnan(mu_AR) or np.isnan(mu_R):
        return np.nan

    return mu_A_bulk + mu_R - mu_AR


def eq2(phi_RT, phi_AR, phi_BR, mu_B_bulk, para):
    _, mu_BR, mu_R = chemical_potential_membrane(
        phi_RT, phi_AR, phi_BR, para
    )

    if np.isnan(mu_BR) or np.isnan(mu_R):
        return np.nan

    return mu_B_bulk + mu_R - mu_BR


# =============================================================================
# Root solver
# =============================================================================

def nonlinear_equations(x, phi_RT, mu_A_bulk, mu_B_bulk, para):
    phi_AR = x[0]
    phi_BR = x[1]

    # root is unconstrained, so protect the physical domain.
    if not is_valid_state(phi_RT, phi_AR, phi_BR):
        return np.array([1e8, 1e8])

    mu_AR, mu_BR, mu_R = chemical_potential_membrane(
        phi_RT, phi_AR, phi_BR, para
    )

    if np.isnan(mu_AR) or np.isnan(mu_BR) or np.isnan(mu_R):
        return np.array([1e8, 1e8])

    res1 = mu_A_bulk + mu_R - mu_AR
    res2 = mu_B_bulk + mu_R - mu_BR

    return np.array([res1, res2])


def unique_solutions(solutions, para):
    unique = []

    tol_AR = para["unique_tol_AR"]
    tol_BR = para["unique_tol_BR"]

    for sol in solutions:
        phi_AR, phi_BR = sol

        is_new = True

        for old in unique:
            old_AR, old_BR = old

            if abs(phi_AR - old_AR) < tol_AR and abs(phi_BR - old_BR) < tol_BR:
                is_new = False
                break

        if is_new:
            unique.append(sol)

    return unique


def make_initial_guesses(phi_RT, para):
    """
    phi_AR is sampled linearly.
    phi_BR is sampled logarithmically.
    """

    phi_AR_max = min(
        para["eps_AR_max"],
        phi_RT - para["eps_BR_min"] - 1e-12
    )

    if phi_AR_max <= para["eps_AR_min"]:
        return []

    phi_BR_max = min(
        para["eps_BR_max"],
        phi_RT - para["eps_AR_min"] - 1e-12
    )

    if phi_BR_max <= para["eps_BR_min"]:
        return []

    phi_AR_vals = np.linspace(
        para["eps_AR_min"],
        phi_AR_max,
        para["n_AR_root"]
    )

    phi_BR_vals = np.logspace(
        np.log10(para["eps_BR_min"]),
        np.log10(phi_BR_max),
        para["n_BR_root"]
    )

    guesses = []

    for phi_AR0 in phi_AR_vals:
        for phi_BR0 in phi_BR_vals:
            if is_valid_state(phi_RT, phi_AR0, phi_BR0):
                guesses.append(np.array([phi_AR0, phi_BR0], dtype=float))

    return guesses


def solve_one_root(phi_RT, mu_A_bulk, mu_B_bulk, para, x0):
    sol = root(
        nonlinear_equations,
        x0,
        args=(phi_RT, mu_A_bulk, mu_B_bulk, para),
        method="hybr",
        tol=para["root_tol"]
    )

    if not sol.success:
        return None

    phi_AR = sol.x[0]
    phi_BR = sol.x[1]

    if not is_valid_state(phi_RT, phi_AR, phi_BR):
        return None

    if np.linalg.norm(sol.fun) > para["residual_tol"]:
        return None

    return [phi_AR, phi_BR]


def solve_one_phi_RT(phi_RT, para):
    results = []
    solutions = []

    T_tilde = para["T_tilde"]
    mu_A_bulk, mu_B_bulk = chemical_potential_bulk(para)

    if np.isnan(mu_A_bulk) or np.isnan(mu_B_bulk):
        return []

    initial_guesses = make_initial_guesses(phi_RT, para)

    for x0 in initial_guesses:
        sol = solve_one_root(
            phi_RT,
            mu_A_bulk,
            mu_B_bulk,
            para,
            x0
        )

        if sol is not None:
            solutions.append(sol)

    solutions = unique_solutions(solutions, para)

    for phi_AR, phi_BR in solutions:
        phi_R = phi_RT - phi_AR - phi_BR

        if not is_valid_state(phi_RT, phi_AR, phi_BR):
            continue

        f_val = free_energy_membrane(
            phi_RT,
            phi_AR,
            phi_BR,
            para
        )

        if np.isfinite(f_val):
            results.append([
                phi_RT,
                phi_AR,
                phi_BR,
                phi_R,
                f_val
            ])

    return results


def solve_all_phi_RT(para):
    all_results = []

    phi_RT_vals = np.linspace(
        para["eps_RT_min"],
        para["eps_RT_max"],
        para["n_phi_RT"]
    )

    for phi_RT in phi_RT_vals:
        results = solve_one_phi_RT(phi_RT, para)

        if para.get("verbose_solver", False):
            print(f"phi_RT = {phi_RT:.6f}, solutions = {len(results)}")

        all_results.extend(results)

    if len(all_results) == 0:
        print("No solutions found.")
        return []

    data = np.array(all_results, dtype=float)

    grouped_results = []
    current_group = [data[0]]

    for i in range(1, len(data)):
        current_phi_RT = current_group[-1][0]
        new_phi_RT = data[i, 0]

        if abs(new_phi_RT - current_phi_RT) < 1e-12:
            current_group.append(data[i])
        else:
            grouped_results.append(current_group)
            current_group = [data[i]]

    grouped_results.append(current_group)

    return grouped_results


# =============================================================================
# Branch construction
# =============================================================================

def build_branches(grouped_results):
    branches = []

    for group in grouped_results:
        group = sorted(group, key=lambda row: row[1])

        for branch_id, row in enumerate(group):
            phi_RT = row[0]
            phi_AR = row[1]
            phi_BR = row[2]
            phi_R = row[3]
            f_val = row[4]

            while len(branches) <= branch_id:
                branches.append({
                    "phi_RT": [],
                    "phi_AR": [],
                    "phi_BR": [],
                    "phi_R": [],
                    "f": []
                })

            branches[branch_id]["phi_RT"].append(phi_RT)
            branches[branch_id]["phi_AR"].append(phi_AR)
            branches[branch_id]["phi_BR"].append(phi_BR)
            branches[branch_id]["phi_R"].append(phi_R)
            branches[branch_id]["f"].append(f_val)

    return branches


# =============================================================================
# Plotting
# =============================================================================

def plot_single_T(grouped_results, T_tilde):
    if len(grouped_results) == 0:
        print("No grouped results to plot.")
        return

    branches = build_branches(grouped_results)

    plot_items = [
        ("phi_R", r"$\phi_R$", r"$\phi_{RT}$ vs $\phi_R$"),
        ("phi_AR", r"$\phi_{AR}$", r"$\phi_{RT}$ vs $\phi_{AR}$"),
        ("f", r"$\bar{f}/k_BT_0$", r"$\phi_{RT}$ vs $\bar{f}/k_BT_0$"),
    ]

    for key, ylabel, title in plot_items:
        plt.figure(figsize=(6.5, 4.8))

        for i, branch in enumerate(branches):
            plt.plot(
                branch["phi_RT"],
                branch[key],
                "o-",
                markersize=3,
                linewidth=1.2,
                label=f"Branch {i + 1}"
            )

        plt.xlabel(r"$\phi_{RT}$")
        plt.ylabel(ylabel)
        plt.title(title + rf", $\tilde{{T}}={T_tilde}$")
        plt.xlim(0, 1)

        if key != "f":
            plt.ylim(0, 1)

        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.show()


def plot_all_T_overlay(all_branches_by_T):
    if len(all_branches_by_T) == 0:
        print("No branches to plot.")
        return

    plot_items = [
        ("phi_R", r"$\phi_R$", r"$\phi_{RT}$ vs $\phi_R$"),
        ("phi_AR", r"$\phi_{AR}$", r"$\phi_{RT}$ vs $\phi_{AR}$"),
        ("f", r"$\bar{f}/k_BT_0$", r"$\phi_{RT}$ vs $\bar{f}/k_BT_0$"),
    ]

    T_values = sorted(all_branches_by_T.keys())

    cmap = plt.cm.coolwarm
    norm = plt.Normalize(vmin=min(T_values), vmax=max(T_values))

    for key, ylabel, title in plot_items:
        fig, ax = plt.subplots(figsize=(6.5, 4.8))

        for T_tilde in T_values:
            branches = all_branches_by_T[T_tilde]
            color = cmap(norm(T_tilde))

            for branch in branches:
                ax.plot(
                    branch["phi_RT"],
                    branch[key],
                    "o-",
                    markersize=2.5,
                    linewidth=1.1,
                    color=color,
                    alpha=0.95
                )

        ax.set_xlabel(r"$\phi_{RT}$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(0, 1)

        if key != "f":
            ax.set_ylim(0, 1)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])

        cbar = fig.colorbar(sm, ax=ax, pad=0.02)
        cbar.set_label(r"$\tilde{T}=T/T_0$")

        fig.tight_layout()
        plt.show()


# =============================================================================
# Convex hull helpers
# =============================================================================

def grouped_results_to_rows(grouped_results):
    rows = []

    for group in grouped_results:
        for row in group:
            rows.append(row)

    if len(rows) == 0:
        return np.empty((0, 5))

    rows = np.array(rows, dtype=float)
    rows = rows[np.all(np.isfinite(rows), axis=1)]

    return rows


def keep_lowest_f_at_each_phi_RT(rows, ndigits=12):
    if len(rows) == 0:
        return rows

    keys = np.round(rows[:, 0], ndigits)
    unique_keys = np.unique(keys)

    selected_rows = []

    for key in unique_keys:
        sub = rows[keys == key]
        best = sub[np.argmin(sub[:, 4])]
        selected_rows.append(best)

    selected_rows = np.array(selected_rows, dtype=float)
    selected_rows = selected_rows[np.argsort(selected_rows[:, 0])]

    return selected_rows


def lower_convex_hull_indices(rows, cross_tol=1e-12):
    if len(rows) <= 2:
        return np.arange(len(rows), dtype=int)

    hull = []

    def cross(i, j, k):
        xi, yi = rows[i, 0], rows[i, 4]
        xj, yj = rows[j, 0], rows[j, 4]
        xk, yk = rows[k, 0], rows[k, 4]

        return (xj - xi) * (yk - yi) - (yj - yi) * (xk - xi)

    for i in range(len(rows)):
        while len(hull) >= 2:
            i0 = hull[-2]
            i1 = hull[-1]

            if cross(i0, i1, i) <= cross_tol:
                hull.pop()
            else:
                break

        hull.append(i)

    return np.array(hull, dtype=int)


def find_common_tangent_segments(rows, hull_idx, min_skip=3, gap_tol=1e-5):
    segments = []

    for a, b in zip(hull_idx[:-1], hull_idx[1:]):
        if b - a <= min_skip:
            continue

        xL, fL = rows[a, 0], rows[a, 4]
        xR, fR = rows[b, 0], rows[b, 4]

        if abs(xR - xL) < 1e-14:
            continue

        mid = rows[a + 1:b]

        if len(mid) == 0:
            continue

        f_line = fL + (fR - fL) * (mid[:, 0] - xL) / (xR - xL)
        gaps = mid[:, 4] - f_line
        max_gap = np.max(gaps)

        if max_gap > gap_tol:
            segments.append({
                "left_row": rows[a],
                "right_row": rows[b],
                "left_index": a,
                "right_index": b,
                "max_gap": max_gap,
            })

    return segments


def convex_hull_for_one_T(T_tilde, para_template, min_skip=3, gap_tol=1e-5):
    para_T = para_template.copy()
    para_T["T_tilde"] = T_tilde
    para_T = update_T_dependent_params(para_T)

    grouped_results = solve_all_phi_RT(para_T)

    if len(grouped_results) == 0:
        return {
            "T_tilde": T_tilde,
            "grouped_results": [],
            "rows": np.empty((0, 5)),
            "rows_min": np.empty((0, 5)),
            "hull_idx": np.array([], dtype=int),
            "segments": [],
        }

    rows = grouped_results_to_rows(grouped_results)
    rows_min = keep_lowest_f_at_each_phi_RT(rows)

    if len(rows_min) < 3:
        hull_idx = np.arange(len(rows_min), dtype=int)
        segments = []
    else:
        hull_idx = lower_convex_hull_indices(rows_min)
        segments = find_common_tangent_segments(
            rows_min,
            hull_idx,
            min_skip=min_skip,
            gap_tol=gap_tol
        )

    for seg in segments:
        seg["T_tilde"] = T_tilde

    return {
        "T_tilde": T_tilde,
        "grouped_results": grouped_results,
        "rows": rows,
        "rows_min": rows_min,
        "hull_idx": hull_idx,
        "segments": segments,
    }


def plot_convex_hull_check(result_one_T):
    T_tilde = result_one_T["T_tilde"]
    rows_min = result_one_T["rows_min"]
    hull_idx = result_one_T["hull_idx"]
    segments = result_one_T["segments"]

    if len(rows_min) == 0:
        print(f"No rows to plot for T_tilde = {T_tilde}")
        return

    plt.figure(figsize=(6.5, 4.8))

    plt.plot(
        rows_min[:, 0],
        rows_min[:, 4],
        "o",
        markersize=3,
        color="0.65",
        label="Equilibrium points"
    )

    if len(hull_idx) > 0:
        plt.plot(
            rows_min[hull_idx, 0],
            rows_min[hull_idx, 4],
            "-",
            linewidth=1.5,
            color="tab:blue",
            label="Lower convex hull"
        )

    for i, seg in enumerate(segments):
        L = seg["left_row"]
        R = seg["right_row"]

        label = "Common tangent" if i == 0 else None

        plt.plot(
            [L[0], R[0]],
            [L[4], R[4]],
            "-",
            linewidth=2.5,
            color="green",
            label=label
        )

        plt.plot(
            [L[0], R[0]],
            [L[4], R[4]],
            "o",
            markersize=6,
            color="green"
        )

    plt.xlabel(r"$\phi_{RT}$")
    plt.ylabel(r"$\bar{f}/k_BT_0$")
    plt.title(rf"Convex hull check, $\tilde{{T}}={T_tilde:.3g}$")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def construct_phase_diagram_d(T_list, para_template, min_skip=3, gap_tol=1e-5):
    all_results_by_T = {}
    all_segments = []

    for T_tilde in T_list:
        result = convex_hull_for_one_T(
            T_tilde,
            para_template,
            min_skip=min_skip,
            gap_tol=gap_tol
        )

        all_results_by_T[T_tilde] = result

        if len(result["segments"]) > 0:
            all_segments.extend(result["segments"])

        print(
            f"T_tilde = {T_tilde:.4f}, "
            f"points = {len(result['rows_min'])}, "
            f"segments = {len(result['segments'])}"
        )

    return all_results_by_T, all_segments


def plot_phase_diagram_d(all_segments):
    if len(all_segments) == 0:
        print("No coexistence segments found.")
        return

    plt.figure(figsize=(6.2, 5.0))

    left_points = []
    right_points = []

    for seg in all_segments:
        T_tilde = seg["T_tilde"]

        L = seg["left_row"]
        R = seg["right_row"]

        phi_L = L[0]
        phi_R = R[0]

        if phi_L > phi_R:
            phi_L, phi_R = phi_R, phi_L

        left_points.append([phi_L, T_tilde])
        right_points.append([phi_R, T_tilde])

        plt.plot(
            [phi_L, phi_R],
            [T_tilde, T_tilde],
            ":",
            color="green",
            linewidth=0.9,
            alpha=0.8
        )

        plt.plot(
            [phi_L, phi_R],
            [T_tilde, T_tilde],
            "o",
            color="green",
            markersize=4
        )

    left_points = np.array(left_points)
    right_points = np.array(right_points)

    left_points = left_points[np.argsort(left_points[:, 1])]
    right_points = right_points[np.argsort(right_points[:, 1])]

    plt.plot(
        left_points[:, 0],
        left_points[:, 1],
        "-",
        color="green",
        linewidth=1.8,
        label="Binodal"
    )

    plt.plot(
        right_points[:, 0],
        right_points[:, 1],
        "-",
        color="green",
        linewidth=1.8
    )

    plt.xlabel(r"$\phi_{RT}$")
    plt.ylabel(r"$\tilde{T}=T/T_0$")
    plt.title(r"Phase diagram from lower convex hull")

    plt.xlim(0, 1)
    plt.ylim(0, 10)

    plt.legend()
    plt.tight_layout()
    plt.show()


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":

    start = time.time()

    # -------------------------------------------------------------------------
    # Choose which part to run
    # -------------------------------------------------------------------------

    RUN_SINGLE_T_EXAMPLE = True
    RUN_ALL_T_OVERLAY = True
    RUN_PHASE_DIAGRAM_D = True

    # -------------------------------------------------------------------------
    # Case 1: single T_tilde example
    # -------------------------------------------------------------------------

    if RUN_SINGLE_T_EXAMPLE:
        single_T = 2.05

        para_single = para.copy()
        para_single["T_tilde"] = single_T
        para_single = update_T_dependent_params(para_single)

        grouped_single = solve_all_phi_RT(para_single)
        plot_single_T(grouped_single, single_T)

    # -------------------------------------------------------------------------
    # Case 2: overlay all T_tilde values
    # -------------------------------------------------------------------------

    if RUN_ALL_T_OVERLAY:
        T_list_overlay = [2.05, 2.8, 3.3, 4.0, 5.0, 6.0, 7.0, 7.95, 8.4]

        all_branches_by_T = {}

        for T_tilde in T_list_overlay:
            para_T = para.copy()
            para_T["T_tilde"] = T_tilde
            para_T = update_T_dependent_params(para_T)

            grouped_results = solve_all_phi_RT(para_T)

            if len(grouped_results) == 0:
                print(f"No solutions found for T_tilde = {T_tilde}")
                continue

            branches = build_branches(grouped_results)
            all_branches_by_T[T_tilde] = branches

        plot_all_T_overlay(all_branches_by_T)

    # -------------------------------------------------------------------------
    # Case 3: phase diagram
    # -------------------------------------------------------------------------

    if RUN_PHASE_DIAGRAM_D:
        para_phase = para.copy()

        # Start with moderate values.
        # Increase them after the code runs correctly.
        para_phase["n_phi_RT"] = 120
        para_phase["n_AR_root"] = 8
        para_phase["n_BR_root"] = 10

        T_list_d = np.linspace(2.05, 8.4, 50)

        all_results_by_T, all_segments = construct_phase_diagram_d(
            T_list_d,
            para_phase,
            min_skip=4,
            gap_tol=1e-5
        )

        # Diagnostic check at one temperature
        T_check_target = 3.3
        T_check = min(T_list_d, key=lambda x: abs(x - T_check_target))
        plot_convex_hull_check(all_results_by_T[T_check])

        # Final phase diagram
        plot_phase_diagram_d(all_segments)

    end = time.time()
    print("Total time:", end - start)
