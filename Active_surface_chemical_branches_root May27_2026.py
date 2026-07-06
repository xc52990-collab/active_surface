# -*- coding: utf-8 -*-
"""
Created on Fri May  8 14:14:31 2026

@author: 11398
"""

import numpy as np
from scipy.optimize import root
import matplotlib.pyplot as plt
from pathlib import Path

import time

# =============================================================================
# Parameters
# =============================================================================

para = {
        
    ## bulk
    #composition
    "phi_A_bulk": 0.25,
    "phi_B_bulk": 0.25,
    
    #entropy
    "eps_A_bulk": 1.0,
    "eps_B_bulk": 1.0,
    
    #interaction
    "chi_AS_bulk": 0.0,
    "chi_BS_bulk": 0.0,
    "chi_AB_bulk": 0.0,
    
    #internal
    "w_A_bulk": np.log(2.0),
    "w_B_bulk": 0.0,
    "w_S_bulk": 0.0,
    
    ## membrane
    #entropy
    "eps_AR_mem": 0.5,
    "eps_BR_mem": 0.5, 
    "eps_R_mem": 0.5,
    
    #interaction
    "chi_AR_R_mem": 10.6/4.6,
    "chi_AR_S_mem": 10.6/4.6,
    "chi_BR_R_mem": 0.0,
    "chi_BR_S_mem": 0.0,
    "chi_AR_BR_mem": 0.0,
    "chi_RS_mem": 0.0, 
    
    #internal
    "w_AR_mem": -3.6, #-3.6,
    "w_BR_mem": 0,
    "w_R_mem": 0.0,
    "w_S_mem": 0.0,
    
    ##    
    #AR
    "eps_AR_min": 1e-3,
    "eps_AR_max": 1-1e-3,
    "n_grid_AR": 200,
    "n_AR_root": 25,

    #BR initial guess
    "eps_BR_min": 1e-8,
    "eps_BR_max": 0.5,
    "n_grid_BR": 100,
    "n_BR_root": 25,

    #RT
    "eps_RT_min": 1e-3,
    "eps_RT_max": 1-1e-3,
    "n_phi_RT": 100,
        
        }


# =============================================================================
# State variables
# =============================================================================
def calc_phi_R_S(phi_RT, phi_AR, phi_BR):
    phi_R = phi_RT - phi_AR - phi_BR
    phi_S = 1.0 - phi_RT
    return phi_R, phi_S


def is_valid_state(phi_RT, phi_AR, phi_BR):
    phi_R, phi_S = calc_phi_R_S(phi_RT, phi_AR, phi_BR)
    return phi_AR > 0 and phi_BR > 0 and phi_R > 0 and phi_S > 0


# =============================================================================
# Bulk chemical potentials
# =============================================================================
def chemical_potential_bulk(para):
    """Compute bulk chemical potentials mu_A and mu_B."""
    phi_A = para["phi_A_bulk"]
    phi_B = para["phi_B_bulk"]
    
    phi_S = 1.0 - phi_A - phi_B

    if phi_A <= 0 or phi_B <= 0 or phi_S <= 0:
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
    """Compute membrane free energy."""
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

    return 4.6 * (entropy + interaction) + internal


def chemical_potential_membrane(phi_RT, phi_AR, phi_BR, para):
    """Compute membrane chemical potentials mu_AR, mu_BR, and mu_R."""
    phi_R, phi_S = calc_phi_R_S(phi_RT, phi_AR, phi_BR)

    if not is_valid_state(phi_RT, phi_AR, phi_BR):
        return np.nan, np.nan, np.nan

    mu_AR = (
        4.6 * (para["eps_AR_mem"] * (np.log(phi_AR) + 1.0)
        - np.log(phi_S) - 1.0
        + para["chi_AR_R_mem"] * phi_R
        + para["chi_AR_S_mem"] * (phi_S - phi_AR)
        - para["chi_BR_S_mem"] * phi_BR
        + para["chi_AR_BR_mem"] * phi_BR
        - para["chi_RS_mem"] * phi_R)
        + para["w_AR_mem"] - para["w_S_mem"]
    )

    mu_BR = (
        4.6 * (para["eps_BR_mem"] * (np.log(phi_BR) + 1.0)
        - np.log(phi_S) - 1.0
        + para["chi_BR_R_mem"] * phi_R
        + para["chi_BR_S_mem"] * (phi_S - phi_BR)
        - para["chi_AR_S_mem"] * phi_AR
        + para["chi_AR_BR_mem"] * phi_AR
        - para["chi_RS_mem"] * phi_R)
        + para["w_BR_mem"] - para["w_S_mem"]
    )

    mu_R = (
        4.6 * (para["eps_R_mem"] * (np.log(phi_R) + 1.0)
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
    """Compute eq1 = mu_A_bulk + mu_R - mu_AR."""
    mu_AR, _, mu_R = chemical_potential_membrane(phi_RT, phi_AR, phi_BR, para)

    if np.isnan(mu_AR) or np.isnan(mu_R):
        return np.nan

    return mu_A_bulk + mu_R - mu_AR


def eq2(phi_RT, phi_AR, phi_BR, mu_B_bulk, para):
    """Compute eq2 = mu_B_bulk + mu_R - mu_BR."""
    _, mu_BR, mu_R = chemical_potential_membrane(phi_RT, phi_AR, phi_BR, para)

    if np.isnan(mu_BR) or np.isnan(mu_R):
        return np.nan

    return mu_B_bulk + mu_R - mu_BR


def nonlinear_equations(x, phi_RT, mu_A_bulk, mu_B_bulk, para):
    phi_AR = x[0]
    phi_BR = x[1]

    # If the state is not physical, return a large residual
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

# =============================================================================
# Solver_root
# =============================================================================
def unique_solutions(solutions, tol=1e-6):
    unique = []

    for sol in solutions:
        phi_AR, phi_BR = sol

        is_new = True

        for old in unique:
            old_AR, old_BR = old

            dist = np.sqrt(
                (phi_AR - old_AR) ** 2
                + (phi_BR - old_BR) ** 2
            )

            if dist < tol:
                is_new = False
                break

        if is_new:
            unique.append(sol)

    return unique

def solve_one_root(phi_RT, para, x0):
    
    mu_A_bulk, mu_B_bulk = chemical_potential_bulk(para)

    sol = root(
        nonlinear_equations,
        x0,
        args=(phi_RT, mu_A_bulk, mu_B_bulk, para),
        method="hybr"
    )
    
    if not sol.success:
        return None
    
    phi_AR = sol.x[0]
    phi_BR = sol.x[1]

    # Check physical constraints
    if not is_valid_state(phi_RT, phi_AR, phi_BR):
        return None

    # Check whether the equations are really solved
    if np.linalg.norm(sol.fun) > 1e-6:
        return None
    
    return [phi_AR, phi_BR]

def solve_one_phi_RT_root(phi_RT, para):
    #T_tilde = 4.6
    results = []
    solutions = []
    
    phi_AR_vals = np.linspace(para["eps_AR_min"], para["eps_AR_max"], para["n_AR_root"])
    phi_BR_vals = np.logspace(np.log10(para["eps_BR_min"]), np.log10(para["eps_BR_max"]), para["n_BR_root"])

    #phi_BR_vals = np.linspace(para["eps_BR_min"], para["eps_BR_max"], para["n_BR_root"])
    
    for phi_AR0 in phi_AR_vals:
        for phi_BR0 in phi_BR_vals:
            x0 = np.array([phi_AR0, phi_BR0])
            sol = solve_one_root(phi_RT, para, x0)
            if sol is not None:
                solutions.append(sol)
            
    solutions = unique_solutions(solutions)
    
    for phi_AR, phi_BR in solutions:
        phi_R = phi_RT - phi_AR - phi_BR

        f_val = free_energy_membrane(phi_RT, phi_AR, phi_BR, para)

        results.append([phi_RT, phi_AR, phi_BR, phi_R, f_val])

    return results     


# =============================================================================
# Solver_scan
# =============================================================================

def solve_eq1_for_fixed_phi_BR(phi_RT, phi_BR, para):
    phi_AR_vals = np.linspace(para["eps_AR_min"], para["eps_AR_max"], para["n_grid_AR"])
    res1 = []
    mu_A_bulk, _ = chemical_potential_bulk(para)
    for i in range(len(phi_AR_vals)):
        phi_AR = phi_AR_vals[i]
        res1.append(eq1(phi_RT, phi_AR, phi_BR, mu_A_bulk, para))
    roots = []
    for ii in range(len(res1)-1):
        if(res1[ii]*res1[ii+1]<0):
          roots.append(0.5*(phi_AR_vals[ii] + phi_AR_vals[ii+1]))
    return roots

def solve_eq2(phi_RT, para):
    roots1 = []
    solutions = []
    all_candidates = []
    _, mu_B_bulk = chemical_potential_bulk(para)
    phi_BR_vals = np.linspace(para["eps_BR_min"], para["eps_BR_max"], para["n_grid_BR"])
    
    for phi_BR in phi_BR_vals:
    
        current_candidates = []
    
        roots1 = solve_eq1_for_fixed_phi_BR(phi_RT, phi_BR, para)
    
        for phi_AR in roots1:
            res2 = eq2(phi_RT, phi_AR, phi_BR, mu_B_bulk, para)
            current_candidates.append([phi_AR, phi_BR, res2])
    
        all_candidates.append(current_candidates)
        

    for j in range(len(all_candidates) - 1):
    
        left_candidates = all_candidates[j]
        right_candidates = all_candidates[j + 1]
    
        for left in left_candidates:
            phi_AR_left, phi_BR_left, r2_left = left
    
            for right in right_candidates:
                phi_AR_right, phi_BR_right, r2_right = right
    
                if abs(phi_AR_left - phi_AR_right) > 0.05: #branch_tol
                    continue
    
                if r2_left * r2_right < 0:
    
                    phi_AR_sol = 0.5 * (phi_AR_left + phi_AR_right)
                    phi_BR_sol = 0.5 * (phi_BR_left + phi_BR_right)
    
                    solutions.append([phi_AR_sol, phi_BR_sol])
        
    return solutions

def solve_one_phi_RT(phi_RT, para):

    results = []
    
    #T_tilde = 4.6

    solutions = solve_eq2(phi_RT, para)

    for phi_AR, phi_BR in solutions:
        phi_R = phi_RT - phi_AR - phi_BR

        f_val = free_energy_membrane(phi_RT, phi_AR, phi_BR, para) 

        results.append([phi_RT, phi_AR, phi_BR, phi_R, f_val])

    return results
    
def solve_all_phi_RT(para):

    all_results = []

    phi_RT_vals = np.linspace(
        para["eps_RT_min"],
        para["eps_RT_max"],
        para["n_phi_RT"]
    )

    for phi_RT in phi_RT_vals:
        results = solve_one_phi_RT_root(phi_RT, para)
        #results = solve_one_phi_RT(phi_RT, para)
        all_results.extend(results)
    
    #all_results = [phi_RT, phi_AR, phi_BR, phi_R, f_val]
    data = np.array(all_results)
    
    #group by the same phi_RT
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

def build_branches(grouped_results):
    branches = []
    
    for group in grouped_results:
        
        # Sort solutions at the same phi_RT by phi_AR
        group = sorted(group, key = lambda row: row[1])
        for branch_id, row in enumerate(group):

            phi_RT = row[0]
            phi_AR = row[1]
            phi_BR = row[2]
            phi_R  = row[3]
            f_val  = row[4]
            # Create new branch if needed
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


def build_lowest_free_energy_curve(grouped_results):
    """Select the lowest-free-energy solution at each phi_RT."""
    rows = []

    for group in grouped_results:
        finite_group = [row for row in group if np.isfinite(row[4])]

        if not finite_group:
            continue

        best_row = min(finite_group, key=lambda row: row[4])
        rows.append(best_row)

    data = np.array(rows)

    return {
        "phi_RT": data[:, 0],
        "phi_AR": data[:, 1],
        "phi_BR": data[:, 2],
        "phi_R": data[:, 3],
        "f": data[:, 4],
    }


def lower_convex_hull(x_vals, y_vals, tol=1e-12):
    """Compute the lower convex hull for a one-dimensional free-energy curve."""
    points = []

    for idx, (x_val, y_val) in enumerate(zip(x_vals, y_vals)):
        if np.isfinite(x_val) and np.isfinite(y_val):
            points.append((x_val, y_val, idx))

    points = sorted(points, key=lambda item: item[0])
    hull = []

    for point in points:
        while len(hull) >= 2:
            x0, y0, _ = hull[-2]
            x1, y1, _ = hull[-1]
            x2, y2, _ = point

            cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)

            if cross > tol:
                break

            hull.pop()

        hull.append(point)

    hull_x = np.array([point[0] for point in hull])
    hull_y = np.array([point[1] for point in hull])
    hull_indices = np.array([point[2] for point in hull], dtype=int)

    return hull_x, hull_y, hull_indices


def analyze_phase_separation(grouped_results, tol=1e-6):
    lowest = build_lowest_free_energy_curve(grouped_results)
    hull_x, hull_y, hull_indices = lower_convex_hull(lowest["phi_RT"], lowest["f"])
    f_hull = np.interp(lowest["phi_RT"], hull_x, hull_y)
    delta_f = lowest["f"] - f_hull
    separated = delta_f > tol

    regions = []
    start_idx = None

    for idx, is_separated in enumerate(separated):
        if is_separated and start_idx is None:
            start_idx = idx

        if start_idx is not None and (not is_separated or idx == len(separated) - 1):
            end_idx = idx if is_separated else idx - 1

            left_candidates = hull_indices[hull_indices <= start_idx]
            right_candidates = hull_indices[hull_indices >= end_idx]

            left_idx = left_candidates[-1] if len(left_candidates) else start_idx
            right_idx = right_candidates[0] if len(right_candidates) else end_idx

            regions.append({
                "unstable_min_phi_RT": lowest["phi_RT"][start_idx],
                "unstable_max_phi_RT": lowest["phi_RT"][end_idx],
                "left_binodal_phi_RT": lowest["phi_RT"][left_idx],
                "right_binodal_phi_RT": lowest["phi_RT"][right_idx],
                "max_delta_f": np.max(delta_f[start_idx:end_idx + 1]),
            })

            start_idx = None

    return {
        "lowest": lowest,
        "hull_phi_RT": hull_x,
        "hull_f": hull_y,
        "hull_indices": hull_indices,
        "f_hull_interp": f_hull,
        "delta_f": delta_f,
        "separated": separated,
        "regions": regions,
    }


def print_phase_separation_summary(analysis):
    if not analysis["regions"]:
        print("No phase separation detected by the free-energy convex hull.")
        return

    print("Phase separation detected by the free-energy convex hull:")

    for i, region in enumerate(analysis["regions"], start=1):
        print(
            f"  Region {i}: "
            f"non-convex points phi_RT = "
            f"[{region['unstable_min_phi_RT']:.6g}, "
            f"{region['unstable_max_phi_RT']:.6g}], "
            f"binodal endpoints approx. "
            f"[{region['left_binodal_phi_RT']:.6g}, "
            f"{region['right_binodal_phi_RT']:.6g}], "
            f"max delta_f = {region['max_delta_f']:.6g}"
        )


def plot_free_energy_convex_hull(grouped_results):
    branches = build_branches(grouped_results)
    analysis = analyze_phase_separation(grouped_results)
    lowest = analysis["lowest"]

    fig, ax = plt.subplots(figsize=(7, 5))

    for i, branch in enumerate(branches):
        ax.plot(
            branch["phi_RT"],
            branch["f"],
            "o-",
            color="0.75",
            markersize=2.5,
            linewidth=0.9,
            alpha=0.75,
            label="All branches" if i == 0 else None,
        )

    ax.plot(
        lowest["phi_RT"],
        lowest["f"],
        "ko-",
        markersize=3,
        linewidth=1.2,
        label="Lowest free energy",
    )

    ax.plot(
        analysis["hull_phi_RT"],
        analysis["hull_f"],
        "r-",
        linewidth=2.0,
        label="Lower convex hull",
    )

    if np.any(analysis["separated"]):
        ax.scatter(
            lowest["phi_RT"][analysis["separated"]],
            lowest["f"][analysis["separated"]],
            s=28,
            color="tab:orange",
            edgecolor="k",
            linewidth=0.4,
            zorder=4,
            label="Above convex hull",
        )

        ax.fill_between(
            lowest["phi_RT"],
            analysis["f_hull_interp"],
            lowest["f"],
            where=analysis["separated"],
            color="tab:orange",
            alpha=0.18,
            interpolate=True,
        )

    ax.set_xlabel(r"$\phi_{RT}$")
    ax.set_ylabel(r"$\bar{f}/k_{B}T_{0}$")
    ax.set_title("Free energy lower convex hull")
    ax.set_xlim(0, 1)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(Path(__file__).with_name("chemical_free_energy_hull.png"), dpi=300, bbox_inches="tight")
    plt.show()

    print_phase_separation_summary(analysis)
    return analysis

def def_plot(grouped_results):

    branches = build_branches(grouped_results)

    plot_specs = [
        (
            "phi_AR",
            r"$\phi_{AR}$",
            r"$\phi_{RT}$ vs $\phi_{AR}$",
            True,
        ),
        (
            "phi_R",
            r"$\phi_R$",
            r"$\phi_{RT}$ vs $\phi_{R}$",
            True,
        ),
        (
            "phi_BR",
            r"$\phi_{BR}$",
            r"$\phi_{RT}$ vs $\phi_{BR}$",
            True,
        ),
        (
            "f",
            r"$\bar{f}/k_{B}T_{0}$",
            r"$\phi_{RT}$ vs $\bar{f}/k_{B}T_{0}$",
            False,
        ),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    axes = axes.ravel()

    for ax, (y_key, ylabel, title, set_ylim) in zip(axes, plot_specs):

        for i, branch in enumerate(branches):
            ax.plot(
                branch["phi_RT"],
                branch[y_key],
                "o-",
                markersize=3,
                linewidth=1.2,
                label=f"Branch {i + 1}"
            )

        ax.set_xlabel(r"$\phi_{RT}$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(0, 1)

        if set_ylim:
            ax.set_ylim(0, 1)

        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8)

    fig.tight_layout()
    # Uncomment the next line to save the figure in the same folder as this script.
    fig.savefig(Path(__file__).with_name("chemical_branches.png"), dpi=300, bbox_inches="tight")
    plt.show()
    
     
             

if __name__ == "__main__":
    # results = solve_all_phi_RT(para)
    #test
    # AR = solve_eq1_for_fixed_phi_BR(0.8, 1e-8, para)
    # print("AR:", AR)
    # roots2 = solve_eq2(0.8, para)
    # print("BR:", roots2)
    
    start = time.time()
    grouped_results = solve_all_phi_RT(para)
    def_plot(grouped_results)
    plot_free_energy_convex_hull(grouped_results)
    end = time.time()
    print(end - start)
    
    # mu_A_bulk, mu_B_bulk = chemical_potential_bulk(para)
    # sol = solve_one_phi_RT_root(0.6, mu_A_bulk, mu_B_bulk, para)
    # print(sol)
