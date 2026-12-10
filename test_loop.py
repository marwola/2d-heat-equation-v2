import time
import numpy as np
import matplotlib.pyplot as plt
import csv
import parameters as p
from numba import njit


@njit
def calculate_step(
    T, T_next, T_water,
    r_nodes, z_nodes,
    Nr, Nz, alpha, dt, n_sub,
    idx_r_wall, idx_r_water,
    r_wall, dr_wall,
    alpha_conv, m_dot, c_water,
    rho, c, T_inlet
):

    T_next[:, :] = T

    for i in range(2, Nr):
        r_i = r_nodes[i]

        dr_left = r_nodes[i] - r_nodes[i - 1]
        r_face_left = (r_nodes[i - 1] + r_nodes[i]) / 2.0

        if i < Nr - 1:
            dr_right = r_nodes[i + 1] - r_nodes[i]
            r_face_right = (r_nodes[i] + r_nodes[i + 1]) / 2.0
            dr_i = (dr_left + dr_right) / 2.0

            coeff_r_right = alpha * (
                r_face_right / (r_i * dr_right * dr_i)
            )
        else:
            dr_i = dr_left / 2.0
            coeff_r_right = 0.0

        if i > 2:
            coeff_r_left = alpha * (
                r_face_left / (r_i * dr_left * dr_i)
            )
        else:
            coeff_r_left = 0.0

        for j in range(1, Nz):

            dz_minus = abs(z_nodes[j] - z_nodes[j - 1])

            if j < Nz - 1:
                dz_plus = abs(z_nodes[j + 1] - z_nodes[j])
                dz_j = (dz_minus + dz_plus) / 2.0

                coeff_z_plus = alpha / (dz_j * dz_plus)
            else:
                dz_j = dz_minus / 2.0
                coeff_z_plus = 0.0

            coeff_z_minus = alpha / (dz_j * dz_minus)

            value = T[j, i]

            if i < Nr - 1:
                value += dt * coeff_r_right * (
                    T[j, i + 1] - T[j, i]
                )

            if i > 2:
                value += dt * coeff_r_left * (
                    T[j, i - 1] - T[j, i]
                )

            if j < Nz - 1:
                value += dt * coeff_z_plus * (
                    T[j + 1, i] - T[j, i]
                )

            value += dt * coeff_z_minus * (
                T[j - 1, i] - T[j, i]
            )

            T_next[j, i] = value

    T_next[:, 0] = 8.0

    T, T_next = T_next, T

    dt_sub = dt / n_sub

    for _ in range(n_sub):

        T_water[-1] = T_inlet
        q_zone = np.zeros(Nz, dtype=np.float64)

        for j in range(Nz - 1, 0, -1):

            t_in = T_water[j]
            t_wall = T[j, idx_r_wall]

            dz_layer = abs(z_nodes[j] - z_nodes[j - 1])

            H = alpha_conv * 2.0 * np.pi * r_wall * dz_layer
            C_water = m_dot * c_water

            t_out = (
                (C_water - H / 2.0) * t_in + H * t_wall
            ) / (C_water + H / 2.0)

            T_water[j - 1] = t_out

            t_water_avg = (t_in + t_out) / 2.0

            q_zone[j] = H * (t_water_avg - t_wall)

        for j in range(1, Nz):

            dz_layer = abs(z_nodes[j] - z_nodes[j - 1])

            V_wall = (
                2.0 * np.pi * r_wall * dr_wall * dz_layer
            )

            T[j, idx_r_wall] += (
                dt_sub * q_zone[j] / (rho * c * V_wall)
            )

        for j in range(Nz):

            T[j, idx_r_water] = T_water[j]
            T[j, 0] = T_water[j]

        T[:, 0] = 8.0

    return T, T_next, T_water


def loop_based_simulation(dtf, total_time):
    start_time = time.perf_counter()
    print("Start loop-based simulation:")

    dt = p.dt_max * dtf
    n_sub = 20

    T = np.tile(
        8.0 - 0.03 * p.z_nodes,
        (p.Nr, 1)
    ).T.copy()

    T[:, 0] = 8.0
    T_water = np.full(p.Nz, 90.0)

    R_grid, Z_grid = np.meshgrid(p.r_nodes, p.z_nodes)
    T_next = T.copy()

    counter = 0.0
    iteration = 0
    history = []

    print(f"alpha = {p.alpha:.6e} m2/s")
    print(f"dt_max = {p.dt_max:.6f} s")
    print(f"dt = {dt:.6f} s")

    calculate_step(
        T, T_next, T_water,
        p.r_nodes, p.z_nodes,
        p.Nr, p.Nz, p.alpha, dt, n_sub,
        p.idx_r_wall, p.idx_r_water,
        p.r_wall, p.dr_wall,
        p.alpha_conv, p.m_dot, p.c_water,
        p.rho, p.c, p.T_inlet
    )

    T = np.tile(
        8.0 - 0.03 * p.z_nodes,
        (p.Nr, 1)
    ).T.copy()

    T[:, 0] = 8.0
    T_next = T.copy()
    T_water = np.full(p.Nz, 90.0)

    # Simulation
    while counter < total_time:

        T, T_next, T_water = calculate_step(
            T, T_next, T_water,
            p.r_nodes, p.z_nodes,
            p.Nr, p.Nz, p.alpha, dt, n_sub,
            p.idx_r_wall, p.idx_r_water,
            p.r_wall, p.dr_wall,
            p.alpha_conv, p.m_dot, p.c_water,
            p.rho, p.c, p.T_inlet
        )

        counter += dt
        dt = min(dt * 1.0005, p.dt_max * 0.2)
        iteration += 1

        days_passed = counter / 86400.0
        percent = 100.0 * counter / total_time

        water_t = T[p.idx_z_mid, p.idx_r_water]
        wall_t = T[p.idx_z_mid, p.idx_r_wall]
        near_t = T[p.idx_z_mid, p.idx_r_near]
        far_t = T[p.idx_z_mid, p.idx_r_far]

        elapsed_time = time.perf_counter() - start_time

        history.append([
            iteration,
            dt,
            days_passed,
            water_t,
            wall_t,
            near_t,
            far_t,
            elapsed_time
        ])

        print(
            f"[{percent:5.1f}%] "
            f"Time: {days_passed:8.3f} days | "
            f"Water: {water_t:7.3f} °C | "
            f"Wall: {wall_t:7.3f} °C | "
            f"Near: {near_t:7.3f} °C | "
            f"Far: {far_t:7.3f} °C"
        )

    with open("Euler_loop_method.csv", "w", newline="") as file:
        writer = csv.writer(file)

        writer.writerow([
            "iteration",
            "dt [s]",
            "time [days]",
            "water_t [C]",
            "wall_t [C]",
            "near_t [C]",
            "far_t [C]",
            "time of simulation"
        ])

        writer.writerows(history)

    end_time = time.perf_counter()
    elapsed_time = end_time - start_time

    print("Simulation completed")
    print(f"Simulation time: {elapsed_time:.4f} s")
    print(f"dt_max = {p.dt_max:.6f} s")
    print(f"dt = {dt:.6f} s")
    print(
        f"Distance between the first two radial nodes: "
        f"{p.r_nodes[1]-p.r_nodes[0]:.3f} m"
    )
    print(
        f"Distance between the last two radial nodes: "
        f"{p.r_nodes[p.Nr-1]-p.r_nodes[p.Nr-2]:.3f} m"
    )
    print(
        f"Distance between the first two axial nodes: "
        f"{p.z_nodes[1]-p.z_nodes[0]:.3f} m"
    )
    print(
        f"Distance between the last two axial nodes: "
        f"{p.z_nodes[p.Nz-1]-p.z_nodes[p.Nz-2]:.3f} m"
    )

    u_2d = T.copy()

    fig, ax = plt.subplots(figsize=(7, 7))

    pcm = ax.pcolormesh(
        R_grid,
        Z_grid,
        u_2d,
        shading="nearest",
        cmap=plt.cm.jet,
        vmin=0,
        vmax=100
    )

    ax.set_xlabel("Radius r [m]")
    ax.set_ylabel("Depth z [m]")
    ax.set_title(
        f"2D temperature distribution after "
        f"{round(total_time / 86400)} days "
        f"(Euler-loop-based method)"
    )

    ax.invert_yaxis()
    ax.grid(True, color="white", linestyle="--", alpha=0.3)

    ax.set_box_aspect(1)
    ax.set_xlim(0, p.r_max)
    ax.set_ylim(p.z_max, 0.0)

    cbar = fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Temperature [°C]")

    fig.savefig(
        "Euler_loop_method.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Plots successfully saved")

    return T, elapsed_time, history


if __name__ == "__main__":
    T, elapsed_time, history = loop_based_simulation(
        dtf=0.1,
        total_time=p.total_time
    )