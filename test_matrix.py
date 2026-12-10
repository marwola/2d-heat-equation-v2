import time
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
import csv
import parameters as p


def matrix_based_simulation(total_time):
    start_time = time.perf_counter()
    print("Start matrix-based simulation:")

    T = np.repeat(
        8.0 - 0.03 * p.z_nodes, p.Nr
    ).reshape(p.Nz, p.Nr).T.flatten()
    
    dt = p.dt_max * 0.1 
    n_sub = 20

    T_water = np.full(p.Nz, 90.0)

    A = sp.lil_matrix((p.N, p.N), dtype=float)

    for i in range(p.Nr):
        for j in range(p.Nz):
            k = i * p.Nz + j

            if i < 2:
                A[k, k] = 0.0
                continue

            if j == 0:
                A[k, k] = 0.0
                T[k] = 8.0
                continue

            r_i = p.r_nodes[i]

            dr_left = p.r_nodes[i] - p.r_nodes[i - 1]
            r_face_left = (p.r_nodes[i - 1] + p.r_nodes[i]) / 2.0

            if i < p.Nr - 1:
                dr_right = p.r_nodes[i + 1] - p.r_nodes[i]
                r_face_right = (p.r_nodes[i] + p.r_nodes[i + 1]) / 2.0
                dr_i = (dr_left + dr_right) / 2.0

                coeff_r_right = p.alpha * (
                    r_face_right / (r_i * dr_right * dr_i)
                )
                A[k, (i + 1) * p.Nz + j] = coeff_r_right
            else:
                dr_i = dr_left / 2.0
                coeff_r_right = 0.0

            if i > 2:
                coeff_r_left = p.alpha * (
                    r_face_left / (r_i * dr_left * dr_i)
                )
                A[k, (i - 1) * p.Nz + j] = coeff_r_left
            else:
                coeff_r_left = 0.0

            dz_minus = abs(p.z_nodes[j] - p.z_nodes[j - 1])

            if j < p.Nz - 1:
                dz_plus = abs(p.z_nodes[j + 1] - p.z_nodes[j])
                dz_j = (dz_minus + dz_plus) / 2.0

                coeff_z_plus = p.alpha / (dz_j * dz_plus)
                A[k, i * p.Nz + j + 1] = coeff_z_plus
            else:
                dz_j = dz_minus / 2.0
                coeff_z_plus = 0.0

            coeff_z_minus = p.alpha / (dz_j * dz_minus)
            A[k, i * p.Nz + j - 1] = coeff_z_minus

            A[k, k] = (
                -coeff_r_left
                - coeff_r_right
                - coeff_z_minus
                - coeff_z_plus
            )

    A = A.tocsr()

    R_grid, Z_grid = np.meshgrid(
        p.r_nodes,
        p.z_nodes,
        indexing="ij"
    )

    counter = 0.0
    iteration = 0
    history = []

    print(f"alpha = {p.alpha:.6e} m2/s")
    print(f"dt_max = {p.dt_max:.6f} s")
    print(f"dt = {dt:.6f} s")

    while counter < total_time:
        T = T + dt * A.dot(T)
        T.reshape(p.Nr, p.Nz)[0, :] = 8.0

        dt_sub = dt / n_sub

        for _ in range(n_sub):
            T_water[-1] = p.T_inlet
            q_zone = np.zeros(p.Nz, dtype=float)

            for j in range(p.Nz - 1, 0, -1):
                t_in = T_water[j]
                t_wall = T[p.idx_r_wall * p.Nz + j]

                dz_layer = abs(p.z_nodes[j] - p.z_nodes[j - 1])
                H = p.alpha_conv * 2.0 * np.pi * p.r_wall * dz_layer
                C_water = p.m_dot * p.c_water

                t_out = (
                    (C_water - H / 2.0) * t_in + H * t_wall
                ) / (C_water + H / 2.0)

                T_water[j - 1] = t_out

                t_water_avg = (t_in + t_out) / 2.0
                q_zone[j] = H * (t_water_avg - t_wall)

            for j in range(1, p.Nz):
                dz_layer = abs(p.z_nodes[j] - p.z_nodes[j - 1])
                V_wall = 2.0 * np.pi * p.r_wall * p.dr_wall * dz_layer

                k = p.idx_r_wall * p.Nz + j

                T[k] += dt_sub * q_zone[j] / (p.rho * p.c * V_wall)

            for j in range(p.Nz):
                T[p.idx_r_water * p.Nz + j] = T_water[j]
                T[j] = T_water[j]

            T.reshape(p.Nr, p.Nz)[0, :] = 8.0

        counter += dt

        dt = min(dt * 1.0005, p.dt_max * 0.2)
        iteration += 1

        u_2d = T.reshape(p.Nr, p.Nz)

        days_passed = counter / 86400.0
        percent = 100.0 * counter / total_time

        water_t = u_2d[p.idx_r_water, p.idx_z_mid]
        wall_t = u_2d[p.idx_r_wall, p.idx_z_mid]
        near_t = u_2d[p.idx_r_near, p.idx_z_mid]
        far_t = u_2d[p.idx_r_far, p.idx_z_mid]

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

        if iteration % 1 == 0 or counter >= total_time:
            print(
                f"[{percent:5.1f}%] "
                f"Time: {days_passed:8.3f} days | "
                f"Water: {water_t:7.3f} °C | "
                f"Wall: {wall_t:7.3f} °C | "
                f"Near: {near_t:7.3f} °C | "
                f"Far: {far_t:7.3f} °C"
            )

    with open("Euler_matrix_method.csv", "w", newline="") as file:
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

    elapsed_time2 = time.perf_counter() - start_time

    print(f"Simulation time: {elapsed_time2:.4f} s")
    print(f"dt_max = {p.dt_max:.6f} s")
    print(f"dt = {dt:.6f} s")
    print(f"Distance between wellbore axis and wall: {p.r_wall:.6f} m")

    u_2d = T.reshape(p.Nr, p.Nz).T

    fig, ax = plt.subplots(figsize=(7, 7))

    pcm = ax.pcolormesh(
        R_grid.T,
        Z_grid.T,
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
        f"(Euler-matrix-based method)"
    )
    

    ax.invert_yaxis()
    ax.grid(True, color="white", linestyle="--", alpha=0.3)
    ax.set_box_aspect(1)
    ax.set_xlim(0, p.r_max)
    ax.set_ylim(p.z_max, 0.0)

    cbar = fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Temperature [°C]")

    fig.savefig(
        "Euler_matrix_method.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    return T, elapsed_time2, history


if __name__ == "__main__":
    T, elapsed_time, history = matrix_based_simulation(p.total_time)

