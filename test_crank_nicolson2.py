import csv
import time
import matplotlib.pyplot as plt
import numpy as np
import parameters as p
import scipy.sparse as sp


def cn_simulation(total_time):
  start_time = time.perf_counter()

  day = 24 * 3600

  dt_val = [
      (p.dt_max * 0.1, 10 * day),
      (p.dt_max * 2, 60 * day),
      (p.dt_max * 5, total_time),
  ]

  T = np.repeat(8.0 - 0.03 * p.z_nodes, p.Nr)
  T_water = np.full(p.Nz, p.T_inlet)

  x = np.arange(p.Nr)

  T[x] = 8.0

  for j in range(p.Nz):
    T[j * p.Nr] = T_water[j]
    T[j * p.Nr + 1] = T_water[j]

  A = sp.lil_matrix((p.N, p.N))
  B = sp.lil_matrix((p.N, p.N))

  for j in range(p.Nz):
    for i in range(p.Nr):
      k = j * p.Nr + i

      if i < 2 or j == 0:
        B[k, k] = 0.0
        continue

      r_i = p.r_nodes[i]

      dr_left = p.r_nodes[i] - p.r_nodes[i - 1]
      r_face_left = (p.r_nodes[i - 1] + p.r_nodes[i]) / 2.0

      if i < p.Nr - 1:
        dr_right = p.r_nodes[i + 1] - p.r_nodes[i]
        r_face_right = (p.r_nodes[i] + p.r_nodes[i + 1]) / 2.0
        dr_i = (dr_left + dr_right) / 2.0
        coeff_r_right = 0.5 * p.alpha * (
            r_face_right / (r_i * dr_right * dr_i)
        )
      else:
        dr_i = dr_left / 2.0
        coeff_r_right = 0.0

      coeff_r_left = 0.5 * p.alpha * (
          r_face_left / (r_i * dr_left * dr_i)
      )

      dz_minus = abs(p.z_nodes[j] - p.z_nodes[j - 1])

      if j < p.Nz - 1:
        dz_plus = abs(p.z_nodes[j + 1] - p.z_nodes[j])
        dz_j = (dz_minus + dz_plus) / 2.0
        coeff_z_plus = 0.5 * p.alpha / (dz_j * dz_plus)
      else:
        dz_j = dz_minus / 2.0
        coeff_z_plus = 0.0

      coeff_z_minus = 0.5 * p.alpha / (dz_j * dz_minus)

      A[k, k] = (
          -coeff_r_left
          - coeff_r_right
          - coeff_z_minus
          - coeff_z_plus
      )

      A[k, j * p.Nr + (i - 1)] = coeff_r_left

      if i < p.Nr - 1:
        A[k, j * p.Nr + (i + 1)] = coeff_r_right

      A[k, (j - 1) * p.Nr + i] = coeff_z_minus

      if j < p.Nz - 1:
        A[k, (j + 1) * p.Nr + i] = coeff_z_plus

      B[k, k] = (
          coeff_r_left
          + coeff_r_right
          + coeff_z_minus
          + coeff_z_plus
      )

      B[k, j * p.Nr + (i - 1)] = -coeff_r_left

      if i < p.Nr - 1:
        B[k, j * p.Nr + (i + 1)] = -coeff_r_right

      B[k, (j - 1) * p.Nr + i] = -coeff_z_minus

      if j < p.Nz - 1:
        B[k, (j + 1) * p.Nr + i] = -coeff_z_plus

  A = A.tocsr()
  B = B.tocsr()

  R_grid, Z_grid = np.meshgrid(p.r_nodes, p.z_nodes)

  counter = 0.0
  iteration = 0
  history = []
  dt_index = 0
  dt, end_period = dt_val[dt_index]
  solver = None

  while counter < total_time:

    if counter >= end_period and dt_index < len(dt_val) - 1:
      dt_index += 1
      dt, end_period = dt_val[dt_index]
      solver = None

    if solver is None:
      B_cn = sp.eye(p.N, format="csc") + dt * B
      solver = sp.linalg.factorized(B_cn)

    b = T + dt * A.dot(T)
    b[x] = 8.0

    for j in range(p.Nz):
      b[j * p.Nr] = T_water[j]
      b[j * p.Nr + 1] = T_water[j]

    T = solver(b)

    n_sub = 20
    dt_sub = dt / n_sub

    for sub in range(n_sub):
      T_water[-1] = p.T_inlet
      q_zone = np.zeros(p.Nz)

      for j in range(p.Nz - 1, 0, -1):
        t_in = T_water[j]
        t_wall = T[j * p.Nr + 2]

        dz_layer = abs(p.z_nodes[j] - p.z_nodes[j - 1])
        F_layer = 2.0 * np.pi * p.r_wall * dz_layer
        H = p.alpha_conv * F_layer
        C_water = p.m_dot * p.c_water

        t_out = (
            (C_water - H / 2.0) * t_in + H * t_wall
        ) / (
            C_water + H / 2.0
        )

        T_water[j - 1] = t_out

        t_water_avg = (t_in + t_out) / 2.0
        q_zone[j] = H * (t_water_avg - t_wall)

      for j in range(1, p.Nz):
        dz_layer = abs(p.z_nodes[j] - p.z_nodes[j - 1])
        V_wall = 2.0 * np.pi * p.r_wall * p.dr_wall * dz_layer
        k = j * p.Nr + 2
        T[k] += dt_sub * q_zone[j] / (p.rho * p.c * V_wall)

    T[x] = 8.0

    for j in range(p.Nz):
      T[j * p.Nr] = T_water[j]
      T[j * p.Nr + 1] = T_water[j]

    counter += dt
    iteration += 1

    u_2d = T.reshape((p.Nz, p.Nr))
    days_passed = counter / day
    percent = counter / total_time * 100.0
    elapsed_time = time.perf_counter() - start_time

    water_t = u_2d[p.idx_z_mid, p.idx_r_water]
    wall_t = u_2d[p.idx_z_mid, p.idx_r_wall]
    near_t = u_2d[p.idx_z_mid, p.idx_r_near]
    far_t = u_2d[p.idx_z_mid, p.idx_r_far]

    history.append([
        iteration,
        dt,
        days_passed,
        water_t,
        wall_t,
        near_t,
        far_t,
        elapsed_time,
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

  with open("cn_adaptive_step.csv", "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow([
        "iteration",
        "dt [s]",
        "time [days]",
        "water_t [C]",
        "wall_t [C]",
        "near_t [C]",
        "far_t [C]",
        "time of simulation",
    ])
    writer.writerows(history)

  elapsed_time = time.perf_counter() - start_time

  print("Simulation completed")
  print(f"Simulation time: {elapsed_time:.4f} s")
  print(f"dt_max = {p.dt_max:.6f} s")
  print(f"dt = {dt:.6f} s")
  print(
      "Distance between the first two radial nodes:"
      f" {p.r_nodes[1] - p.r_nodes[0]:.3f} m"
  )
  print(
      "Distance between the last two radial nodes:"
      f" {p.r_nodes[-1] - p.r_nodes[-2]:.3f} m"
  )
  print(
      "Distance between the first two axial nodes:"
      f" {p.z_nodes[1] - p.z_nodes[0]:.3f} m"
  )
  print(
      "Distance between the last two axial nodes:"
      f" {p.z_nodes[-1] - p.z_nodes[-2]:.3f} m"
  )

  u_2d = T.reshape((p.Nz, p.Nr))

  fig, ax = plt.subplots(figsize=(7, 7))

  pcm = ax.pcolormesh(
      R_grid,
      Z_grid,
      u_2d,
      shading="nearest",
      cmap=plt.cm.jet,
      vmin=0,
      vmax=100,
  )

  ax.set_xlabel("Radius r [m]")
  ax.set_ylabel("Depth z [m]")
  ax.set_title(
      f"2D temperature distribution after {round(total_time / day)} days"
      " (Crank-Nicolson method2)"
  )
  ax.invert_yaxis()
  ax.grid(True, color="white", linestyle="--", alpha=0.3)
  ax.set_box_aspect(1)
  ax.set_xlim(0, p.r_max)
  ax.set_ylim(p.z_max, 0.0)

  cbar = fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.04)
  cbar.set_label("Temperature [°C]")

  fig.savefig("Crank_Nicolson_method2.png", dpi=300, bbox_inches="tight")
  plt.close(fig)

  return T, elapsed_time, history


if __name__ == "__main__":
  T, elapsed_time, history = cn_simulation(p.total_time)