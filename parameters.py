import numpy as np

# Grid
Nr = 30
Nz = 180
N = Nr * Nz

r_max = 50.0
z_max = -1000.0

r_nodes = np.linspace(0, 1, Nr) ** 1.8 * r_max
z_nodes = np.linspace(0, 1, Nz) * z_max

# Rock properties
lam = 1.757
c = 837
rho = 2600
alpha = lam / (c * rho)

# Water properties
m_dot = 2.0
c_water = 4200
alpha_conv = 150

# Water inlet temperature
T_inlet = 90.0

# Time step
min_dr = np.min(np.diff(r_nodes))
min_dz = np.min(np.abs(np.diff(z_nodes)))

dt_max = 1 / (
    2 * alpha * (1 / min_dr**2 + 1 / min_dz**2)
)

# Indices
idx_r_wall = 2
idx_r_water = 1
idx_r_near = 3
idx_r_far = 6
idx_z_mid = Nz // 2

r_wall = r_nodes[idx_r_wall]
dr_wall = (r_nodes[idx_r_wall + 1] - r_nodes[idx_r_wall]) / 2

# Simulation time
total_time = 3600 * 24 * 4000