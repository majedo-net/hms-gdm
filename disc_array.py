import matplotlib.pyplot as plt
import torch

import torchgdm as tg
tg.use_cuda(True)

# - vacuum environment
env = tg.env.freespace_3d.EnvHomogeneous3D(env_material=1.0)

# - illumination
wavelengths = torch.linspace(400.0, 550.0, 101)
e_inc_list = [tg.env.freespace_3d.PlaneWave(e0p=1.0, e0s=0.0, inc_angle=0)]

# - full structure: volume discretization
step = 35.0  # nm
r = 126 / step  # units of step
h = 105 / step

material = tg.materials.MatDatabase("TiO2")
struct_mesh = tg.struct3d.StructDiscretizedHexagonal3D(
    tg.struct3d.disc(r, h), step, material
)

# extract polarizability model
#struct_dp = struct_mesh.convert_to_effective_polarizability_pair(
    #wavelengths=wavelengths, environment=env
#)

# construct disc-array simulation
# -------------------------------
# - grid config
period = 310
N_period = 15

# - generate grid positions
list_pos = []
for x in range(-N_period // 2, N_period // 2 + 1):
    for y in range(-N_period // 2, N_period // 2 + 1):
        pos = [period * x, period * y, 0]
        list_pos.append(pos)

# - construct metasurface
meta_surface = struct_mesh.copy(list_pos)
# - setup disc-array simulation
sim_grid = tg.simulation.Simulation(
        structures=[meta_surface],
        environment=env,
        illumination_fields=e_inc_list,
        wavelengths=wavelengths,
)

# - run sim
sim_grid.run()
cs_grid = sim_grid.get_spectra_scs()

# plot
# ----

plt.figure(figsize=(4, 3))
plt.plot(
    tg.to_np(cs_grid["wavelengths"]),
    tg.to_np(cs_grid["scs"]),
)

plt.xlabel("wavelength (nm)", fontsize=12)
plt.ylabel("Scattering cross-section", fontsize=12)
plt.savefig("disc_array_scs.png", dpi=300)

scs_mp_grid = sim_grid.get_spectra_multipole_scs()
plt.figure(figsize=(4, 3))
plt.plot(
    tg.to_np(wavelengths),
    tg.to_np(scs_mp_grid["scs_ed"])
    + tg.to_np(scs_mp_grid["scs_md"])
    + tg.to_np(scs_mp_grid["scs_eq"])
    + tg.to_np(scs_mp_grid["scs_mq"]),
    label="mp-sum",
    dashes=[2, 2],
)
plt.plot(tg.to_np(wavelengths), tg.to_np(scs_mp_grid["scs_ed"]), label="ED")
plt.plot(tg.to_np(wavelengths), tg.to_np(scs_mp_grid["scs_md"]), label="MD")
plt.plot(tg.to_np(wavelengths), tg.to_np(scs_mp_grid["scs_eq"]), label="EQ")
plt.plot(tg.to_np(wavelengths), tg.to_np(scs_mp_grid["scs_mq"]), label="MQ")

plt.legend(ncol=3, loc=1)
plt.xlabel("wavelength (nm)")
plt.ylabel("scattering cross-section (nm^2)")
plt.savefig("disc_array_scs_mp.png", dpi=300)