import matplotlib.pyplot as plt
import torch

import torchgdm as tg
tg.use_cuda(True)

from SubstrateEnv import OwnEnvSubstrate3D

# %%
# structure setup
# ---------------
# setup the single scatterer

# - vacuum environment
#env = tg.env.freespace_3d.EnvHomogeneous3D(env_material=1.0)
env = OwnEnvSubstrate3D(env_material=1.0, subst_material=2.25)

# - illumination
wavelengths = torch.linspace(400.0, 550.0, 101)
e_inc_list = [tg.env.freespace_3d.PlaneWave(e0p=1.0, e0s=0.0, inc_angle=0)]

# - full structure: volume discretization
step = 15.0  # nm
r = 126 // step  # units of step
h = 105 // step

material = tg.materials.MatDatabase("TiO2")
struct_mesh = tg.struct3d.StructDiscretizedHexagonal3D(
    tg.struct3d.disc(r, h), step, material
)

# - full discretization
sim = tg.simulation.Simulation(
    structures=[struct_mesh],
    environment=env,
    illumination_fields=e_inc_list,
    wavelengths=wavelengths,
)

# - effective dipole model
struct_dp_test = struct_mesh.convert_to_effective_polarizability_pair(
    wavelengths=wavelengths, environment=env
)
sim_dp = tg.simulation.Simulation(
    structures=[struct_dp_test],
    environment=env,
    illumination_fields=e_inc_list,
    wavelengths=wavelengths,
)
sim.run()
sim_dp.run()

cs = sim.get_spectra_scs()
cs_dp = sim_dp.get_spectra_scs()

# - plot comparison
plt.figure(figsize=(10, 4))
sim.plot_structure(projection="xz")
plt.savefig("single_disc_structure.png", dpi=300)

plt.figure(figsize=(10, 4))
plt.plot(
    tg.to_np(cs["wavelengths"]),
    tg.to_np(cs["scs"]) * 1e-5,
    label="full discretization",
)
plt.plot(
    tg.to_np(cs_dp["wavelengths"]),
    tg.to_np(cs_dp["scs"]) * 1e-5,
    label="effective polarizabilities",
)
plt.legend()
plt.xlabel("wavelength [nm]")
plt.ylabel(r"scattering cross section ($\times 10^5$ nm$^2$)")
plt.savefig("single_disc_comparison.png", dpi=300)

scs_mp = sim.get_spectra_multipole_scs() 
plt.figure(figsize=(10, 4))
plt.plot(
    tg.to_np(wavelengths),
    tg.to_np(scs_mp["scs_ed"])
    + tg.to_np(scs_mp["scs_md"])
    + tg.to_np(scs_mp["scs_eq"])
    + tg.to_np(scs_mp["scs_mq"]),
    label="mp-sum",
    dashes=[2, 2],
)
plt.plot(tg.to_np(wavelengths), tg.to_np(scs_mp["scs_ed"]), label="ED")
plt.plot(tg.to_np(wavelengths), tg.to_np(scs_mp["scs_md"]), label="MD")
plt.plot(tg.to_np(wavelengths), tg.to_np(scs_mp["scs_eq"]), label="EQ")
plt.plot(tg.to_np(wavelengths), tg.to_np(scs_mp["scs_mq"]), label="MQ")

plt.legend(ncol=3, loc=1)
plt.xlabel("wavelength (nm)")
plt.ylabel("scattering cross-section (nm^2)")
plt.savefig("single_disc_multipole.png", dpi=300)