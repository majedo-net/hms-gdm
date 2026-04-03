import torch
import torchgdm as tg

# we inherit from the 3D base class, to avoid re-implementation of
# the electric-magnetic tensors, which are identical in free space.
class OwnEnvSubstrate3D(tg.env.EnvHomogeneous3D):
    """3D environement with a substrate, quasistatic approx."""

    __name__ = "3D quasistatic substrate"

    def __init__(
        self,
        env_material=1.0,
        subst_material=1.0,
        device: torch.device = None,
    ):
        """class defining a 3D environment with substrate.

        Quasistatic approximation. Normal incidence only. interface at z=0.
        Dipoles above substrate only. Infinite axis along y

        Args:
            env_material (float, optional): Environment material.
            subst_material (float, optional): Environment material.
            device (torch.device, optional): Defaults to "cpu"
        """
        # set substrate material
        if type(subst_material) in (float, int):
            from torchgdm.materials import MatConstant

            self.subst_material = MatConstant(subst_material)
        else:
            self.subst_material = subst_material

        # initialize base class
        super().__init__(env_material=env_material, device=device)

    def __repr__(self, verbose=False):
        """description about simulation environment"""
        out_str = " ------ 3D env. with substrate, infinite axes along XY -------"
        out_str += "\n environment material : {}".format(self.env_material)
        out_str += "\n substrate material   : {}".format(self.subst_material)
        return out_str

    def set_device(self, device):
        # for correct transfer between CPU and CUDA,
        # the device needs to be set for all tensors
        super().set_device(device)
        self.subst_material.set_device(device)

    def get_environment_permittivity_scalar(self, wavelength: float, r_probe: tuple):
        """return environemnt scalar permittivity according to position r_probe"""
        eps_env = self.env_material.get_epsilon(wavelength).squeeze()[0, 0]
        eps_sub = self.subst_material.get_epsilon(wavelength).squeeze()[0, 0]

        # return environment permittivity for z>=0 and substrate for z<0
        return torch.where(r_probe[..., 2] >= 0, eps_env, eps_sub)

    def get_G_Ep(self, r_probe, r_source, wavelength):
        """mirror dipole Green's tensor (E-field of electric line dipole)

        Caution! Only implemented for z>0
        """
        from torchgdm.env.freespace_3d.dyads import G0_Ep

        # for simplicity, we restrict to dipole sources and
        # evaluations to the zone above the substrate
        assert torch.all(r_source[..., 2] >= 0)
        assert torch.all(r_probe[..., 2] >= 0)

        # get scalar substrate and environment permittivities
        eps_subst = self.subst_material.get_epsilon(wavelength).squeeze()[0, 0]
        eps_env = self.env_material.get_epsilon(wavelength).squeeze()[0, 0]
        # mirror dipole damping factor: interface permittivity contrast
        damping_factor = (eps_subst - eps_env) / (eps_subst + eps_env)

        # free space G0
        G0 = G0_Ep(r_probe, r_source, wavelength, eps_env=eps_env)

        # mirror dipole contribution
        r_source_mirror = r_source.clone()
        r_source_mirror[..., 2] = -1 * r_source_mirror[..., 2]
        G0_mirror = G0_Ep(
            r_probe, r_source_mirror, wavelength, eps_env=eps_subst
        )

        G0_mirror = -1 * damping_factor * G0_mirror
        # mirror dipole z component keeps sign
        G0_mirror[..., 2, 2] = -1 * G0_mirror[..., 2, 2]

        # superposition
        G_tot = G0 + G0_mirror

        return G_tot

    def get_G_Hm(self, r_probe, r_source, wavelength):
        """mirror dipole Green's tensor (H-field of magnetic line dipole)

        Caution! Only implemented for z>0
        """
        eps_env = self.env_material.get_epsilon(wavelength).squeeze()[0, 0]
        return eps_env * self.get_G_Ep(r_probe, r_source, wavelength)