# author: Konstantinia Didoglou <konstantinadido@gmail.com>
# license: MIT
"""GLASS module for cloelib interoperability."""


from cloelib.summary_statistics.angular_two_point import AngularTwoPoint
import numpy as np
import jax.numpy as jnp


#CLASS FOR A MATTER TRACER
class MatterTracer:
    def __init__(self, perturbations, z, windows):
        self.perturbations = perturbations
        self.z = jnp.asarray(z)
        self.windows = jnp.asarray(windows)

        self.n_z_bins = len(windows)
        self.prefact_toggle = 0
        
    def get_window(self, z):
        nz = jnp.stack([
            jnp.interp(z, self.z, window, left=0.0, right=0.0)
            for window in self.windows
        ])
        nz = nz / jnp.trapezoid(nz, z, axis=1)[:, None]
        c = 299792.458  # speed of light in km/s
        return nz * self.perturbations.background.hubble_parameter(z) / c




def matter_cls(cosmo, lmax, shells):
  #Compute the angular matter power spectra of GLASS shells with cloelib.
  
  n = len(shells)
  if len(shells) == 0:
        raise ValueError("At least one shell is required.")
  
  # Common redshift grid from all shells
  z = np.unique(np.concatenate([np.asarray(shell.za) for shell in shells]))
  
  # Interpolate each shell window onto the common grid
  windows = [
        np.interp(z, shell.za, shell.wa, left=0.0, right=0.0)
        for shell in shells
    ]
  
  #one tracer containing all shells
  tracer = MatterTracer(
        perturbations=cosmo,
        z = z[z > 0],
        windows=windows
    )
  
  angular= AngularTwoPoint(tracer1=tracer, tracer2=tracer)
  ells = jnp.arange(lmax + 1)
  cls_tensor = angular.get_Cl_tensor(
        ells=ells,
        nl=None,
        ks=cosmo.k
    )

  cls = np.array(cls_tensor)  # JAX -> NumPy
  cls[0] = 0.0                # no monopole, as in glass.ext.camb


  # Return spectra in GLASS ordering
  return [
        cls[:, i-1, j-1]
        for i in range(1, n+1)
        for j in range(i, 0, -1)
    ]
