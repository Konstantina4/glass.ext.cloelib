# author: Konstantinia Didoglou <konstantinadido@gmail.com>
# license: MIT
"""GLASS module for cloelib interoperability."""

import warnings
import cloelib
from cloelib.summary_statistics.angular_two_point import AngularTwoPoint
import numpy as np
import jax.numpy as jnp

#don't know whether to add it (it was in the glass.ext.camb)
def cloelib_tophat_weight(z): #??
    '''Weight function for tophat window functions and cloelib.

    This weight function linearly ramps up the redshift at low values,
    from :math:`w(z = 0) = 0` to :math:`w(z = 0.1) = 1`.

    '''
    return np.clip(z/0.1, None, 1.)

#CLASS FOR A MATTER TRACER
class MatterTracer:
    def __init__(self, perturbations, z, windows):
        self.perturbations = perturbations
        self.z = jnp.asarray(z)
        self.windows = jnp.asarray(windows)

        self.n_z_bins = len(windows)
        self.prefact_toggle = 0

    def get_window(self, z):
        return jnp.stack([
            jnp.interp(z, self.z, window, left=0.0, right=0.0)
            for window in self.windows
        ])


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
        z=z,
        windows=windows
    )
  
  angular= AngularTwoPoint(tracer1=tracer, tracer2=tracer)
  ells = jnp.arange(lmax + 1)
  cls_tensor = angular.get_Cl_tensor(
        ells=ells,
        nl=None,
        ks=cosmo.k
    )
  
  # Return spectra in GLASS ordering
  return [
        cls_tensor[:, i-1, j-1]
        for i in range(1, n+1)
        for j in range(i, 0, -1)
    ]
