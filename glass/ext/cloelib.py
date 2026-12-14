"""GLASS module for cloelib interoperability."""

import cloelib
import numpy as np


def matter_cls(cosmo, lmax, shells):
    """Compute the angular matter power spectra of GLASS shells with cloelib.

    Parameters
    ----------
    cosmo
        A cloelib cosmology object.
    lmax
        Maximum angular mode number.
    shells
        List of ``glass.RadialWindow`` objects, for example from
        ``glass.linear_windows()``.

    Returns
    -------
    list of arrays
        Angular power spectra in GLASS order, each from ell = 0 to lmax.

    """
    raise NotImplementedError("matter_cls is not implemented yet")
