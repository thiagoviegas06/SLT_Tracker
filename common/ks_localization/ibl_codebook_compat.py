"""Register `monopole_id` so the IBL global codebook can be evaluated honestly.

WHY AN ALIAS AND NOT A SUBSTITUTION. The IBL codebook and its spatial dictionary
`rawlat512sf0p5_mid_M8` were fitted with kernel `monopole_id`, which our repo's
`fit_lattice.KERNELS` does not define. The obvious workaround -- pass `--kernel monopole`
and wave at the difference -- is both blocked and unnecessary:

  * blocked, because `run_ksfrozen_multipole.check_dictionary` compares the dictionary
    summary's kernel against `--kernel` and exits if they differ. That guard is right: it
    is what stops the spatial atoms being misinterpreted.

  * unnecessary, because for THIS dictionary the two kernels are the same function.

        theirs   g_c = z    / sqrt(||d_c - mu_xy||^2 + z^2)            (sltnn/decoder.py)
        ours     g_c = s    / sqrt(||d_c - mu_xy||^2 + mu_z^2 + s^2)   (_k_monopole)

    Their dictionary stores `mu_site[:, 2] == 0` for all 512 sites and carries the falloff
    in a per-site `site_sigma`, which `dictionary.load_dictionary` feeds in as `s` through
    its `learned` branch. With mu_z = 0 and s = z the two expressions are identical term
    for term, before normalisation. Verified numerically on the real dictionary over 512
    sites x 40 contacts: max |ours - theirs| = 0.000e+00.

    The equivalence is a property of THIS dictionary, not of the two kernels in general.
    Against a dictionary with nonzero mu_z -- ours, for instance -- they differ, because
    ours then depends on mu_z and s only through sqrt(mu_z^2 + s^2) while theirs has no
    mu_z at all. So this alias must never be used to evaluate the IBL codebook against an
    AL032 dictionary; that combination needs the real caveat.

Importing this module mutates `fit_lattice.KERNELS` in place, which is the same dict object
`unified` and `dictionary` hold by reference, so the registration is visible to the Config
validator at unified.py:119 and to the footprint builders. It is additive -- no existing
key changes -- and a no-op if a real `monopole_id` ever appears upstream.
"""
from __future__ import annotations

import sys

import ks_neighborhood as KN

if KN.SLT_REPO not in sys.path:
    sys.path.insert(0, KN.SLT_REPO)

from spiketensor import fit_lattice as _FL  # noqa: E402


def register(verbose: bool = True) -> bool:
    """Add `monopole_id` to KERNELS as an alias of `monopole`. True if newly added."""
    if "monopole_id" in _FL.KERNELS:
        return False
    _FL.KERNELS["monopole_id"] = _FL.KERNELS["monopole"]
    if verbose:
        print("compat: registered kernel 'monopole_id' as an alias of 'monopole' "
              "(exact for dictionaries with mu_z == 0; see ibl_codebook_compat.py)",
              flush=True)
    return True


register()
