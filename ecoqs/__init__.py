"""Numerical experiments for the EcoScape random-walk and current questions.

* ``network``: the killed EcoScape network, exact voltages and currents.
* ``walkers``: GPU-parallel walker simulation with independent, residual and
  systematic splitting, and torch or affine-hash random numbers.
* ``solvers``: a stencil conjugate-gradient solver for the same network.
"""
