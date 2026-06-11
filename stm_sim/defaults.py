"""Default parameters for STM simulation.

Atom / bond colours used to live here, but the overlay is now delegated
to the AtomsPlotter package — which owns its own colour dictionary.
"""

# Default STM parameters
DEFAULT_MODE = "constant_height"  # imaging mode
DEFAULT_RHO = 1e-4          # constant-current density threshold [a.u.]
DEFAULT_HEIGHT = 20.0       # constant-height scan height [Angstrom]
DEFAULT_RADIUS = 0.7        # STM tip sphere convolution radius [Angstrom]
DEFAULT_ZOOM = 1            # interpolation zoom factor
DEFAULT_COLORMAP = "Greys_r"
DEFAULT_REPEAT = (1, 1)     # unit cell repetition (cell[1]/rows, cell[0]/cols)
DEFAULT_DPI = 300           # output image resolution
