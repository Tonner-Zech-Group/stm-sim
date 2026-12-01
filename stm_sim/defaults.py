"""Default parameters for STM simulation.

Atom / bond colours used to live here, but the overlay is now delegated
to the AtomsPlotter package — which owns its own colour dictionary.
"""

# Default STM parameters (dynaSTM style: constant-current topograph, afmhot)
DEFAULT_MODE = "constant_current"  # imaging mode
DEFAULT_HEIGHT = 20.0       # constant-height scan height / search ceiling [Angstrom]
DEFAULT_RADIUS = 1.4        # STM tip radius [Angstrom], Tersoff-Hamann; 0 = point tip
DEFAULT_TIP_ORBITAL = "s"   # Chen tip orbital: "s" | "pz" | "dz2"
DEFAULT_ZOOM = 1            # interpolation zoom factor
DEFAULT_COLORMAP = "afmhot"
DEFAULT_REPEAT = (1, 1)     # unit cell repetition (cell[1]/rows, cell[0]/cols)
DEFAULT_DPI = 300           # output image resolution
