"""Default parameters and color dictionaries for STM simulation."""

# Element colours for atom overlay plots (RGB 0-1)
ELEMENT_COLORS: dict[str, tuple[float, float, float]] = {
    "H":  (1.00, 1.00, 1.00),
    "C":  (0.35, 0.35, 0.35),
    "N":  (0.00, 0.00, 1.00),
    "O":  (1.00, 0.00, 0.00),
    "F":  (0.00, 1.00, 0.00),
    "P":  (1.00, 0.50, 0.00),
    "S":  (1.00, 1.00, 0.00),
    "Cl": (0.50, 1.00, 0.00),
    "Br": (0.39, 0.15, 0.03),
    "I":  (1.00, 0.00, 1.00),
    "Si": (0.02, 0.38, 0.67),
    "Ge": (0.05, 0.45, 0.45),
    "Ga": (0.33, 0.71, 0.09),
    "In": (0.00, 0.00, 0.00),
    "As": (0.75, 0.54, 0.00),
    "Sb": (0.74, 0.46, 0.17),
    "Bi": (0.82, 0.71, 0.55),
    "Ti": (0.25, 0.75, 0.75),
}

# Fallback colour for elements not in the dictionary
DEFAULT_ELEMENT_COLOR = (0.5, 0.5, 0.5)

# Default STM parameters
DEFAULT_RHO = 1e-4          # constant-current density threshold [a.u.]
DEFAULT_HEIGHT = 20.0       # constant-height scan height [Angstrom]
DEFAULT_SIGMA = 3.0         # Gaussian smoothing sigma [grid points]
DEFAULT_ZOOM = 2            # interpolation zoom factor
DEFAULT_COLORMAP = "Greys_r"
DEFAULT_REPEAT = (1, 1)     # unit cell repetition (cell[1]/rows, cell[0]/cols)
DEFAULT_DPI = 300           # output image resolution
