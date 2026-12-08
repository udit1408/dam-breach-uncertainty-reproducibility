"""DamAstra EM: our own implementation of the HEC-RAS 2D SWE-EM scheme (staggered, theta-implicit, subgrid tables).
Reference: HEC-RAS Hydraulic Reference Manual v6.6, 2D theory chapter (see docs/HEC_SWE_EM_MATH_NOTES.md)."""
from .mesh import PolyMesh, grid_mesh_with_terrain, row_interp, row_inverse
from .solver_ref import EMSolverRef
