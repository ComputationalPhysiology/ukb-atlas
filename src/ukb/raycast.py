"""Ray casts and nearest points on triangle surfaces.

For the clipped BiV hexahedral mesh (:func:`ukb.hexmesh.build_clipped_biv`): core's BiV layout
(:func:`cardiac_geometries_core.structured.biv_surface_blocks`) takes the RV surfaces as ray
casts, ``(origins, directions) -> lam``, the first crossing at or past the origin. The RV walls
are thin and the RV epicardium wraps around the LV, so a ray can cross a surface again far away:
the nearest crossing is the one the layout means.

Needs pyvista (and so vtk), imported when a function is called.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pyvista as pv

#: Distance (mm) searched behind a ray's origin, so that a ray from (near) the surface finds it
BEHIND = 10.0
#: Distance (mm) searched ahead of a ray's origin
REACH = 150.0
#: A crossing this far (mm) behind the origin still counts as at the origin
AHEAD_TOL = 0.05
#: A ray that misses, from within this distance (mm) of the surface, grazes it: it gets the
#: projection of the nearest surface point onto the ray
GRAZE = 1.0


def ray_surface(
    surf: pv.PolyData, graze: float = GRAZE
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """Ray casts on ``surf``: ``(origins (..., 3), directions (..., 3)) -> lam (...)``.

    ``lam`` is in units of the direction's length: the point is ``origin + lam * direction``.
    For each ray, on the segment from :data:`BEHIND` before the origin to :data:`REACH` past it:
    the nearest crossing at or past the origin (within :data:`AHEAD_TOL`), else the nearest
    crossing behind it, else, for a ray grazing the surface (its nearest point within
    ``graze``, by default :data:`GRAZE`), the projection of that point onto the ray, else NaN.
    """
    import vtk

    points = np.asarray(surf.points, dtype=float)
    triangles = np.asarray(surf.regular_faces)
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(surf)
    locator.BuildLocator()

    def ray(origins: np.ndarray, directions: np.ndarray) -> np.ndarray:
        shape = np.shape(origins)[:-1]
        o = np.asarray(origins, dtype=float).reshape(-1, 3)
        d = np.asarray(directions, dtype=float).reshape(-1, 3)
        out = np.full(len(o), np.nan)
        hits, cells = vtk.vtkPoints(), vtk.vtkIdList()
        for k in range(len(o)):
            length = np.linalg.norm(d[k])
            unit = d[k] / length
            locator.IntersectWithLine(o[k] - BEHIND * unit, o[k] + REACH * unit, 0.0, hits, cells)
            if cells.GetNumberOfIds():
                # the locator's hit points are single precision: intersect the hit triangles'
                # planes in double, so that equal rays give equal points
                ids = np.array([cells.GetId(m) for m in range(cells.GetNumberOfIds())])
                v = points[triangles[ids]]
                normals = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
                lam = ((v[:, 0] - o[k]) * normals).sum(-1) / (normals @ d[k])
                ahead = lam[lam >= -AHEAD_TOL / length]
                out[k] = ahead.min() if len(ahead) else lam.max()
            else:
                _, closest = surf.find_closest_cell(o[k][None], return_closest_point=True)
                if np.linalg.norm(closest[0] - o[k]) < graze:
                    out[k] = (closest[0] - o[k]) @ d[k] / length**2
        return out.reshape(shape)

    return ray


def nearest_point(surf: pv.PolyData) -> Callable[[np.ndarray], np.ndarray]:
    """The nearest points on ``surf``: ``points (..., 3) -> points (..., 3)``."""

    def nearest(points: np.ndarray) -> np.ndarray:
        p = np.asarray(points, dtype=float)
        _, closest = surf.find_closest_cell(p.reshape(-1, 3), return_closest_point=True)
        return np.asarray(closest, dtype=float).reshape(p.shape)

    return nearest
