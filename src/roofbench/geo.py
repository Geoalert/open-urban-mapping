"""Ground sample distance of a raster grid, in metres."""
import numpy as np
from pyproj import CRS, Geod
from rasterio.warp import transform as warp_transform

_GEOD = Geod(ellps='WGS84')


def geodesic_gsd(transform, crs, x, y):
    """Geodesic size of one pixel at map coordinates ``(x, y)``: ``sqrt(dx * dy)``.

    One pixel step along each axis of the affine transform, measured on the WGS84
    ellipsoid. This decides a scene's scoring resolution (at the image centre) and the
    width of the boundary band.
    """
    lon_c, lat_c = warp_transform(crs, 'EPSG:4326', [x], [y])
    lon_x, lat_x = warp_transform(crs, 'EPSG:4326', [x + transform.a], [y + transform.d])
    lon_y, lat_y = warp_transform(crs, 'EPSG:4326', [x + transform.b], [y + transform.e])
    dx = abs(_GEOD.inv(lon_c[0], lat_c[0], lon_x[0], lat_x[0])[2])
    dy = abs(_GEOD.inv(lon_c[0], lat_c[0], lon_y[0], lat_y[0])[2])
    return float(np.sqrt(dx * dy))


def centre_gsd(transform, crs, height, width):
    """:func:`geodesic_gsd` at the centre of a ``height x width`` raster."""
    x, y = transform * (width / 2, height / 2)
    return geodesic_gsd(transform, crs, x, y)


def ground_gsd(transform, crs):
    """Ground metres per pixel, undoing web mercator's ``1 / cos(lat)`` inflation.

    A projected CRS is taken at face value except EPSG:3857, whose "metres" are inflated by
    ``1 / cos(lat)``; a geographic CRS is measured geodesically at the raster's origin.
    Used for the outline tolerances.
    """
    crs = CRS.from_user_input(crs) if crs is not None else None
    if crs is not None and crs.is_geographic:
        return geodesic_gsd(transform, crs, transform.c, transform.f)
    gsd = abs(transform.a)
    if crs is not None and crs.to_epsg() == 3857:
        lat = np.rad2deg(2 * np.arctan(np.exp(transform.f / 6378137.0)) - np.pi / 2)
        gsd *= np.cos(np.deg2rad(lat))
    return float(gsd)
