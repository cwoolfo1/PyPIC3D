"""Explicit Yee curls over the synchronized FMR patch tree."""

from PyPIC3D.solvers.yee.first_order_yee import _forward_difference

from .hierarchy import synchronize_b_patches, synchronize_e_patches


def _backward_difference(field, axis, spacing, guard_cells):
    """Take one backward staggered Yee difference from B to E."""

    g = int(guard_cells)
    active = slice(g, -g)
    previous = slice(g - 1, -g - 1)

    current_slices = [active, active, active]
    previous_slices = [active, active, active]
    previous_slices[int(axis)] = previous
    current_slices = (slice(None), slice(None), slice(None), *current_slices)
    previous_slices = (slice(None), slice(None), slice(None), *previous_slices)
    return (field[current_slices] - field[previous_slices]) / spacing


def _curl_e_to_b(E, spacing, guard_cells):
    """Apply the six forward Yee differences for Bx, By, and Bz."""

    Ex, Ey, Ez = E
    dx, dy, dz = spacing
    g = int(guard_cells)

    # Bx(C,V,V) = dEz(C,C,V)/dy - dEy(C,V,C)/dz
    dEz_dy = _forward_difference(Ez, 1, dy, g)
    dEy_dz = _forward_difference(Ey, 2, dz, g)
    curl_x = dEz_dy - dEy_dz

    # By(V,C,V) = dEx(V,C,C)/dz - dEz(C,C,V)/dx
    dEx_dz = _forward_difference(Ex, 2, dz, g)
    dEz_dx = _forward_difference(Ez, 0, dx, g)
    curl_y = dEx_dz - dEz_dx

    # Bz(V,V,C) = dEy(C,V,C)/dx - dEx(V,C,C)/dy
    dEy_dx = _forward_difference(Ey, 0, dx, g)
    dEx_dy = _forward_difference(Ex, 1, dy, g)
    curl_z = dEy_dx - dEx_dy
    return curl_x, curl_y, curl_z


def _curl_b_to_e(B, spacing, guard_cells):
    """Apply the six backward Yee differences for Ex, Ey, and Ez."""

    Bx, By, Bz = B
    dx, dy, dz = spacing
    g = int(guard_cells)

    # Ex(V,C,C) = dBz(V,V,C)/dy - dBy(V,C,V)/dz
    dBz_dy = _backward_difference(Bz, 1, dy, g)
    dBy_dz = _backward_difference(By, 2, dz, g)
    curl_x = dBz_dy - dBy_dz

    # Ey(C,V,C) = dBx(C,V,V)/dz - dBz(V,V,C)/dx
    dBx_dz = _backward_difference(Bx, 2, dz, g)
    dBz_dx = _backward_difference(Bz, 0, dx, g)
    curl_y = dBx_dz - dBz_dx

    # Ez(C,C,V) = dBy(V,C,V)/dx - dBx(C,V,V)/dy
    dBy_dx = _backward_difference(By, 0, dx, g)
    dBx_dy = _backward_difference(Bx, 1, dy, g)
    curl_z = dBy_dx - dBx_dy
    return curl_x, curl_y, curl_z


def fmr_curl_e_to_b(E_patches, static_parameters, dynamic_parameters):
    """Apply the explicit composite E-to-B curl on every active patch."""

    g = int(static_parameters.guard_cells)
    E_work = synchronize_e_patches(
        E_patches,
        static_parameters,
        dynamic_parameters,
    )
    curls = []
    for patch, runtime, E_patch in zip(
        static_parameters.fmr_patches,
        dynamic_parameters.fmr.patches,
        E_work,
    ):
        curl = _curl_e_to_b(E_patch, patch.spacing, g)
        curls.append(tuple(mask * component for mask, component in zip(runtime.b_active_masks, curl)))
    return tuple(curls)


def fmr_curl_b_to_e(B_patches, static_parameters, dynamic_parameters):
    """Apply the explicit composite B-to-E curl on every active patch."""

    g = int(static_parameters.guard_cells)
    B_work = synchronize_b_patches(
        B_patches,
        static_parameters,
        dynamic_parameters,
    )
    curls = []
    for patch, runtime, B_patch in zip(
        static_parameters.fmr_patches,
        dynamic_parameters.fmr.patches,
        B_work,
    ):
        curl = _curl_b_to_e(B_patch, patch.spacing, g)
        curls.append(tuple(mask * component for mask, component in zip(runtime.e_active_masks, curl)))
    return tuple(curls)
