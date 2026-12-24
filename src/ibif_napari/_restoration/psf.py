"""Point spread functions: computed from the optics, or prepared from a bead image.

The model is scalar diffraction with a high-NA (aplanatic) pupil and the
refractive-index mismatch between the immersion medium and the sample, in the form of
Gibson & Lanni (1991) with the coverslip as designed: a point at depth `d` below the
coverslip, imaged while the stage is moved by `z` from the nominal focus, has the pupil
phase

    k0 [ d sqrt(ns² - s²) - d (ni/ns) sqrt(ni² - s²) + z sqrt(ni² - s²) ],   s = NA ρ

(k0 = 2π/λ in vacuum, ni immersion, ns sample index). With ns = ni this is plain
defocus; otherwise the first two terms are the spherical aberration that grows with
depth, and the PSF is computed in stage coordinates (the Z axis the image was taken
in), so the axial stretch or squeeze of the mismatch is included. Rays steeper than the
sample allows (s > ns) are evanescent and fade with depth. The field at radius r is

    E(r, z) = ∫ sqrt(cos θ) exp(i phase) J0(k0 s r) ρ dρ,   ρ in [0, 1]

and the intensity |E|². A scalar model is slightly narrower than the vectorial one at
NA 1.4 (a few per cent); a measured PSF (`measured`) avoids the question altogether.

Modalities:

* widefield: the emission PSF;
* confocal (point scanning): excitation PSF × (emission PSF convolved with the pinhole
  projected into the sample), Wilson & Sheppard;
* spinning disk: the confocal PSF with the disk's pinhole, plus the light that reaches
  the camera through neighbouring pinholes ("crosstalk"), modelled as a share of the
  widefield PSF equal to the disk's fill factor, within the confocal PSF's extent;
* two-photon: the square of the excitation PSF (at the infrared excitation wavelength),
  no pinhole.

Every PSF is computed on a grid finer than the pixels (3× in Y and X) and summed into
pixels, so a large pixel (low magnification) is integrated, not just sampled. It sums to
1 and is centred on the middle voxel of an odd-sized array.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy import ndimage as ndi
from scipy import special

MODALITIES = ("confocal", "spinning disk", "widefield", "two-photon")

# Objectives offered by name (Processing step and the bundled models). Index of the
# immersion medium: Nikon / Olympus oil 1.515, Zeiss / Leica oil 1.518, air 1.0.
OBJECTIVES = {
    "60× / 1.4 oil": {"magnification": 60.0, "na": 1.4, "immersion": 1.515},
    "63× / 1.4 oil": {"magnification": 63.0, "na": 1.4, "immersion": 1.518},
    "20× / 0.75 air": {"magnification": 20.0, "na": 0.75, "immersion": 1.0},
}

# Yokogawa CSU-X1 disk: 50 µm pinholes, 253 µm apart.
DISK_PINHOLE_UM = 50.0
DISK_PITCH_UM = 253.0

OVERSAMPLE = 3  # sub-pixels per pixel in Y and X


@dataclass(frozen=True)
class Optics:
    """What the PSF depends on. Wavelengths in nm (in vacuum), depth in µm.

    `excitation` 0 means automatic: 30 nm below the emission for one-photon modalities,
    920 nm for two-photon. `pinhole` is the pinhole diameter in Airy units (1.22 λ/NA at
    the emission wavelength, projected into the sample), for confocal and spinning disk.
    `crosstalk` is the spinning disk's share of light through neighbouring pinholes
    (`disk_crosstalk`). `depth` is how far below the coverslip the stack is, for the
    spherical aberration of a refractive-index mismatch (0: none)."""

    na: float = 1.4
    immersion: float = 1.515
    sample: float = 1.515
    emission: float = 520.0
    excitation: float = 0.0
    modality: str = "confocal"
    pinhole: float = 1.0
    crosstalk: float = 0.0
    depth: float = 0.0

    def __post_init__(self):
        if self.modality not in MODALITIES:
            raise ValueError(f"unknown modality {self.modality!r}; one of {', '.join(MODALITIES)}")
        if not 0 < self.na <= self.immersion:
            raise ValueError(f"the NA ({self.na}) must be above 0 and at most the immersion index "
                             f"({self.immersion})")
        if self.sample <= 0 or self.emission <= 0 or self.excitation < 0 or self.pinhole < 0:
            raise ValueError("refractive indices, wavelengths and the pinhole must be positive")
        if not 0 <= self.crosstalk < 1:
            raise ValueError("crosstalk must be between 0 and 1")
        if self.depth < 0:
            raise ValueError("depth must be 0 or more")

    @property
    def excitation_nm(self):
        if self.excitation:
            return float(self.excitation)
        return 920.0 if self.modality == "two-photon" else max(200.0, self.emission - 30.0)

    @property
    def airy_um(self):
        """Airy unit (diameter of the first dark ring) at the emission wavelength, µm."""
        return 1.22 * self.emission / 1000.0 / self.na

    def to_dict(self):
        return asdict(self)


def disk_pinhole_au(pinhole_um, magnification, emission_nm, na):
    """A spinning disk's pinhole (diameter at the disk, µm) in Airy units in the sample,
    for an objective of this magnification (with any relay lens included)."""
    return (pinhole_um / magnification) / (1.22 * emission_nm / 1000.0 / na)


def disk_crosstalk(pinhole_um=DISK_PINHOLE_UM, pitch_um=DISK_PITCH_UM):
    """Fill factor of a pinhole disk (pinhole area / area per pinhole): the share of
    out-of-focus light that returns through neighbouring pinholes."""
    return float(math.pi / 4 * (pinhole_um / pitch_um) ** 2)


# ---- the scalar field --------------------------------------------------------------------------


def _pupil(o, n_rho):
    rho = (np.arange(n_rho) + 0.5) / n_rho  # midpoints
    s = o.na * rho
    sqrt_i = np.sqrt(o.immersion ** 2 - s ** 2)
    sqrt_s = np.sqrt((o.sample ** 2 - s ** 2).astype(complex))
    apod = np.sqrt(sqrt_i / o.immersion)  # sqrt(cos θ)
    return rho, s, sqrt_i, sqrt_s, apod


def _n_rho(o, wavelength_nm, r_max, z_max):
    k0 = 2 * math.pi / (wavelength_nm / 1000.0)
    # Enough samples for the Bessel term at the largest radius and the phase at the
    # largest defocus (or depth) to change by well under a radian between samples.
    lateral = k0 * o.na * r_max
    axial = k0 * (abs(z_max) + o.depth) * o.na ** 2 / max(min(o.immersion, o.sample), 0.5)
    return int(np.clip(4 * max(lateral, axial) / math.pi, 256, 8192))


def _phase(o, k0, s_terms, z):
    _, s, sqrt_i, sqrt_s, _ = s_terms
    d = o.depth
    base = d * sqrt_s - d * (o.immersion / o.sample) * sqrt_i
    return k0 * (base[:, None] + np.outer(sqrt_i, z))  # (n_rho, n_z), complex when evanescent


def field_intensity(r, z, wavelength_nm, o, apodize=True):
    """|E(r, z)|² of one wavelength (unnormalised): r (µm) radii, z (µm) stage positions.
    Returns an array (len(r), len(z))."""
    r = np.atleast_1d(np.asarray(r, float))
    z = np.atleast_1d(np.asarray(z, float))
    k0 = 2 * math.pi / (wavelength_nm / 1000.0)
    n_rho = _n_rho(o, wavelength_nm, float(np.max(np.abs(r))), float(np.max(np.abs(z))))
    terms = _pupil(o, n_rho)
    rho, s, _, _, apod = terms
    weight = (apod if apodize else np.ones_like(apod)) * rho / n_rho
    pupil = weight[:, None] * np.exp(1j * _phase(o, k0, terms, z))  # (n_rho, n_z)
    out = np.empty((len(r), len(z)))
    for start in range(0, len(r), 512):  # bounded memory for the Bessel matrix
        j0 = special.j0(k0 * np.outer(r[start:start + 512], s))
        out[start:start + 512] = np.abs(j0 @ pupil) ** 2
    return out


def _focus(o):
    """Stage position (µm) of the PSF's brightest point on the axis: 0 without a
    mismatch, near 0 otherwise (the paraxial focal shift is already in the phase)."""
    if o.depth == 0 or o.sample == o.immersion:
        return 0.0
    lam = o.excitation_nm if o.modality == "two-photon" else o.emission
    span = max(2.0, 0.5 * o.depth)
    z = np.linspace(-span, span, 801)
    on_axis = field_intensity([0.0], z, lam, o)[0]
    if o.modality in ("confocal", "spinning disk"):
        on_axis = on_axis * field_intensity([0.0], z, o.excitation_nm, o)[0]
    elif o.modality == "two-photon":
        on_axis = on_axis ** 2
    return float(z[int(np.argmax(on_axis))])


# ---- sizes -------------------------------------------------------------------------------------


def default_extent(o):
    """Half-size (µm) of the PSF to compute: (axial, lateral)."""
    lam = (o.excitation_nm if o.modality == "two-photon" else o.emission) / 1000.0
    n = min(o.immersion, o.sample)
    na = min(o.na, n * 0.999)
    axial_fwhm = 0.88 * lam / (n - math.sqrt(n ** 2 - na ** 2))
    lateral = 4 * 0.61 * lam / o.na
    if o.modality in ("confocal", "spinning disk"):
        lateral += 0.5 * o.pinhole * o.airy_um
    if o.modality == "widefield":
        axial = 8 * axial_fwhm
        lateral += axial * min(2.0, na / math.sqrt(n ** 2 - na ** 2))  # the defocus cone
    else:
        # Confocal, two-photon, and the spinning disk (its crosstalk, a faint widefield-like
        # haze, is kept within the confocal core's extent).
        axial = 3 * axial_fwhm
    return axial, lateral


def _half(extent, step, limit=None):
    h = max(1, int(math.ceil(extent / step)))
    return min(h, limit) if limit is not None else h


# ---- computing a PSF ---------------------------------------------------------------------------


def _radial_planes(z, ny, nx, dy, dx, wavelength_nm, o):
    """Intensity on the oversampled YX grid for each z: (n_z, ny*S, nx*S)."""
    s = OVERSAMPLE
    y = (np.arange(ny * s) - (ny * s - 1) / 2) * dy / s
    x = (np.arange(nx * s) - (nx * s - 1) / 2) * dx / s
    rr = np.hypot(y[:, None], x[None, :])
    step = min(dy, dx) / (2 * s)
    r = np.arange(0.0, rr.max() + 2 * step, step)
    prof = field_intensity(r, z, wavelength_nm, o)  # (n_r, n_z)
    planes = np.empty((len(z),) + rr.shape)
    for k in range(len(z)):
        planes[k] = np.interp(rr.ravel(), r, prof[:, k]).reshape(rr.shape)
    return planes


def _pinhole_kernel(diameter_um, dy, dx):
    """A disk of this diameter on the oversampled grid (area-weighted), summing to 1."""
    s = OVERSAMPLE
    sy, sx = dy / s, dx / s
    radius = diameter_um / 2
    hy, hx = int(math.ceil(radius / sy)) + 1, int(math.ceil(radius / sx)) + 1
    fine = 5  # sub-samples per sub-pixel for the disk's edge
    yy = (np.arange((2 * hy + 1) * fine) - ((2 * hy + 1) * fine - 1) / 2) * sy / fine
    xx = (np.arange((2 * hx + 1) * fine) - ((2 * hx + 1) * fine - 1) / 2) * sx / fine
    disk = (yy[:, None] ** 2 + xx[None, :] ** 2 <= radius ** 2).astype(float)
    disk = disk.reshape(2 * hy + 1, fine, 2 * hx + 1, fine).sum(axis=(1, 3))
    if disk.sum() == 0:
        disk[hy, hx] = 1.0
    return disk / disk.sum()


def _bin(planes, s=OVERSAMPLE):
    n, ny, nx = planes.shape
    return planes.reshape(n, ny // s, s, nx // s, s).sum(axis=(2, 4))


def compute(spacing, optics, shape=None, max_shape=None):
    """The PSF for voxels of `spacing` µm ((dz, dy, dx), or (dy, dx) for a 2D image),
    as a float32 array summing to 1, centred, with odd sizes. `shape` fixes the size;
    otherwise it covers `default_extent`, limited to `max_shape` (e.g. the image's size)
    when given. A 2D PSF is the in-focus plane."""
    o = optics
    two_d = len(spacing) == 2
    dz, dy, dx = (1.0,) + tuple(spacing) if two_d else tuple(spacing)
    ext_z, ext_r = default_extent(o)
    if shape is not None:
        shape = tuple(int(n) for n in shape)
        if any(n % 2 == 0 for n in shape):
            raise ValueError("the PSF size must be odd along every axis")
        nz, ny, nx = (1,) + shape if two_d else shape
    else:
        mz, my, mx = (None, None, None) if max_shape is None else (
            (None,) + tuple(max_shape) if two_d else tuple(max_shape))
        cap = (lambda m: None if m is None else max(0, (int(m) - 1) // 2))
        nz = 1 if two_d else 2 * _half(ext_z, dz, cap(mz)) + 1
        ny = 2 * _half(ext_r, dy, cap(my)) + 1
        nx = 2 * _half(ext_r, dx, cap(mx)) + 1
    z = _focus(o) + (np.arange(nz) - (nz - 1) / 2) * dz
    if o.modality == "two-photon":
        out = _radial_planes(z, ny, nx, dy, dx, o.excitation_nm, o) ** 2
    else:
        em = _radial_planes(z, ny, nx, dy, dx, o.emission, o)
        if o.modality == "widefield":
            out = em
        else:
            ex = _radial_planes(z, ny, nx, dy, dx, o.excitation_nm, o)
            if o.pinhole > 0:
                from scipy.signal import fftconvolve

                kernel = _pinhole_kernel(o.pinhole * o.airy_um, dy, dx)
                det = np.clip(fftconvolve(em, kernel[None], mode="same", axes=(1, 2)), 0, None)
            else:
                det = em
            out = ex * det
            if o.modality == "spinning disk" and o.crosstalk > 0:
                out = (1 - o.crosstalk) * out / out.sum() + o.crosstalk * em / em.sum()
    out = _bin(out)
    out = np.clip(out, 0, None)
    out /= out.sum()
    out = out.astype(np.float32)
    return out[0] if two_d else out


def fwhm(psf, spacing):
    """Full width at half maximum along each axis (µm), through the brightest voxel,
    with linear interpolation between voxels."""
    psf = np.asarray(psf, float)
    peak = np.unravel_index(int(np.argmax(psf)), psf.shape)
    out = []
    for axis, step in enumerate(spacing):
        index = list(peak)
        index[axis] = slice(None)
        line = psf[tuple(index)]
        out.append(_width(line, peak[axis]) * step)
    return tuple(out)


def _width(line, c):
    half = line[c] / 2.0

    def edge(direction):
        i = c
        while 0 <= i + direction < len(line) and line[i + direction] > half:
            i += direction
        j = i + direction
        if not 0 <= j < len(line):
            return float(i)  # does not fall to half within the array
        a, b = line[i], line[j]
        return i + direction * (a - half) / (a - b)

    return edge(1) - edge(-1)


# ---- measured PSFs -----------------------------------------------------------------------------


def measured(stack, spacing, target_spacing=None, shape=None):
    """A PSF from an image of one sub-resolution bead (ZYX or YX): background (median of
    the border) subtracted, clipped at 0, centred on its centre of mass to a fraction of
    a voxel, resampled to `target_spacing` when the image to deconvolve has other voxels,
    cropped to `shape` (odd) or to an odd size, and scaled to sum to 1."""
    a = np.asarray(stack, np.float64)
    if a.ndim not in (2, 3) or len(spacing) != a.ndim:
        raise ValueError("a measured PSF must be a 2D or 3D image with its voxel size")
    border = np.concatenate([np.moveaxis(a, ax, 0)[[0, -1]].ravel() for ax in range(a.ndim)])
    a = np.clip(a - np.median(border), 0, None)
    if a.sum() <= 0:
        raise ValueError("the PSF image has no signal above its background")
    # Centre on the centre of mass of the bright core (avoids noise in the tails).
    core = np.where(a >= 0.1 * a.max(), a, 0)
    com = np.array(ndi.center_of_mass(core))
    centre = (np.array(a.shape) - 1) / 2
    a = ndi.shift(a, centre - com, order=3, mode="constant")
    a = np.clip(a, 0, None)
    if target_spacing is not None and tuple(target_spacing) != tuple(spacing):
        a = _to_voxels(a, spacing, target_spacing)
    out_shape = tuple(shape) if shape is not None else tuple(n if n % 2 else n - 1 for n in a.shape)
    if any(n % 2 == 0 for n in out_shape):
        raise ValueError("the PSF size must be odd along every axis")
    a = _crop_or_pad(a, out_shape)
    return (a / a.sum()).astype(np.float32)


def _to_voxels(a, spacing, target):
    """`a` on voxels of another size, its centre kept in the centre of an odd-sized array.
    Larger pixels are averaged over, as a camera's are, not just sampled; planes are
    sampled, as the microscope focuses on one plane at a time."""
    lines, steps = [], []
    for axis, (n, s, t) in enumerate(zip(a.shape, spacing, target)):
        half = max(1, int((n - 1) / 2 * s / t))
        k = int(np.ceil(t / s)) | 1 if axis >= a.ndim - 2 else 1  # samples per voxel, odd
        at = (np.arange(-half, half + 1)[:, None] + (np.arange(k) - k // 2) / k).ravel() * t / s
        lines.append(at + (n - 1) / 2)
        steps.append(k)
    fine = ndi.map_coordinates(a, np.meshgrid(*lines, indexing="ij"), order=3, mode="constant")
    for axis, k in enumerate(steps):
        fine = np.moveaxis(fine, axis, -1)
        fine = np.moveaxis(fine.reshape(*fine.shape[:-1], -1, k).mean(-1), -1, axis)
    return np.clip(fine, 0, None)


def _crop_or_pad(a, shape):
    out = np.zeros(shape, a.dtype)
    src, dst = [], []
    for n_in, n_out in zip(a.shape, shape):
        c_in, c_out = (n_in - 1) // 2, (n_out - 1) // 2
        h = min(c_in, c_out, n_in - 1 - c_in, n_out - 1 - c_out)
        src.append(slice(c_in - h, c_in + h + 1))
        dst.append(slice(c_out - h, c_out + h + 1))
    out[tuple(dst)] = a[tuple(src)]
    return out


def optics_for(objective, **kw):
    """`Optics` for a named objective (OBJECTIVES), with the other fields from `kw`;
    a spinning disk's pinhole is given in µm at the disk as `disk_pinhole_um` (and
    `relay` magnification), and converted to Airy units here."""
    spec = OBJECTIVES[objective]
    disk_um = kw.pop("disk_pinhole_um", None)
    relay = kw.pop("relay", 1.0)
    o = Optics(na=spec["na"], immersion=spec["immersion"], **kw)
    if o.modality == "spinning disk" and disk_um:
        o = replace(o, pinhole=disk_pinhole_au(disk_um, spec["magnification"] * relay, o.emission, o.na))
    return o
