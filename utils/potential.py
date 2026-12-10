"""
MWPotential2014 (Bovy 2015) — axisymmetric 3-component Galactic potential.
Analytic forces for leapfrog integration. Units: kpc, Myr, Msun.
"""
import numpy as np

# Gravitational constant in astrophysical units
G = 4.498502152e-12  # kpc^3 / (Msun * Myr^2)

# Component parameters (Bovy 2015, MWPotential2014)
# Bulge: Hernquist
M_BULGE = 1.12e10       # Msun
A_BULGE = 0.07          # kpc

# Disk: Miyamoto-Nagai
M_DISK = 6.8e10         # Msun
A_DISK = 3.0            # kpc
B_DISK = 0.28           # kpc

# Halo: NFW
M_HALO = 4.0e11         # Msun
RS_HALO = 16.0          # kpc
C_HALO = 12.0
RVIR_HALO = C_HALO * RS_HALO
FNORM = np.log(1 + C_HALO) - C_HALO / (1 + C_HALO)
RHO0_HALO = M_HALO / (4 * np.pi * RS_HALO**3 * FNORM)  # Msun/kpc^3

def hernquist_accel(x, y, z):
    """Hernquist bulge acceleration in kpc/Myr^2. Accepts scalars or arrays."""
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    r = np.sqrt(x*x + y*y + z*z)
    r_safe = np.where(r == 0, 1.0, r)
    fac = -G * M_BULGE / (r_safe * (r_safe + A_BULGE)**2)
    fac = np.where(r == 0, 0.0, fac)
    return np.stack([fac * x, fac * y, fac * z], axis=-1)

def miyamoto_nagai_accel(x, y, z):
    """Miyamoto-Nagai disk acceleration in kpc/Myr^2. Accepts scalars or arrays."""
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    R = np.sqrt(x*x + y*y)
    sqrt_z2_a2 = np.sqrt(z*z + A_DISK*A_DISK)
    bz = B_DISK + sqrt_z2_a2
    denom = (R*R + bz*bz)**1.5
    denom_safe = np.where(denom == 0, 1.0, denom)
    fac = -G * M_DISK / denom_safe
    ax = fac * x
    ay = fac * y
    az = fac * z * (1 + A_DISK / sqrt_z2_a2) * (bz / sqrt_z2_a2)
    return np.stack([ax, ay, az], axis=-1)

def nfw_accel(x, y, z):
    """NFW halo acceleration in kpc/Myr^2. Accepts scalars or arrays."""
    x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
    r = np.sqrt(x*x + y*y + z*z)
    r_safe = np.where(r == 0, 1.0, r)
    x_rs = r_safe / RS_HALO
    m_enc = 4 * np.pi * RHO0_HALO * RS_HALO**3 * (np.log(1 + x_rs) - x_rs / (1 + x_rs))
    fac = -G * m_enc / (r_safe**3)
    fac = np.where(r == 0, 0.0, fac)
    return np.stack([fac * x, fac * y, fac * z], axis=-1)

def total_accel(x, y, z):
    """Total Galactic acceleration in kpc/Myr^2. Returns (..., 3) array."""
    a = hernquist_accel(x, y, z) + miyamoto_nagai_accel(x, y, z) + nfw_accel(x, y, z)
    return a

def circular_velocity(R):
    """Circular velocity at cylindrical radius R (z=0) in kpc/Myr."""
    R = np.asarray(R)
    x, y, z = R, np.zeros_like(R), np.zeros_like(R)
    a = total_accel(x, y, z)
    a_R = a[..., 0]
    v_c = np.sqrt(-R * a_R)  # kpc/Myr
    return v_c

if __name__ == "__main__":
    # Sanity checks
    for R in [4, 8, 12, 16]:
        v_c = circular_velocity(R)
        print(f"R={R} kpc: v_c = {v_c:.4f} kpc/Myr = {v_c / 0.001022712165:.1f} km/s")
    v_sun = circular_velocity(8.122)
    print(f"Sun at 8.122 kpc: v_c = {v_sun:.4f} kpc/Myr = {v_sun / 0.001022712165:.1f} km/s")
    # Test acceleration at Sun position
    a = total_accel(-8.122, 0, 0.0208)
    print(f"Accel at Sun: {a} kpc/Myr^2")
    print(f"  |a| = {np.linalg.norm(a):.2e} kpc/Myr^2")
    # Expected centripetal: v_c^2 / R
    a_circ = v_sun**2 / 8.122
    print(f"Centripetal for v_c: {a_circ:.2e} kpc/Myr^2")
    # Test vectorized
    xs = np.array([-8.122, -8.0, -8.2])
    ys = np.array([0.0, 0.1, -0.1])
    zs = np.array([0.0208, 0.0, 0.05])
    a_vec = total_accel(xs, ys, zs)
    print(f"Vectorized test shape: {a_vec.shape}")