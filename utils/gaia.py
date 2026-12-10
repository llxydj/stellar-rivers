"""
Gaia DR3 TAP query + 6D astrometric → Galactocentric Cartesian (XYZ, UVW).
Zero astropy dependency: raw HTTPS + stdlib JSON + explicit rotation matrices.
Uses Gagné et al. 2018 (BANYAN Σ) heliocentric UVW centroids for young moving groups.
"""
import json
import requests
import numpy as np
from pathlib import Path

CACHE_PATH = Path(__file__).parent.parent / "cache" / "gaia_dr3_moving_groups.json"
TAP_URL = "https://gea.esac.esa.int/tap-server/tap/sync"

# Solar parameters (Gravity Collab 2018 + Schönrich 2010)
R_SUN = 8.122          # kpc
Z_SUN = 0.0208         # kpc
V_LSR = 240.0          # km/s
U_SUN, V_SUN, W_SUN = 11.1, 12.24, 7.25  # km/s (peculiar motion)

# Moving group UVW centroids (km/s, HELIOCENTRIC) — Gagné et al. 2018, BANYAN Σ
MG_CENTROIDS = {
    "beta_pic":   np.array([-10.9, -16.0, -9.2]),
    "ab_dor":     np.array([-7.1,  -27.2, -13.8]),
    "tuc_hor":    np.array([-9.8,  -20.9, -1.0]),
    "columba":    np.array([-12.2, -21.3, -5.6]),
    "carina":     np.array([-11.1, -22.2, -5.9]),
    "argus":      np.array([-22.0, -14.4, -5.0]),
}
MG_COLORS = {
    "beta_pic":  (0.2, 0.8, 1.0),   # cyan
    "ab_dor":    (1.0, 0.4, 0.2),   # orange
    "tuc_hor":   (0.4, 1.0, 0.4),   # green
    "columba":   (1.0, 0.8, 0.2),   # yellow
    "carina":    (0.8, 0.3, 1.0),   # purple
    "argus":     (1.0, 0.3, 0.6),   # pink
}

# Tight velocity matching radius (km/s) — keeps streams pure
MG_THRESHOLD = 5.0

# Fast query: NO ORDER BY, broader parallax, bright limit
ADQL_QUERY = """
SELECT TOP 10000
  source_id, ra, dec, parallax, pmra, pmdec, radial_velocity,
  bp_rp, phot_g_mean_mag
FROM gaiadr3.gaia_source
WHERE parallax > 15
  AND radial_velocity IS NOT NULL
  AND bp_rp IS NOT NULL
  AND ruwe < 1.4
  AND phot_g_mean_mag < 12
"""

def fetch_gaia_tap(timeout=120):
    """Execute ADQL query via TAP sync endpoint, return list of dicts."""
    params = {"request": "doQuery", "lang": "ADQL", "query": ADQL_QUERY, "format": "json"}
    r = requests.get(TAP_URL, params=params, timeout=timeout)
    r.raise_for_status()
    data = r.json()
    cols = [c["name"] for c in data["metadata"]]
    return [dict(zip(cols, row)) for row in data["data"]]

def icoord_to_velocities(ra, dec, parallax, pmra, pmdec, rv):
    """
    Convert ICRS (RA,Dec,plx,pmra,pmdec,RV) → 
    Returns: (pos_galactocentric, vel_galactocentric, vel_heliocentric)
    pos: (X, Y, Z) kpc, Galactocentric (X toward GC, Y in rotation, Z toward NGP)
    vel_gal: (U, V, W) km/s, Galactocentric
    vel_helio: (U, V, W) km/s, Heliocentric Galactic
    """
    # Distance: parallax in mas -> d in kpc = 1/parallax_mas
    d = 1.0 / parallax  # kpc
    # Unit vector to star (ICRS)
    ra_r, dec_r = np.deg2rad(ra), np.deg2rad(dec)
    x_icrs = np.array([np.cos(dec_r)*np.cos(ra_r), np.cos(dec_r)*np.sin(ra_r), np.sin(dec_r)])
    # Proper motion → tangential velocity (km/s)
    k = 4.74047 * d
    e_ra = np.array([-np.sin(ra_r), np.cos(ra_r), 0.0])
    e_dec = np.array([-np.sin(dec_r)*np.cos(ra_r), -np.sin(dec_r)*np.sin(ra_r), np.cos(dec_r)])
    v_tan = k * (pmra * 1e-3 * e_ra + pmdec * 1e-3 * e_dec)
    v_rad = rv * x_icrs
    v_icrs = v_rad + v_tan

    # ICRS → Galactic rotation matrix (J2000)
    R = np.array([
        [-0.0548755604, -0.8734370902, -0.4838350155],
        [+0.4941094279, -0.4448296300, +0.7469822445],
        [-0.8676661490, -0.1980763734, +0.4559837762],
    ])
    x_gal = R @ x_icrs
    v_gal = R @ v_icrs  # Heliocentric Galactic velocity

    # Heliocentric Galactic UVW (Johnson & Soderblom 1987 convention: +U toward GC)
    U_h, V_h, W_h = v_gal[0], v_gal[1], v_gal[2]

    # Galactocentric position
    X = -R_SUN + d * x_gal[0]
    Y = d * x_gal[1]
    Z = Z_SUN + d * x_gal[2]

    # Galactocentric velocity (add solar motion)
    U = U_h + U_SUN
    V = V_h + V_SUN + V_LSR
    W = W_h + W_SUN

    return np.array([X, Y, Z]), np.array([U, V, W]), np.array([U_h, V_h, W_h])

def assign_moving_group(uvw_helio, threshold=MG_THRESHOLD):
    """Assign star to nearest moving group by heliocentric UVW distance (km/s)."""
    best, best_dist = None, float('inf')
    for name, centroid in MG_CENTROIDS.items():
        dist = np.linalg.norm(uvw_helio - centroid)
        if dist < best_dist and dist < threshold:
            best, best_dist = name, dist
    return best

def load_or_fetch(force_refresh=False):
    """Load cached data or fetch from Gaia TAP."""
    if not force_refresh and CACHE_PATH.exists():
        print(f"[Gaia] Loading from cache: {CACHE_PATH}")
        with open(CACHE_PATH) as f:
            return json.load(f)

    print("[Gaia] Querying TAP (TOP 10000, no ORDER BY, parallax>15)...")
    try:
        rows = fetch_gaia_tap()
        print(f"[Gaia] Retrieved {len(rows)} stars")
    except Exception as e:
        print(f"[Gaia] TAP failed: {e}")
        return generate_synthetic()

    stars = []
    for r in rows:
        try:
            pos, vel_gal, vel_helio = icoord_to_velocities(
                r["ra"], r["dec"], r["parallax"], r["pmra"], r["pmdec"], r["radial_velocity"]
            )
            # MATCH using heliocentric UVW (BANYAN Σ centroids are heliocentric)
            mg = assign_moving_group(vel_helio)
            if mg is None:
                continue
            # Store GALACTOCENTRIC velocity for integration
            stars.append({
                "source_id": str(r["source_id"]),
                "pos": pos.tolist(),
                "vel": vel_gal.tolist(),      # Galactocentric (for integration)
                "vel_helio": vel_helio.tolist(),  # Heliocentric (for reference)
                "group": mg,
                "bp_rp": r["bp_rp"],
                "gmag": r["phot_g_mean_mag"],
            })
        except Exception:
            continue

    print(f"[Gaia] Assigned {len(stars)} stars to moving groups (threshold={MG_THRESHOLD} km/s)")
    for mg in MG_CENTROIDS:
        n = sum(1 for s in stars if s["group"] == mg)
        if n:
            print(f"    {mg}: {n} stars")
    
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE_PATH, 'w') as f:
        json.dump(stars, f)
    print(f"[Gaia] Cached to {CACHE_PATH}")
    return stars

def generate_synthetic(n_per_group=50, seed=42):
    """Fallback: generate physically plausible synthetic moving group stars (OFFLINE ONLY)."""
    print("[Gaia] Using synthetic fallback dataset (network unavailable)")
    rng = np.random.default_rng(seed)
    stars = []
    for name, centroid in MG_CENTROIDS.items():
        for _ in range(n_per_group):
            pos_helio = rng.normal([0, 0, 0], [0.05, 0.05, 0.02])  # kpc
            pos = np.array([-R_SUN + pos_helio[0], pos_helio[1], Z_SUN + pos_helio[2]])
            vel_helio = centroid + rng.normal(0, 1.5, 3)  # tight dispersion
            vel_gal = np.array([vel_helio[0] + U_SUN, vel_helio[1] + V_SUN + V_LSR, vel_helio[2] + W_SUN])
            stars.append({
                "source_id": f"syn_{name}_{rng.integers(1e9)}",
                "pos": pos.tolist(),
                "vel": vel_gal.tolist(),
                "vel_helio": vel_helio.tolist(),
                "group": name,
                "bp_rp": float(rng.uniform(0.5, 1.8)),
                "gmag": float(rng.uniform(8, 12)),
            })
    return stars

if __name__ == "__main__":
    stars = load_or_fetch()
    for mg in MG_CENTROIDS:
        n = sum(1 for s in stars if s["group"] == mg)
        print(f"  {mg}: {n} stars")