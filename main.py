#!/usr/bin/env python3
"""
STELLAR RIVERS — Kinematic back-tracing of Gaia DR3 moving groups
Renders 1080x1920 MP4 loop for Instagram Stories.
"""
import sys
import json
import numpy as np
from pathlib import Path

# Local utils
sys.path.insert(0, str(Path(__file__).parent))
from utils.gaia import load_or_fetch, MG_CENTROIDS
from utils.integrate import integrate_backwards
from utils.render import render_video

def main():
    print("=" * 60)
    print("  STELLAR RIVERS  —  Gaia DR3 Moving Group Back-Trace")
    print("  1080x1920 MP4  •  Dark Mode  •  Termux Native")
    print("=" * 60)
    
    # 1. FETCH DATA (Gaia TAP or synthetic fallback)
    print("\n[1/3] Loading stellar data...")
    stars = load_or_fetch(force_refresh=False)
    
    if not stars:
        print("ERROR: No stars loaded. Exiting.")
        sys.exit(1)
    
    # Convert to arrays
    N = len(stars)
    positions = np.array([s["pos"] for s in stars], dtype=np.float64)  # (N, 3) kpc
    velocities = np.array([s["vel"] for s in stars], dtype=np.float64)  # (N, 3) km/s
    group_ids = [s["group"] for s in stars]
    
    print(f"  Loaded {N} stars across {len(set(group_ids))} groups")
    for g in MG_CENTROIDS:
        n = sum(1 for s in stars if s["group"] == g)
        if n:
            print(f"    {g:10s}: {n:3d} stars")
    
    # 2. INTEGRATE ORBITS (backwards 50 Myr)
    print("\n[2/3] Integrating orbits (Leapfrog, dt=-0.1 Myr, 500 steps)...")
    dt_myr = -0.1
    n_steps = 500  # 50 Myr total → 450 frames used for 15s@30fps
    
    trajectory = integrate_backwards(positions, velocities, dt_myr=dt_myr, n_steps=n_steps)
    # trajectory: (501, N, 3) kpc
    print(f"  Trajectory shape: {trajectory.shape}")
    print(f"  Position range X: [{trajectory[...,0].min():.3f}, {trajectory[...,0].max():.3f}] kpc")
    print(f"  Position range Z: [{trajectory[...,2].min():.3f}, {trajectory[...,2].max():.3f}] kpc")
    
    # 3. RENDER VIDEO
    print("\n[3/3] Rendering video...")
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "stellar_rivers_1080x1920.mp4"
    
    # Use first 450 frames (0 to 450 = 0 to -45 Myr)
    render_traj = trajectory[:450]  # (450, N, 3)
    
    render_video(render_traj, group_ids, output_path)
    
    print("\n" + "=" * 60)
    print(f"  SUCCESS! Output: {output_path}")
    print(f"  Size: {output_path.stat().st_size / 1e6:.1f} MB")
    print("  Ready for Instagram Stories (9:16, 15s loop)")
    print("=" * 60)

if __name__ == "__main__":
    main()