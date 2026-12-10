"""
Leapfrog (kick-drift-kick) symplectic integrator for stellar orbits.
Back-traces in time (dt < 0). Stores full trajectory for rendering.
Fully vectorized for N stars. Units: kpc, Myr, Msun.
"""
import numpy as np
from .potential import total_accel

# Unit conversion
KMS_TO_KPC_MYR = 0.001022712165045695  # 1 km/s = 0.001022712 kpc/Myr

def integrate_backwards(positions, velocities, dt_myr=-0.1, n_steps=500):
    """
    Integrate N stars backwards in time using leapfrog in kpc/Myr units.
    positions: (N, 3) kpc
    velocities: (N, 3) km/s
    dt_myr: timestep in Myr (negative for backwards)
    n_steps: number of steps
    Returns: trajectory array (n_steps+1, N, 3) in kpc
    """
    N = positions.shape[0]
    traj = np.zeros((n_steps + 1, N, 3), dtype=np.float32)
    traj[0] = positions.astype(np.float32)
    
    # Convert initial velocities from km/s to kpc/Myr
    pos = positions.copy()
    vel = velocities * KMS_TO_KPC_MYR  # now in kpc/Myr
    
    dt = dt_myr  # Myr
    
    for i in range(1, n_steps + 1):
        # Acceleration in kpc/Myr^2 (already correct units from potential)
        a = total_accel(pos[:, 0], pos[:, 1], pos[:, 2])  # (N, 3) kpc/Myr^2
        
        # Leapfrog: v_half = v + a * dt/2
        v_half = vel + a * (0.5 * dt)
        # x_new = x + v_half * dt
        pos = pos + v_half * dt
        # a_new at new position
        a_new = total_accel(pos[:, 0], pos[:, 1], pos[:, 2])
        # v_new = v_half + a_new * dt/2
        vel = v_half + a_new * (0.5 * dt)
        
        traj[i] = pos.astype(np.float32)
    
    return traj

if __name__ == "__main__":
    # Test: integrate Sun backwards 50 Myr
    pos = np.array([[-8.122, 0.0, 0.0208]])
    vel = np.array([[11.1, 252.24, 7.25]])  # U, V+V_LSR, W km/s
    traj = integrate_backwards(pos, vel, dt_myr=-0.1, n_steps=500)
    print(f"Sun trajectory shape: {traj.shape}")
    print(f"Start: {traj[0, 0]}")
    print(f"End:   {traj[-1, 0]}")
    print(f"Distance traveled: {np.linalg.norm(traj[-1, 0] - traj[0, 0]):.3f} kpc")
    # Should stay near solar circle (~8 kpc)
    print(f"X range: [{traj[:,0,0].min():.3f}, {traj[:,0,0].max():.3f}]")
    print(f"Y range: [{traj[:,0,1].min():.3f}, {traj[:,0,1].max():.3f}]")
    print(f"Z range: [{traj[:,0,2].min():.3f}, {traj[:,0,2].max():.3f}]")