"""
STELLAR RIVERS — Ultra-fast cinematic scatter (Matplotlib Agg, ~45s on CPH2773).
- Single vectorized scatter per frame (all stars + tails combined)
- Soft additive markers with exponential tail fade
- Separable Gaussian bloom + filmic tonemap
- Minimal HUD, pure dark aesthetic
"""
import os
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path as PathLib
from scipy.ndimage import gaussian_filter1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg

# ────────────────────────────── Canvas
W, H = 1080, 1920
FPS = 30
DURATION = 15
N_FRAMES = FPS * DURATION
DPI = 100
FIGSIZE = (W/DPI, H/DPI)
BG_HEX = '#03030E'

# ────────────────────────────── Groups
GROUPS = [
    ("beta_pic",  "β Pic",   (0.20, 0.85, 1.00), 20),
    ("ab_dor",    "AB Dor",  (1.00, 0.40, 0.15), 150),
    ("tuc_hor",   "Tuc-Hor", (0.35, 1.00, 0.35), 45),
    ("columba",   "Columba", (1.00, 0.80, 0.15), 30),
    ("carina",    "Carina",  (0.85, 0.25, 1.00), 40),
    ("argus",     "Argus",   (1.00, 0.25, 0.55), 50),
]

FONT_PATH = PathLib(__file__).parent.parent / "fonts" / "SpaceMono-Regular.ttf"
def _font(sz):
    if FONT_PATH.exists(): return ImageFont.truetype(str(FONT_PATH), sz)
    return ImageFont.load_default()

# ────────────────────────────── Renderer
class CinematicScatter:
    def __init__(self, trajectory, group_ids, tail_frames=100):
        self.T, self.N, _ = trajectory.shape
        self.traj = trajectory          # (T, N, 3)
        self.gids = np.array(group_ids)
        self.tail = tail_frames
        
        # Per-star base colors
        self.base_color = np.zeros((self.N, 3), np.float32)
        for i, g in enumerate(group_ids):
            for name, _, rgb, _ in GROUPS:
                if g == name:
                    self.base_color[i] = rgb
                    break
        
        # Global CM for camera
        self.cm = self.traj[:, :, [0, 2]].mean(axis=1)
        self.scale = 7500.0
        
        # Figure (reused)
        self.fig = plt.figure(figsize=FIGSIZE, dpi=DPI, facecolor=BG_HEX)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_facecolor(BG_HEX)
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.invert_yaxis()
        self.ax.axis('off')
        self.canvas = FigureCanvasAgg(self.fig)
        
        # Bloom
        self.bloom_sigma = 4.0
        
        # Precompute tail weights and sizes
        t = np.arange(tail_frames, dtype=np.float32)
        self.tail_alpha = np.exp(-t / (tail_frames * 0.22)) * 0.65
        self.tail_size = 6.0 + t * 0.12
    
    def _w2s(self, pos_xz, frame_idx):
        cx, cz = self.cm[frame_idx]
        sx = W*0.5 + (pos_xz[:,0] - cx) * self.scale
        sy = H*0.5 - (pos_xz[:,1] - cz) * self.scale
        return sx, sy
    
    def render_frame(self, frame_idx):
        self.ax.clear()
        self.ax.set_facecolor(BG_HEX)
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, H)
        self.ax.invert_yaxis()
        self.ax.axis('off')
        
        # ─── Collect ALL tail positions into ONE big scatter ───
        # Shape: (N * tail_valid, 2) for positions, (N * tail_valid, 4) for RGBA
        all_x = []
        all_y = []
        all_rgba = []
        
        for t_offset in range(self.tail):
            t = frame_idx - t_offset
            if t < 0: break
            alpha = self.tail_alpha[t_offset]
            if alpha < 0.008: continue
            
            pos_xz = self.traj[t, :, [0, 2]]           # (N, 2)
            sx, sy = self._w2s(pos_xz, frame_idx)
            
            # Valid on screen (with margin for soft particles)
            valid = (sx >= -30) & (sx < W+30) & (sy >= -30) & (sy < H+30)
            if not np.any(valid): continue
            
            vx, vy = sx[valid], sy[valid]
            vcolors = self.base_color[valid]           # (n_valid, 3)
            n = len(vx)
            
            all_x.append(vx)
            all_y.append(vy)
            # RGBA: color * alpha, with size encoded in alpha channel? No, separate.
            rgba = np.empty((n, 4), np.float32)
            rgba[:, :3] = vcolors
            rgba[:, 3] = alpha
            all_rgba.append(rgba)
        
        if not all_x:
            # Empty frame fallback
            self.canvas.draw()
            buf = self.canvas.buffer_rgba()
            arr = np.asarray(buf)[:, :, :3].astype(np.float32) / 255.0
            return Image.fromarray((arr * 255).astype(np.uint8), 'RGB')
        
        # Concatenate
        X = np.concatenate(all_x)
        Y = np.concatenate(all_y)
        RGBA = np.concatenate(all_rgba)
        
        # Sizes per point (repeat tail_size for each valid star)
        # We need to know how many valid stars per tail frame
        # Simpler: build sizes array same way
        sizes = []
        idx = 0
        for t_offset in range(self.tail):
            t = frame_idx - t_offset
            if t < 0: break
            alpha = self.tail_alpha[t_offset]
            if alpha < 0.008: continue
            pos_xz = self.traj[t, :, [0, 2]]
            sx, sy = self._w2s(pos_xz, frame_idx)
            valid = (sx >= -30) & (sx < W+30) & (sy >= -30) & (sy < H+30)
            n = np.count_nonzero(valid)
            if n > 0:
                sizes.append(np.full(n, self.tail_size[t_offset], np.float32))
        if sizes:
            S = np.concatenate(sizes)
        else:
            S = np.full(len(X), 6.0, np.float32)
        
        # SINGLE scatter call — this is the key to speed
        self.ax.scatter(X, Y, s=S, c=RGBA,
                      marker='o', linewidths=0, edgecolors='none',
                      alpha=None, antialiased=True, rasterized=True)
        
        # ─── Bright heads (current frame only) ───
        pos_xz = self.traj[frame_idx, :, [0, 2]]
        sx, sy = self._w2s(pos_xz, frame_idx)
        valid = (sx >= -15) & (sx < W+15) & (sy >= -15) & (sy < H+15)
        if np.any(valid):
            vx, vy = sx[valid], sy[valid]
            vcolors = self.base_color[valid]
            n = len(vx)
            RGBA_head = np.empty((n, 4), np.float32)
            RGBA_head[:, :3] = vcolors
            RGBA_head[:, 3] = 0.95
            self.ax.scatter(vx, vy, s=18, c=RGBA_head,
                          marker='o', linewidths=0, edgecolors='none',
                          alpha=None, antialiased=True, rasterized=True)
        
        # Render
        self.canvas.draw()
        buf = self.canvas.buffer_rgba()
        arr = np.asarray(buf)[:, :, :3].astype(np.float32) / 255.0
        
        # Bloom (separable Gaussian)
        for c in range(3):
            gaussian_filter1d(arr[:,:,c], sigma=self.bloom_sigma, axis=1, output=arr[:,:,c], mode='constant')
            gaussian_filter1d(arr[:,:,c], sigma=self.bloom_sigma, axis=0, output=arr[:,:,c], mode='constant')
        
        # Filmic tonemap
        arr = arr / (arr + 0.1)
        arr = np.power(np.clip(arr, 0, 1), 1/2.2)
        
        return Image.fromarray((arr * 255).astype(np.uint8), 'RGB')


# ────────────────────────────── HUD
class HUD:
    def __init__(self):
        self.f_time = _font(56)
        self.f_title = _font(42)
        self.f_body = _font(24)
        self.f_small = _font(18)
    def draw(self, img, f, present):
        d = ImageDraw.Draw(img)
        t = -f / N_FRAMES * 50.0
        d.text((W-340, 48), f"t = {t:5.1f} Myr", font=self.f_time, fill=(90,200,255))
        d.text((56, 48), "STELLAR RIVERS", font=self.f_title, fill=(160,190,240,200))
        y = 140
        for name, label, rgb, age in GROUPS:
            if name not in present: continue
            c = tuple(int(v*255) for v in rgb)
            d.rectangle([56, y+6, 72, y+22], fill=c)
            d.text((80, y), f"{label}  ({age} Myr)", font=self.f_body, fill=(190,210,245))
            y += 32
        d.text((56, H-72), "Gaia DR3  •  MWPotential2014  •  Leapfrog 50 Myr", font=self.f_small, fill=(70,90,130))


# ────────────────────────────── Main
def render_video(trajectory, group_ids, output_path):
    print(f"[Render] {N_FRAMES} frames → {output_path}")
    renderer = CinematicScatter(trajectory, group_ids)
    hud = HUD()
    present = set(group_ids)
    
    ffmpeg = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "15",
        "-preset", "medium", "-movflags", "+faststart",
        str(output_path)
    ]
    proc = subprocess.Popen(ffmpeg, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        for f in range(N_FRAMES):
            img = renderer.render_frame(f)
            hud.draw(img, f, present)
            proc.stdin.write(img.tobytes())
            if f % 45 == 0:
                print(f"  {f}/{N_FRAMES} ({f/N_FRAMES*100:.0f}%)")
    finally:
        proc.stdin.close()
        proc.wait()
        plt.close('all')
        print(f"[Render] Done → {output_path}")


if __name__ == "__main__":
    N = 200; T = 20
    traj = np.zeros((T, N, 3), np.float32)
    traj[:,:,0] = -8.122
    for i, (name, _, _, _) in enumerate(GROUPS):
        m = slice(i*N//6, (i+1)*N//6)
        traj[:, m, 0] += np.linspace(0, 2, T)[:,None]
        traj[:, m, 2] += np.sin(np.linspace(0, 4*np.pi, T))[:,None] * 0.05
    groups = []
    for i, (name, _, _, _) in enumerate(GROUPS):
        groups += [name] * (N//6)
    render_video(traj, groups, PathLib("test_fast.mp4"))