#!/usr/bin/env python3
"""Non-invasive monitor for stellar-rivers render. Attaches to running process."""
import os
import sys
import time
import subprocess
import psutil
from pathlib import Path

OUTPUT = Path("/data/data/com.termux/files/home/stellar-rivers/output/stellar_rivers_1080x1920.mp4")
EXPECTED_FRAMES = 450
TARGET_FPS = 30
DURATION_SEC = 15

def find_render_pids():
    """Find python main.py and ffmpeg PIDs."""
    pids = {"python": None, "ffmpeg": None}
    for proc in psutil.process_iter(['pid', 'cmdline', 'cpu_percent', 'memory_info']):
        try:
            cmd = ' '.join(proc.info['cmdline'] or [])
            if 'main.py' in cmd and 'python' in cmd:
                pids['python'] = proc.info['pid']
            elif 'ffmpeg' in cmd and 'stellar_rivers' in cmd:
                pids['ffmpeg'] = proc.info['pid']
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return pids

def get_file_size_mb(path):
    try:
        return path.stat().st_size / 1e6
    except FileNotFoundError:
        return 0.0

def format_eta(seconds):
    if seconds < 60:
        return f"{seconds:.0f}s"
    elif seconds < 3600:
        return f"{int(seconds//60)}m {int(seconds%60)}s"
    else:
        return f"{int(seconds//3600)}h {int((seconds%3600)//60)}m"

def main():
    print("🔭 STELLAR RIVERS — Live Monitor (non-invasive)")
    print("=" * 60)
    
    start_wall = time.time()
    last_size = 0
    last_time = start_wall
    size_history = []
    
    try:
        while True:
            pids = find_render_pids()
            size_mb = get_file_size_mb(OUTPUT)
            elapsed = time.time() - start_wall
            
            # Estimate frames from file size growth (rough)
            now = time.time()
            size_history.append((now, size_mb))
            size_history = [(t, s) for t, s in size_history if now - t < 10]  # 10s window
            
            # Progress bar
            pct = min(100, (size_mb / 100) * 100)  # assume ~100MB final
            bar_len = 35
            filled = int(bar_len * pct / 100)
            bar = '█' * filled + '░' * (bar_len - filled)
            
            # Speed calc
            speed_mb_s = 0
            if len(size_history) >= 2:
                dt = size_history[-1][0] - size_history[0][0]
                ds = size_history[-1][1] - size_history[0][1]
                if dt > 0:
                    speed_mb_s = ds / dt
            
            # ETA based on file size growth
            eta_str = "?"
            if speed_mb_s > 0.01:
                remaining_mb = max(0, 100 - size_mb)
                eta_sec = remaining_mb / speed_mb_s
                eta_str = format_eta(eta_sec)
            
            # CPU / Mem
            cpu_str = ""
            mem_str = ""
            if pids['python']:
                try:
                    p = psutil.Process(pids['python'])
                    cpu_str = f" | Python CPU: {p.cpu_percent():.0f}%"
                    mem_str = f" | Mem: {p.memory_info().rss/1e6:.0f}MB"
                except: pass
            
            if pids['ffmpeg']:
                try:
                    p = psutil.Process(pids['ffmpeg'])
                    cpu_str += f" | FFmpeg CPU: {p.cpu_percent():.0f}%"
                    mem_str += f" | Mem: {p.memory_info().rss/1e6:.0f}MB"
                except: pass
            
            status = "🟢 RUNNING" if pids['python'] else "🔴 STOPPED"
            
            sys.stdout.write(
                f"\r{status}  [{bar}] {pct:5.1f}%  "
                f"| {size_mb:.1f}MB  | {speed_mb_s:.2f} MB/s  | ETA: {eta_str}  "
                f"| Elapsed: {format_eta(elapsed)}"
                f"{cpu_str}{mem_str}   "
            )
            sys.stdout.flush()
            
            if not pids['python'] and not pids['ffmpeg']:
                print("\n\n✅ Both processes exited.")
                break
                
            time.sleep(0.5)
            
    except KeyboardInterrupt:
        print("\n\n👋 Monitor stopped (processes still running).")

if __name__ == "__main__":
    main()