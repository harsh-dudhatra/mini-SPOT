"""Train the command policy on the GPU for every gait, one after another: trot, then walk, then stride.

    python -m sim.train_all_gaits                          # 5 M steps per gait
    python -m sim.train_all_gaits --steps 2000000          # shorter runs
    python -m sim.train_all_gaits --gaits walk stride      # only some gaits (in this order)
    python -m sim.train_all_gaits --envs 12 --net 256 256  # any other flag goes to rl_command_gpu

Each gait runs `python -m sim.rl_command_gpu --gait <gait>` in its own process (fresh GPU memory,
fresh sim workers) and saves to models/command_gpu_<gait>_ppo (checkpoints command_gpu_<gait>_ckpt_*).

Ctrl+C: the running gait saves models/command_gpu_<gait>_ppo_interrupted and the remaining gaits
are skipped. A gait that crashes also stops the sequence.
"""
import argparse
import subprocess
import sys
import time

GAIT_ORDER = ["trot", "walk", "stride"]


def train_gait(gait, steps, extra):
    """Runs one rl_command_gpu training. Returns (exit code, interrupted)."""
    cmd = [sys.executable, "-m", "sim.rl_command_gpu", "--gait", gait, "--steps", str(steps), *extra]
    print(f"\n{'=' * 70}\n>> training gait '{gait}': {' '.join(cmd[1:])}\n{'=' * 70}", flush=True)
    proc = subprocess.Popen(cmd)
    interrupted = False
    while True:
        try:
            return proc.wait(), interrupted
        except KeyboardInterrupt:          # the child got Ctrl+C too: let it finish saving
            interrupted = True
            print("\n>> Ctrl+C: waiting for the current gait to save ...", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, default=5_000_000, help="control steps per gait")
    parser.add_argument("--gaits", nargs="+", choices=GAIT_ORDER, default=GAIT_ORDER, help="gaits to train, in order")
    args, extra = parser.parse_known_args()   # everything else is passed to rl_command_gpu

    t0 = time.time()
    done = []
    for gait in args.gaits:
        start = time.time()
        code, interrupted = train_gait(gait, args.steps, extra)
        mins = (time.time() - start) / 60
        if interrupted:
            print(f">> '{gait}' interrupted after {mins:.1f} min; skipping the remaining gaits")
            break
        if code != 0:
            print(f">> '{gait}' failed (exit code {code}) after {mins:.1f} min; stopping")
            sys.exit(code)
        done.append(gait)
        print(f">> '{gait}' finished in {mins:.1f} min -> models/command_gpu_{gait}_ppo.zip", flush=True)

    print(f"\n>> done: {', '.join(done) or 'none'} ({(time.time() - t0) / 60:.1f} min total)")


if __name__ == "__main__":
    main()
