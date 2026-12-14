"""Fine-tune a trained command policy ON THE REAL ROBOT with PPO, using the IMU for the reward.

    python -m sim.real_robot_model_fine_tuner --model models/command_gpu_trot_ppo --gait trot
    python -m sim.real_robot_model_fine_tuner --model models/command_gpu_walk_ckpt_500000_steps --gait walk
    python -m sim.real_robot_model_fine_tuner --model ... --gait trot --measure     # + tape-measured speed
    python -m sim.real_robot_model_fine_tuner --model ... --gait trot --dry-run     # no robot: test the loop

Copies the model and saves the fine-tuned one next to it as <model name>_finetuned (+ its
_vecnormalize file, see sim/rl_command.norm_path_for), after every update and at the end / on Ctrl+C.
The original model is never overwritten. Load it like any other model, with the same gait:

    python -m sim.rl_command drive --model models/command_gpu_trot_ppo_finetuned --gait trot

Loop, every 20 ms (50 Hz, as in training):
    SerialParser IMU [gx gy gz wx wy wz] --rl_deploy_serial.imu_to_body--> gravity dir + gyro (body frame)
        --command_env.build_obs--> obs --policy (sampling, for exploration)--> action
        --command_env.gait_targets (Bezier gait for --gait + IK)--> 12 angles --rate limit--> servos
    reward = command_env.reward_terms(...) with the IMU in place of the simulator state:
        up      = -gravity direction           -> "upright" term, and the fall check (command_env.is_fallen)
        w       = gyro                          -> "yaw" term: turn rate vs. commanded wz
        mod, smooth, alive, fall                -> as in simulation
        lin     the IMU cannot measure walking speed (gravity + gyro only) -> 0, unless --measure:
                after each episode you type the distance walked, and the average velocity is scored
                with the same lin formula and added to every step of that episode before the update
        height  no height sensor -> 0
The digital twin (sim/digitaltwin.py) mirrors the robot live (--no-twin to turn off), and its
ImuOrientation gives the roll / pitch printed in each episode summary.

One episode = one PPO rollout (--episode-s, default 10 s). Before each episode the robot stands and you
type the command (w/a/s/d/q/e or "vx vy wz"; Enter = same as last) and put the robot down. After a
rollout PPO updates the network while the robot stands (a second or two). A fall (tilt > 60 deg) ends the
episode with the fall penalty; the servos then hold still until you pick the robot up.

SAFETY: start with the robot on a stand or with a hand ready, a small --lr, and a few episodes. Real
data is slow and noisy: fine-tuning is for small corrections, the sim does the heavy training.
"""
import argparse
import time
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from sim import SerialParser as sp
from sim.bezier3d import GAITS, LEG_NAMES, Bezier3DGait
from sim.command_env import (CMD_HIGH, CMD_LOW, FLAT_XML, REWARD_WEIGHTS, build_obs, gait_targets,
                             is_fallen, reward_terms)
from sim.gamepad import QuitRequested
from sim.mujoco_driver import MujocoDriver
from sim.rl_command import KEYS, TYPICAL, norm_path_for
from sim.rl_deploy_serial import (IMU_TIMEOUT_S, LEVEL_GRAVITY, MAX_JOINT_SPEED, NO_ROTATION, STAND_S,
                                  DryRunLink, SerialLink, update_twin)

STILL_EPS = 0.02          # a command with all |vx|, |vy|, |wz| below this is "stand": not used for tuning
SETTLE_S = 1.0            # move to the stand pose this long at the end of an episode


def parse_command(text, last):
    """'w' / 'forward' / '0.1 0 0' / '' (= last) -> (vx, vy, wz), or None if not understood."""
    text = text.strip().lower().replace("_", " ")
    if not text:
        return last
    name = KEYS.get(text, text.replace(" ", "_"))
    if name in TYPICAL:
        return np.array(TYPICAL[name], dtype=float)
    try:
        vals = [float(v) for v in text.replace(",", " ").split()]
    except ValueError:
        return None
    return np.clip(vals, CMD_LOW, CMD_HIGH) if len(vals) == 3 else None


class RealRobotEnv(gym.Env):
    """The real robot as a gym env, with CommandGaitEnv's observation / action / reward."""

    def __init__(self, link, gait, rollout_steps, command, measure=False, prompt=True, twin=None):
        super().__init__()
        model = mujoco.MjModel.from_xml_path(FLAT_XML)          # only for the leg geometry (IK)
        self.driver = MujocoDriver(model, LEG_NAMES)
        self.gen = Bezier3DGait(self.driver.legs, gait=gait)
        self.link, self.twin = link, twin
        self.rollout_steps = rollout_steps
        self.measure, self.prompt = measure, prompt
        self.fake_imu = not link.has_imu                         # dry run only (main() checks)

        self.act_dim = 2 + 12
        self.action_space = spaces.Box(-1.0, 1.0, (self.act_dim,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (3 + 3 + 2 + 3 + self.act_dim,), np.float32)

        self.w = dict(REWARD_WEIGHTS)
        self.dt = sp.CYCLE_TIME
        self.max_step = MAX_JOINT_SPEED * self.dt
        self.target_height = 1.0                                 # no height sensor: s["h"] = target -> term 0
        from sim.digitaltwin import ImuOrientation
        self.orientation = ImuOrientation()                      # roll / pitch for the episode summary

        self.cmd = np.asarray(command, dtype=float)
        self.q = np.array(sp.SIM_HOME, dtype=float)              # what the servos were last told
        self.grav, self.gyro = LEVEL_GRAVITY.copy(), NO_ROTATION.copy()
        self.global_step = 0
        self.episode = 0
        self.fallen = False
        self.finished = []                                       # episodes ended since the last rollout
        self.clock = time.perf_counter()
        self.last_imu = self.clock

    # ------------------------------------------------------------ robot I/O
    def _tick(self):
        """Fixed 50 Hz clock, no catch-up burst after a slow cycle (e.g. a PPO update)."""
        self.clock += self.dt
        sleep = self.clock - time.perf_counter()
        if sleep > 0:
            time.sleep(sleep)
        else:
            self.clock = time.perf_counter()

    def _read_imu(self):
        now = time.perf_counter()
        if self.fake_imu:
            return
        reading = self.link.imu()
        if reading is not None:
            self.grav, self.gyro = reading
            self.last_imu = now
            if sp.latest_imu is not None:
                self.orientation.update(sp.latest_imu, self.dt)
        elif now - self.last_imu > IMU_TIMEOUT_S:
            raise RuntimeError("IMU stopped sending")

    def _send(self, target):
        self.q = self.q + np.clip(target - self.q, -self.max_step, self.max_step)
        self.link.send(self.q)
        update_twin(self.twin, self.q, self.dt)

    def _hold_stand(self, seconds):
        stand = self.driver.joint_targets(self.gen.f_stand)
        for _ in range(int(seconds / self.dt)):
            self._send(stand)
            self._tick()
            self._read_imu()

    def _resync(self):
        """After blocking on the keyboard: restart the clock and forget the stale IMU timestamp."""
        self.clock = self.last_imu = time.perf_counter()
        self._read_imu()

    # ------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.episode += 1
        if self.prompt:
            if self.fallen:
                print(">> pick the robot up and put it back on its feet")
            while True:
                cmd = parse_command(input(
                    f"\nepisode {self.episode}: command [w s a d q e, or 'vx vy wz'; Enter = "
                    f"({self.cmd[0]:+.2f}, {self.cmd[1]:+.2f}, {self.cmd[2]:+.2f})], then the robot starts: "),
                    self.cmd)
                if cmd is None:
                    print(">> not understood")
                elif not np.any(np.abs(cmd) > STILL_EPS):
                    print(">> stand is not tuned (the deploy code holds the stand pose); pick a moving command")
                else:
                    self.cmd = cmd
                    break
            self._resync()
        self.fallen = False
        self._hold_stand(STAND_S)
        self.orientation.reset_yaw()

        self.phase = 0.0
        self.prev_action = np.zeros(self.act_dim)
        self.ep_start = self.global_step % self.rollout_steps    # row in the rollout buffer
        self.ep_steps = 0
        self.ep_terms = {}
        self.ep_tilt = 0.0
        print(f">> episode {self.episode}: (vx, vy, wz) = ({self.cmd[0]:+.2f}, {self.cmd[1]:+.2f}, "
              f"{self.cmd[2]:+.2f}), {self.rollout_steps - self.ep_start} steps max")
        return build_obs(self.grav, self.gyro, self.phase, self.cmd, self.prev_action), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if time.perf_counter() - self.clock > 10 * self.dt:      # first step after a PPO update
            self._resync()
        self.phase = (self.phase + self.dt / self.gen.t_stride) % 1.0
        self._send(gait_targets(self.gen, self.driver, self.phase, self.cmd, action))
        self._tick()
        self._read_imu()

        up = -self.grav                                          # world z in the body frame
        s = dict(up=up, v=np.zeros(3), w=self.gyro, h=self.target_height)
        terms = reward_terms(dict(self.w, lin=0.0), self.cmd, action, self.prev_action, s,
                             self.target_height)                # lin: added later from --measure
        terminated = is_fallen(up)
        reward = float(sum(terms.values())) - (self.w["fall"] if terminated else 0.0)

        self.prev_action = action
        self.global_step += 1
        self.ep_steps += 1
        for k, v in terms.items():
            self.ep_terms[k] = self.ep_terms.get(k, 0.0) + v
        self.ep_tilt = max(self.ep_tilt, abs(self.orientation.roll), abs(self.orientation.pitch))
        truncated = not terminated and self.global_step % self.rollout_steps == 0   # episode = rollout
        if terminated or truncated:
            self._end_episode(terminated)
        obs = build_obs(self.grav, self.gyro, self.phase, self.cmd, self.prev_action)
        return obs, reward, terminated, truncated, {"reward_terms": terms}

    def _end_episode(self, fell):
        self.fallen = fell
        if fell:
            print(">> FELL (tilt > 60 deg): servos hold still")       # don't push against the ground
        else:
            self._hold_stand(SETTLE_S)
        means = ", ".join(f"{k} {v / self.ep_steps:+.2f}" for k, v in self.ep_terms.items())
        print(f">> episode {self.episode} done: {self.ep_steps * self.dt:.1f} s, max tilt "
              f"{np.degrees(self.ep_tilt):.0f} deg | per-step reward: {means}")

        v = None
        if self.measure:
            v = self._ask_velocity()
            self._resync()
        self.finished.append(dict(start=self.ep_start, n=self.ep_steps, cmd=self.cmd.copy(), v=v))

    def _ask_velocity(self):
        """Distance walked (tape measure) -> average body velocity (vx, vy), or None to skip."""
        seconds = self.ep_steps * self.dt
        while True:
            text = input(f"   distance walked in {seconds:.1f} s: forward cm (+fwd / -back) and left cm "
                         f"(+left / -right), e.g. '120 -5' [Enter = skip]: ").strip()
            if not text:
                return None
            try:
                fwd, left = (float(x) for x in text.replace(",", " ").split())
            except ValueError:
                print("   two numbers please")
                continue
            v = np.array([fwd, left]) / 100.0 / seconds
            print(f"   -> average (vx, vy) = ({v[0]:+.3f}, {v[1]:+.3f}) m/s, "
                  f"asked ({self.cmd[0]:+.3f}, {self.cmd[1]:+.3f})")
            return v

    def pop_finished(self):
        done, self.finished = self.finished, []
        return done

    def stand_and_close(self):
        try:
            if not self.fallen:
                self._resync()
                self._hold_stand(0.5)
                print(">> stopped in the stand pose")
        finally:
            self.link.close()
            if self.twin is not None:
                self.twin.close()


def make_callback(env, venv, out_path):
    from stable_baselines3.common.callbacks import BaseCallback

    class RealRobotCallback(BaseCallback):
        """Adds the tape-measured lin reward to its episode's buffer rows before the PPO update,
        and saves the fine-tuned model after every update."""

        def __init__(self):
            super().__init__()
            self.rollouts = 0

        def _on_step(self):
            return True

        def _on_rollout_start(self):
            if self.rollouts:                               # the previous rollout's update is done
                save(self.model, venv, out_path)
            self.rollouts += 1

        def _on_rollout_end(self):
            buf = self.model.rollout_buffer
            changed = False
            for ep in env.pop_finished():
                if ep["v"] is None:
                    continue
                lin = env.w["lin"] * np.exp(-float(np.sum((ep["v"] - ep["cmd"][:2]) ** 2)) / 0.005)
                lin_norm = float(venv.normalize_reward(np.array([lin]))[0])   # same scale as the buffer
                buf.rewards[ep["start"]:ep["start"] + ep["n"], 0] += lin_norm
                print(f"   lin reward {lin:.2f} per step added to {ep['n']} steps")
                changed = True
            if changed:
                buf.compute_returns_and_advantage(last_values=self.locals["values"], dones=self.locals["dones"])
            print(">> updating the network (robot keeps standing) ...")

    return RealRobotCallback()


def save(model, venv, out_path):
    model.save(str(out_path))
    venv.save(str(norm_path_for(out_path)))
    print(f">> saved {out_path}.zip")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="model or checkpoint to start from (with or without .zip)")
    parser.add_argument("--gait", choices=list(GAITS), required=True, help="the gait the model was trained with")
    parser.add_argument("--episodes", type=int, default=10, help="episodes (= PPO updates) to run")
    parser.add_argument("--episode-s", type=float, default=10.0, help="seconds per episode / rollout")
    parser.add_argument("--lr", type=float, default=1e-4, help="learning rate (smaller than in sim)")
    parser.add_argument("--epochs", type=int, default=5, help="PPO epochs per update")
    parser.add_argument("--command", default="w", help="first command (w/s/a/d/q/e or 'vx vy wz')")
    parser.add_argument("--measure", action="store_true",
                        help="after each episode, type the distance walked -> lin (velocity) reward")
    parser.add_argument("--port", default=sp.PORT)
    parser.add_argument("--baud", type=int, default=sp.BAUD)
    parser.add_argument("--no-twin", action="store_true", help="don't open the digital twin window")
    parser.add_argument("--dry-run", action="store_true",
                        help="no robot: level fake IMU, no prompts; tests the loop and saving")
    args = parser.parse_args()

    model_path = Path(args.model.removesuffix(".zip"))
    if not model_path.with_suffix(".zip").exists():
        raise SystemExit(f"{model_path}.zip not found")
    norm_path = norm_path_for(model_path)
    if not norm_path.exists():
        raise SystemExit(f"{norm_path} not found (the model's input normalisation)")
    out_path = model_path.with_name(model_path.name + "_finetuned")
    command = parse_command(args.command, None)
    if command is None or not np.any(np.abs(command) > STILL_EPS):
        raise SystemExit(f"--command {args.command!r}: give a moving command")

    import torch

    torch.set_num_threads(1)
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

    if args.dry_run:
        link = DryRunLink()
    else:
        link = SerialLink(args.port, args.baud, want_imu=True)
        if not link.has_imu:
            link.close()
            raise SystemExit("no IMU data: the reward is computed from the IMU, can't fine-tune without it")
    twin = None
    if not args.no_twin:
        from sim.digitaltwin import DigitalTwin
        twin = DigitalTwin()

    rollout_steps = int(round(args.episode_s / sp.CYCLE_TIME))
    env = RealRobotEnv(link, args.gait, rollout_steps, command, measure=args.measure and not args.dry_run,
                       prompt=not args.dry_run, twin=twin)
    venv = VecNormalize.load(str(norm_path), DummyVecEnv([lambda: env]))
    venv.training = False            # keep the sim's normalisation: a few real episodes would skew it

    model = PPO.load(str(model_path), env=venv, device="cpu",
                     n_steps=rollout_steps, batch_size=max(1, rollout_steps // 4),
                     n_epochs=args.epochs, learning_rate=args.lr)
    print(f">> fine-tuning {model_path}.zip (gait {args.gait}) -> {out_path}.zip: {args.episodes} episodes "
          f"of {args.episode_s:.0f} s, lr {args.lr:g}{', measured speed' if env.measure else ''}")
    try:
        model.learn(total_timesteps=args.episodes * rollout_steps,
                    callback=make_callback(env, venv, out_path), reset_num_timesteps=False)
    except KeyboardInterrupt:
        print("\n>> Ctrl+C")
    except (RuntimeError, QuitRequested) as e:
        print(f">> {e} - stopping")
    finally:
        save(model, venv, out_path)
        env.stand_and_close()


if __name__ == "__main__":
    main()
