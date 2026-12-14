"""Walking command from the follower (camera process) to the walking controller (sim/rl_deploy.py).

Two separate programs on the Jetson, joined by a tiny UDP message on localhost (no ROS needed):

    follow_live.py --send  --(vx, vy, wz) ~13x/s, UDP 127.0.0.1:5005-->  python -m sim.rl_deploy --follow

The receiver works like the gamepad in sim/gamepad.py (read_command() -> new command or None).
Safety: no message for `timeout_s` (camera program crashed or stopped) -> command (0, 0, 0).
"""
import json
import socket
import time

import numpy as np

PORT = 5005


class CommandSender:
    def __init__(self, host="127.0.0.1", port=PORT):
        self.addr = (host, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, vx, vy, wz, state=""):
        msg = json.dumps({"t": time.time(), "cmd": [round(float(vx), 3), round(float(vy), 3), round(float(wz), 3)],
                          "state": state})
        self.sock.sendto(msg.encode(), self.addr)

    def close(self):
        self.send(0.0, 0.0, 0.0, "stopped")                  # last word: stand still
        self.sock.close()


class CommandReceiver:
    def __init__(self, port=PORT, timeout_s=0.5):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", port))
        self.sock.setblocking(False)
        self.timeout_s = timeout_s
        self.last_rx = None
        self.last = None
        self.state = ""

    def read_command(self):
        """(vx, vy, wz) when the command changed, else None."""
        cmd = None
        while True:                                          # newest message wins
            try:
                data, _ = self.sock.recvfrom(1024)
            except BlockingIOError:
                break
            try:
                msg = json.loads(data)
                cmd = np.array(msg["cmd"], float)
                self.state = msg.get("state", "")
                self.last_rx = time.time()
            except (ValueError, KeyError):
                continue
        if cmd is None and self.last_rx is not None and time.time() - self.last_rx > self.timeout_s:
            cmd = np.zeros(3)                                # follower went quiet -> stop
        if cmd is None:
            return None
        cmd = np.round(cmd, 2)
        if self.last is not None and np.array_equal(cmd, self.last):
            return None
        self.last = cmd
        return cmd

    def close(self):
        self.sock.close()
