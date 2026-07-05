"""
actions.py — decode a policy's action into a legal Orbit Wars move.

Action head (MultiDiscrete): [source_idx, target_idx, fraction_bin]
  source_idx / target_idx  index into the SAME planet rows as features.parse_planets
  fraction_bin             index into features.FRACTIONS (0.0 == pass)

decode_action(...) returns the env action: a list of [from_planet_id, angle, num_ships]
moves. v1 emits at most one move per step (or [] = pass). Illegal picks become a pass,
so an unmasked policy (SB3 v1) still always produces a legal action.

Two engine quirks are handled here:
  * TRIG INVERSION: angle 0 moves Down, not Right. We compensate by emitting
    atan2(dx, dy) instead of atan2(dy, dx). CALIBRATE the sign once (see note).
  * Lead-aiming: targets orbit the sun, so we predict the target's future
    position over the fleet's travel time before computing the heading.

CONFIRM AGAINST SOURCE (orbit_wars.py):
  * fleet_speed() formula (endpoints match the spec; the curve is a guess).
  * SUN center + angular_velocity sign (imported from features; assumed origin).
"""
import math
from .features import FRACTIONS, NEUTRAL_OWNER, SUN, parse_planets

# Lead-aiming controls
USE_LEAD = True
LEAD_ITERS = 3


def fleet_speed(num_ships, ship_speed):
    """
    Spec: '1 ship moves at 1/turn, larger fleets approach this max [shipSpeed]'.
    Guess with correct endpoints: speed(1)=1, speed(inf)->ship_speed.
    TODO: replace with the exact formula from orbit_wars.py.
    """
    n = max(1.0, float(num_ships))
    return max(1.0, ship_speed - (ship_speed - 1.0) / n)


def to_engine_angle(dx, dy):
    """
    Convert a desired world heading (dx, dy) into the angle to PASS to the engine,
    compensating for the documented trig inversion (angle 0 -> Down).
    If the engine computes motion as (dx=sin a, dy=cos a), then a = atan2(dx, dy).

    CALIBRATION: fire one fleet at angle 0 from a known planet, read the fleet's
    (x, y) delta next step, and confirm this mapping; flip a sign if your build
    differs. Wrong here = fleets fly the wrong way, so verify empirically.
    """
    return math.atan2(dx, dy)


def _rotate(x, y, theta, cx, cy):
    """Rotate point (x, y) by theta radians about center (cx, cy)."""
    c, s = math.cos(theta), math.sin(theta)
    rx, ry = x - cx, y - cy
    return cx + rx * c - ry * s, cy + rx * s + ry * c


def aim_angle(src, tgt, num_ships, obs, config):
    sx, sy = src["x"], src["y"]
    tx, ty = tgt["x"], tgt["y"]
    av = float(obs.get("angular_velocity", 0.0) or 0.0)
    speed = fleet_speed(num_ships, float((config or {}).get("shipSpeed", 6.0)))
    cx, cy = SUN

    if USE_LEAD and av != 0.0:
        t = math.hypot(tx - sx, ty - sy) / max(speed, 1e-6)
        for _ in range(LEAD_ITERS):
            px, py = _rotate(tgt["x"], tgt["y"], av * t, cx, cy)
            t = math.hypot(px - sx, py - sy) / max(speed, 1e-6)
        tx, ty = _rotate(tgt["x"], tgt["y"], av * t, cx, cy)

    return to_engine_angle(tx - sx, ty - sy)


def decode_action(action, obs, config):
    """
    Map [source_idx, target_idx, fraction_bin] -> env action (list of moves).
    Returns [] (pass) on any illegal / empty pick.
    """
    src_i, tgt_i, frac_i = int(action[0]), int(action[1]), int(action[2])
    me = int(obs.get("player", 0))
    planets = parse_planets(obs)

    # source must exist, be owned by me, and have ships
    if not (0 <= src_i < len(planets)):
        return []
    src = planets[src_i]
    if src["owner"] != me or src["ships"] < 1.0:
        return []

    # fraction bin (0.0 -> pass)
    frac = FRACTIONS[frac_i] if 0 <= frac_i < len(FRACTIONS) else 0.0
    if frac <= 0.0:
        return []

    # target must exist and differ from source
    if not (0 <= tgt_i < len(planets)):
        return []
    tgt = planets[tgt_i]
    if tgt["id"] == src["id"]:
        return []

    num_ships = int(src["ships"] * frac)
    num_ships = max(1, min(num_ships, int(src["ships"])))
    if num_ships < 1:
        return []

    angle = aim_angle(src, tgt, num_ships, obs, config)
    return [[src["id"], float(angle), int(num_ships)]]


if __name__ == "__main__":
    demo_obs = {
        "player": 0, "step": 10, "angular_velocity": 0.02,
        "planets": [
            [0, 0, 10.0, 0.0, 1.0, 50, 2.0],
            [1, 1, -10.0, 0.0, 1.0, 40, 2.0],
            [2, -1, 0.0, 12.0, 1.0, 10, 1.0],
        ],
        "fleets": [], "comet_planet_ids": [],
    }
    demo_cfg = {"episodeSteps": 500, "shipSpeed": 6.0}

    print("mine->neutral 50%   :", decode_action([0, 2, 2], demo_obs, demo_cfg))
    print("mine->enemy 100%    :", decode_action([0, 1, 4], demo_obs, demo_cfg))
    print("pass (frac 0)       :", decode_action([0, 1, 0], demo_obs, demo_cfg))
    print("illegal src (enemy) :", decode_action([1, 2, 4], demo_obs, demo_cfg))
    print("target == source    :", decode_action([0, 0, 4], demo_obs, demo_cfg))
    print("fleet_speed(1/10/1e6):",
          round(fleet_speed(1, 6), 3), round(fleet_speed(10, 6), 3), round(fleet_speed(1e6, 6), 3))