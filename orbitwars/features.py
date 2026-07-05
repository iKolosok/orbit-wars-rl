"""
features.py — turn an Orbit Wars observation into a fixed-size tensor (+ masks).

Schema (from env.specification, version 1.0.9):
  observation.planets : [id, owner, x, y, radius, ships, production]
  observation.fleets  : [id, owner, x, y, angle, from_planet_id, ships]
  observation.player  : my player id (0..3)
  observation.angular_velocity : planet rotation (rad/turn) about the sun
  observation.comet_planet_ids : planet ids that are (temporary) comets
  observation.step, observation.remainingOverageTime
  configuration.episodeSteps, configuration.shipSpeed

Everything is parsed in the SAME planet order here and in actions.py, so the
action head's source/target *indices* line up with the rows in this tensor.

CONFIRM AGAINST SOURCE (orbit_wars.py) — left as TODOs:
  * NEUTRAL_OWNER sentinel (assumed -1).
  * SUN position / rotation center (assumed origin (0, 0)).
These only affect normalization niceties and lead-aiming, not legality.
"""
import math
import numpy as np

# ----------------------------------------------------------------------------
# Constants (shared with actions.py)
# ----------------------------------------------------------------------------
MAX_PLANETS = 32          # pad/truncate planets (incl. comets) to this many rows
MAX_FLEETS  = 64          # pad/truncate in-flight fleets to this many rows
FRACTIONS   = (0.0, 0.25, 0.5, 0.75, 1.0)   # ships-to-send bins; 0.0 == "pass"
N_FRAC      = len(FRACTIONS)
NEUTRAL_OWNER = -1        # TODO confirm in orbit_wars.py
SUN = (0.0, 0.0)          # TODO confirm rotation center in orbit_wars.py

PLANET_FEATS = 13
FLEET_FEATS  = 8
GLOBAL_FEATS = 10
OBS_DIM = GLOBAL_FEATS + MAX_PLANETS * PLANET_FEATS + MAX_FLEETS * FLEET_FEATS

_EPS = 1e-6


# ----------------------------------------------------------------------------
# Parsing — single source of truth for row order (reused by actions.py)
# ----------------------------------------------------------------------------
def parse_planets(obs):
    """Return planets as a list of dicts, in observation order, capped at MAX_PLANETS."""
    comet_ids = set(obs.get("comet_planet_ids") or [])
    rows = []
    for p in (obs.get("planets") or [])[:MAX_PLANETS]:
        pid, owner, x, y, radius, ships, prod = p[0], p[1], p[2], p[3], p[4], p[5], p[6]
        rows.append({
            "id": int(pid), "owner": int(owner),
            "x": float(x), "y": float(y), "radius": float(radius),
            "ships": float(ships), "prod": float(prod),
            "comet": int(pid) in comet_ids,
        })
    return rows


def parse_fleets(obs):
    """Return fleets as a list of dicts, in observation order, capped at MAX_FLEETS."""
    rows = []
    for f in (obs.get("fleets") or [])[:MAX_FLEETS]:
        fid, owner, x, y, angle, from_id, ships = f[0], f[1], f[2], f[3], f[4], f[5], f[6]
        rows.append({
            "id": int(fid), "owner": int(owner),
            "x": float(x), "y": float(y), "angle": float(angle),
            "from": int(from_id), "ships": float(ships),
        })
    return rows


def _scale(planets, fleets):
    """Characteristic map scale (max distance from origin) for position normalization."""
    m = 1.0
    for r in planets:
        m = max(m, abs(r["x"]), abs(r["y"]), math.hypot(r["x"], r["y"]))
    for r in fleets:
        m = max(m, abs(r["x"]), abs(r["y"]))
    return m


# ----------------------------------------------------------------------------
# Encoding
# ----------------------------------------------------------------------------
def build_features(obs, config):
    """
    Returns (vec, aux):
      vec : np.float32, shape (OBS_DIM,)  -- flat input for an MLP policy
      aux : dict with action masks + parsed rows, e.g.
            {"source_mask": bool[MAX_PLANETS],  # planets you own with >=1 ship
             "target_mask": bool[MAX_PLANETS],  # any real (non-pad) planet
             "planets": [...], "fleets": [...], "scale": float}
    The masks are for a maskable policy (Phase 5). The SB3 v1 loop can ignore
    them; actions.decode_action() falls back to a no-op on illegal picks.
    """
    me = int(obs.get("player", 0))
    planets = parse_planets(obs)
    fleets = parse_fleets(obs)
    scale = _scale(planets, fleets)
    sx, sy = SUN

    # --- aggregate stats for the global block ---
    n = max(1, len(planets))
    mine = [p for p in planets if p["owner"] == me]
    enemy = [p for p in planets if p["owner"] != me and p["owner"] != NEUTRAL_OWNER]
    neutral = [p for p in planets if p["owner"] == NEUTRAL_OWNER]
    my_ships = sum(p["ships"] for p in mine)
    en_ships = sum(p["ships"] for p in enemy)
    my_prod = sum(p["prod"] for p in mine)
    en_prod = sum(p["prod"] for p in enemy)

    episode_steps = float((config or {}).get("episodeSteps", 500))
    step = float(obs.get("step", 0))
    av = float(obs.get("angular_velocity", 0.0) or 0.0)
    overage = float(obs.get("remainingOverageTime", 60.0))

    g = np.array([
        step / max(episode_steps, 1.0),
        math.tanh(av * 10.0),
        len(mine) / n,
        len(enemy) / n,
        len(neutral) / n,
        my_ships / (my_ships + en_ships + _EPS),
        my_prod / (my_prod + en_prod + _EPS),
        math.tanh(my_ships / 50.0),
        math.tanh(en_ships / 50.0),
        min(overage / 60.0, 2.0),
    ], dtype=np.float32)

    # --- per-planet block ---
    P = np.zeros((MAX_PLANETS, PLANET_FEATS), dtype=np.float32)
    source_mask = np.zeros(MAX_PLANETS, dtype=bool)
    target_mask = np.zeros(MAX_PLANETS, dtype=bool)
    for i, p in enumerate(planets):
        dx, dy = p["x"] - sx, p["y"] - sy
        orb_r = math.hypot(dx, dy)
        ang = math.atan2(dy, dx)
        is_mine = float(p["owner"] == me)
        is_enemy = float(p["owner"] != me and p["owner"] != NEUTRAL_OWNER)
        is_neutral = float(p["owner"] == NEUTRAL_OWNER)
        P[i] = [
            1.0,                          # valid
            is_mine, is_enemy, is_neutral,
            float(p["comet"]),
            math.tanh(p["ships"] / 50.0),
            math.tanh(p["prod"] / 5.0),
            p["radius"] / scale,
            p["x"] / scale, p["y"] / scale,
            orb_r / scale,
            math.cos(ang), math.sin(ang),
        ]
        target_mask[i] = True
        if is_mine and p["ships"] >= 1.0:
            source_mask[i] = True

    # --- per-fleet block ---
    F = np.zeros((MAX_FLEETS, FLEET_FEATS), dtype=np.float32)
    for i, f in enumerate(fleets):
        F[i] = [
            1.0,                          # valid
            float(f["owner"] == me),
            float(f["owner"] != me),
            f["x"] / scale, f["y"] / scale,
            math.cos(f["angle"]), math.sin(f["angle"]),
            math.tanh(f["ships"] / 50.0),
        ]

    vec = np.concatenate([g, P.reshape(-1), F.reshape(-1)]).astype(np.float32)
    vec = np.clip(vec, -10.0, 10.0)
    aux = {
        "source_mask": source_mask,
        "target_mask": target_mask,
        "planets": planets,
        "fleets": fleets,
        "scale": scale,
    }
    return vec, aux


# ----------------------------------------------------------------------------
# Gym spaces (gymnasium imported lazily so this module is usable without it)
# ----------------------------------------------------------------------------
def obs_space():
    from gymnasium.spaces import Box
    return Box(low=-10.0, high=10.0, shape=(OBS_DIM,), dtype=np.float32)


def action_space():
    """[source_planet_index, target_planet_index, fraction_bin]."""
    from gymnasium.spaces import MultiDiscrete
    return MultiDiscrete([MAX_PLANETS, MAX_PLANETS, N_FRAC])


if __name__ == "__main__":
    demo_obs = {
        "player": 0, "step": 10, "angular_velocity": 0.02,
        "remainingOverageTime": 60,
        "planets": [
            [0, 0, 10.0, 0.0, 1.0, 50, 2.0],    # mine
            [1, 1, -10.0, 0.0, 1.0, 40, 2.0],   # enemy
            [2, -1, 0.0, 12.0, 1.0, 10, 1.0],   # neutral
        ],
        "fleets": [[0, 0, 5.0, 0.0, 0.3, 0, 20]],
        "comet_planet_ids": [], "comets": [],
    }
    demo_cfg = {"episodeSteps": 500, "shipSpeed": 6.0}
    v, a = build_features(demo_obs, demo_cfg)
    print("OBS_DIM         :", OBS_DIM)
    print("vec shape       :", v.shape, "dtype", v.dtype)
    print("finite          :", bool(np.isfinite(v).all()))
    print("source_mask[:4] :", a["source_mask"][:4])
    print("target_mask[:4] :", a["target_mask"][:4])