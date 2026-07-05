"""
heuristics.py — rule-based agents for Orbit Wars.

These serve three jobs:
  1. A real baseline you can submit for a leaderboard number.
  2. A fixed opponent to train the first RL loop against (Phase 4).
  3. A yardstick in the arena to detect whether RL is improving.

The flagship is a "sniper": each planet with spare ships sends a fleet to the
best value-for-cost target, sized to *just* capture it (not a wasteful all-in).
Sending just-enough is deliberate — it's efficient play AND avoids modelling the
degenerate "spam every ship" behaviour we want RL to beat.

Reuses parse_planets + aim_angle from the package, so the trig-inversion swap
and lead-aiming are identical to the RL action decoder.
"""
import math
from .features import parse_planets, NEUTRAL_OWNER
from .actions import aim_angle, fleet_speed


def _dist(a, b):
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def make_sniper(garrison_frac=0.25, min_garrison=3, capture_margin=2,
                dist_weight=0.02, enemy_bonus=1.5, avoid_comets=True):
    """
    Build a sniper agent with tunable behaviour.

      garrison_frac / min_garrison : ships kept home = max(min_garrison, frac*ships)
      capture_margin               : extra ships beyond the estimated defenders
      dist_weight                  : how much distance penalizes a target's score
      enemy_bonus                  : multiplier on enemy-planet value vs neutral
      avoid_comets                 : skip comet targets (the black-hole delete bug)
    """
    def agent(observation, configuration):
        me = int(observation.get("player", 0))
        planets = parse_planets(observation)
        ship_speed = float((configuration or {}).get("shipSpeed", 6.0))

        mine = [p for p in planets if p["owner"] == me]
        targets = [p for p in planets if p["owner"] != me]
        if avoid_comets:
            targets = [p for p in targets if not p["comet"]]

        moves = []
        for src in mine:
            garrison = max(min_garrison, int(src["ships"] * garrison_frac))
            surplus = int(src["ships"]) - garrison
            if surplus < 1:
                continue

            best, best_score, best_needed = None, -1.0, 0
            for tgt in targets:
                if tgt["id"] == src["id"]:
                    continue
                dist = _dist(src, tgt)
                eta = dist / fleet_speed(surplus, ship_speed)

                # enemy planets keep producing during the flight; neutrals don't
                defenders = tgt["ships"]
                if tgt["owner"] != NEUTRAL_OWNER:
                    defenders += tgt["prod"] * eta
                needed = int(math.ceil(defenders + capture_margin))
                if needed > surplus:
                    continue

                value = tgt["prod"] * (enemy_bonus if tgt["owner"] != NEUTRAL_OWNER else 1.0)
                score = value / (needed + dist_weight * dist + 1e-6)
                if score > best_score:
                    best, best_score, best_needed = tgt, score, needed

            if best is not None:
                num = max(1, min(best_needed, surplus))
                angle = aim_angle(src, best, num, observation, configuration)
                moves.append([src["id"], float(angle), int(num)])

        return moves

    return agent


# Ready-to-use defaults
sniper = make_sniper()


def agent(observation, configuration):
    """Default heuristic entry point (usable directly in env.run([agent, ...]))."""
    return sniper(observation, configuration)


if __name__ == "__main__":
    demo_obs = {
        "player": 0, "step": 5, "angular_velocity": 0.0,
        "planets": [
            [0, 0, 10.0, 0.0, 1.0, 30, 2.0],    # mine, 30 ships
            [1, 1, -10.0, 0.0, 1.0, 8, 3.0],    # enemy, 8 ships, prod 3
            [2, -1, 0.0, 10.0, 1.0, 5, 1.0],    # neutral, 5 ships
            [3, -1, 0.0, -10.0, 1.0, 50, 5.0],  # neutral, too well defended
        ],
        "fleets": [], "comet_planet_ids": [],
    }
    demo_cfg = {"episodeSteps": 500, "shipSpeed": 6.0}
    print("moves:", agent(demo_obs, demo_cfg))

    # add a second owned planet -> expect up to two moves
    demo_obs["planets"].append([4, 0, 0.0, 20.0, 1.0, 20, 2.0])
    print("moves (2 sources):", agent(demo_obs, demo_cfg))