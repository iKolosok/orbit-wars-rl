"""
arena.py — objective evaluation for Orbit Wars agents.

Win-rate is the only signal you can trust that an agent (heuristic or RL) is
actually good, so this is as important as the agents themselves.

An "agent" here is anything env.run accepts: a function object, a builtin name
like "starter"/"random", or a path to an agent file.

  play_match(a, b, n_games)        -> head-to-head record + a's win-rate
  evaluate_vs_baseline(a, base)    -> convenience wrapper vs a builtin/opponent
  round_robin({name: agent})       -> win-rate matrix + simple Elo ratings

Sides are swapped every other game so the result isn't biased by whoever plays
player 0 (map/turn-order advantage). Seeds are varied per game for coverage.

kaggle_environments is imported lazily inside the functions so this file can be
inspected/imported without the env installed; you DO need it installed to run.
"""


def play_match(agent_a, agent_b, n_games=20, base_seed=0, swap_sides=True, config=None):
    """Play n_games of agent_a vs agent_b. Returns a dict with the record."""
    from kaggle_environments import make

    wins_a = wins_b = draws = errors = 0
    for g in range(n_games):
        cfg = dict(config or {})
        cfg["seed"] = base_seed + g
        env = make("orbit_wars", configuration=cfg)

        if swap_sides and g % 2 == 1:
            order, a_idx = [agent_b, agent_a], 1     # a plays player 1
        else:
            order, a_idx = [agent_a, agent_b], 0     # a plays player 0

        env.run(order)
        final = env.steps[-1]
        ra = final[a_idx].reward or 0
        rb = final[1 - a_idx].reward or 0

        # flag games where a side errored/timed out (reward stays None-ish / status bad)
        if any(s.status not in ("DONE", "ACTIVE") for s in final):
            errors += 1

        if ra > rb:
            wins_a += 1
        elif rb > ra:
            wins_b += 1
        else:
            draws += 1

    total = max(1, n_games)
    return {
        "games": n_games,
        "wins_a": wins_a, "wins_b": wins_b, "draws": draws, "errors": errors,
        "winrate_a": (wins_a + 0.5 * draws) / total,
    }


def evaluate_vs_baseline(agent, baseline="starter", n_games=20, base_seed=0, config=None):
    """Quick 'how good is this agent vs a fixed opponent' check."""
    res = play_match(agent, baseline, n_games=n_games, base_seed=base_seed, config=config)
    print(f"vs {baseline!r}: winrate={res['winrate_a']:.2%}  "
          f"(W{res['wins_a']}/L{res['wins_b']}/D{res['draws']}, errors={res['errors']})")
    return res


def _elo_update(ra, rb, score_a, k=32):
    ea = 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))
    return ra + k * (score_a - ea), rb + k * ((1.0 - score_a) - (1.0 - ea))


def round_robin(agents, n_games=10, base_seed=0, k=32, config=None):
    """
    agents: dict {name: agent_spec}. Plays every unordered pair.
    Returns {"winrate": {a: {b: wr}}, "elo": {name: rating}}.
    """
    names = list(agents)
    winrate = {a: {} for a in names}
    elo = {a: 1200.0 for a in names}

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            res = play_match(agents[a], agents[b], n_games=n_games,
                             base_seed=base_seed, config=config)
            wr = res["winrate_a"]
            winrate[a][b] = wr
            winrate[b][a] = 1.0 - wr
            # one aggregate Elo nudge per pairing, weighted by the season score
            elo[a], elo[b] = _elo_update(elo[a], elo[b], wr, k=k)
            print(f"{a:>16} vs {b:<16} : {wr:.2%}  "
                  f"(W{res['wins_a']}/L{res['wins_b']}/D{res['draws']})")

    print("\nElo:")
    for name in sorted(elo, key=elo.get, reverse=True):
        print(f"  {name:>16} : {elo[name]:7.1f}")
    return {"winrate": winrate, "elo": elo}


if __name__ == "__main__":
    # Requires kaggle_environments installed (Colab). Example usage:
    from orbitwars.heuristics import sniper, make_sniper

    evaluate_vs_baseline(sniper, baseline="starter", n_games=20)

    round_robin({
        "sniper":        sniper,
        "sniper_greedy": make_sniper(garrison_frac=0.1, capture_margin=1),
        "starter":       "starter",
        "random":        "random",
    }, n_games=10)