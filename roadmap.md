Orbit Wars — RL Project Roadmap (2-person)
A staged plan to build an RL agent for the Kaggle Orbit Wars competition. Designed so two people can work in parallel. Commit this file as ROADMAP.md.

TL;DR strategy
Don't start with RL. First build a fast eval harness + a decent heuristic agent. The heuristic is your submission baseline and your RL opponent.
First RL loop = simple: single-agent PPO (your policy as player 0) vs a fixed opponent (heuristic or "starter"). Get a clean win-rate curve before touching self-play.
Then graduate to a custom multi-head policy + self-play league.
Reward design is the whole game. Win/loss alone tends to produce a degenerate "spam fleets forever" policy. Add shaping (production/planet differential) early.
Two known engine bugs must be handled in your action decoder (see §1).

1. Locked facts about the game (confirm in Phase 0, then freeze)
Env: from kaggle_environments import make; env = make("orbit_wars"). 2 or 4 players, continuous 2D space, planets orbiting a sun, real-time-ish (turn-based simulation). Win = final reward 1.
Agent contract: def agent(observation, configuration): return action. Test: env.run([agent, "starter"]); default opponents in env.agents.
Action model: each turn, from your planets you dispatch fleets — pick a source, a target/direction, and how many ships (top agents bin this as a fraction of the planet's ships). Production accrues per planet; combat resolves on arrival.
Engine bugs to code around:
Trig inversion: cos/sin are swapped — angle 0 goes down, not right. Apply a manual swap in your direction encoder/decoder.
"Black hole": hitting a comet that expires the same turn silently deletes your fleet. Prefer to miss expiring comets.
Collision = lowest-ID-first: a fleet on a shared trajectory always hits the lower-internal-ID planet, regardless of distance. Affects targeting.
Reality check on difficulty: a hand-tuned heuristic scores ~1240 ELO and is still mid-pack. RL is how you push past it, but it needs a fast env and careful reward/action design.
Phase 0 task: open orbit_wars.py in the installed kaggle_environments package, and in a notebook print env.specification (and help(make)), to write down the exact observation/configuration/action schema. Do NOT guess field names — capture them in docs/SCHEMA.md.

2. Tech stack & decisions
Compute: Google Colab (Linux + CUDA). Pip-native; keep Colab's GPU torch.
Env package: kaggle-environments>=1.30.1 (pins gymnasium==0.29.0, stable-baselines3==2.1.0, pettingzoo==1.24.0). NumPy must be <2.
First RL engine: Stable-Baselines3 PPO (fast to a working loop).
Production RL engine: custom PyTorch PPO with multi-head action + self-play (SB3's single-agent abstractions get in the way of a league).
Tracking: Weights & Biases (free). Log win-rate, entropy, KL, explained var.
Big files: never commit checkpoints. Use .gitignore + GitHub Releases or a Hugging Face model repo for weights.

3. Repository structure
orbit-wars-rl/
├── environment.yml          # conda (for GPU VMs)
├── requirements.txt         # pip (Colab) — numpy<2 + kaggle-environments
├── README.md
├── ROADMAP.md               # this file
├── docs/
│   └── SCHEMA.md            # exact obs/action/config schema (Phase 0)
├── orbitwars/
│   ├── __init__.py
│   ├── features.py          # obs dict -> fixed-size tensor (+ masks)
│   ├── actions.py           # network output -> game action (handles trig swap)
│   ├── heuristics.py        # rule-based agents (baseline + opponents)
│   ├── wrapper.py           # Gymnasium single-agent self-play wrapper
│   ├── policy.py            # multi-head actor-critic network
│   └── league.py            # opponent pool / self-play sampling
├── train/
│   ├── train_sb3.py         # Phase 4: quick PPO vs fixed opponent
│   ├── train_selfplay.py    # Phase 5: custom PPO + league
│   └── config.yaml          # hyperparameters
├── eval/
│   └── arena.py             # round-robin win-rate / ELO vs a set of agents
├── submission/
│   └── agent.py             # self-contained inference agent (numpy+torch only)
└── tests/
    └── test_roundtrip.py    # features->action decode is valid; env runs a game


4. Phase plan
Each phase lists Goal → Tasks → Owner → Done when. Owners: A and B (swap as you like).
Phase 0 — Recon (both, ~half a day)
Goal: know the exact schema and rules; agree on the plan.
Tasks: read orbit_wars.py; print env.specification; write docs/SCHEMA.md; watch a rendered replay (env.render(mode="ipython")); skim the official 101 notebook and the competition discussion.
Done when: SCHEMA.md exists and both of you can describe a legal action.
Phase 1 — Repo & env (A)
Goal: reproducible setup, green smoke test, repo pushed.
Tasks: create GitHub repo; add environment.yml, requirements.txt, .gitignore (ignore *.zip, wandb/, checkpoints/, *.pt), README. Set up Colab bootstrap cell. Protect main, work via PRs.
Done when: a fresh Colab runs the smoke test below and CI (optional) passes.
# requirements.txt (Colab-friendly)
numpy<2
kaggle-environments>=1.30.1
kaggle
wandb

# Colab cell 1: install, then RESTART RUNTIME (numpy downgrade requires it)
!pip install -q -r requirements.txt
# Colab cell 2 (after restart): smoke test
from kaggle_environments import make
env = make("orbit_wars")
print(env.agents)                 # available default opponents
print(env.run(["starter", "starter"])[-1][0].reward)  # 1 / -1 / 0

Phase 2 — Heuristic baseline + arena (B, parallel with P1)
Goal: a non-trivial scripted agent and a way to measure agents objectively.
Tasks: implement orbitwars/heuristics.py (start: nearest-undefended-planet sniper with surplus-only dispatch; add a "keep_needed" garrison estimate). Implement eval/arena.py: run N games per pairing, return win-rates + a simple Elo. Make heuristic also runnable as a submission/agent.py to get a real leaderboard number.
Done when: arena.py reports your heuristic beating "starter" >60% and you have a baseline leaderboard score.
Phase 3 — Features, actions, gym wrapper (A: wrapper/actions, B: features)
Goal: turn the game into a single-agent Gym env you can train on.
Tasks:
features.py: encode planets (owner one-hot, ships, production, x/y, orbit phase, radius) and in-flight fleets into a fixed-size, padded tensor with a validity mask. Normalize everything.
actions.py: map network output → legal game action. Multi-head: source planet (masked to your planets), target (masked to valid targets), fleet fraction bin. Apply the trig swap here. Provide decode_action() and a legal_action_mask().
wrapper.py: a gymnasium.Env controlling player 0; the opponent is a fixed callable. Step manually:
# orbitwars/wrapper.py (sketch)
import gymnasium as gym
from kaggle_environments import make
from .features import build_features, obs_space
from .actions import decode_action, action_space

class OrbitWarsEnv(gym.Env):
    def __init__(self, opponent="starter"):
        self.kenv = make("orbit_wars")
        self.opponent = self.kenv.agents[opponent] if isinstance(opponent, str) else opponent
        self.observation_space = obs_space()
        self.action_space = action_space()

    def reset(self, *, seed=None, options=None):
        self.state = self.kenv.reset(num_agents=2)
        self.config = self.kenv.configuration
        return build_features(self.state[0].observation, self.config), {}

    def step(self, action):
        my_action  = decode_action(action, self.state[0].observation, self.config)
        opp_action = self.opponent(self.state[1].observation, self.config)
        self.state = self.kenv.step([my_action, opp_action])
        done   = self.state[0].status != "ACTIVE"
        reward = self._reward(done)          # see Phase 4
        obs    = build_features(self.state[0].observation, self.config)
        return obs, reward, done, False, {}

Done when: tests/test_roundtrip.py shows a random policy plays full games through the wrapper with only legal actions.
Phase 4 — First training loop: PPO vs fixed opponent (A)
Goal: a learning curve that beats the heuristic.
Tasks: train/train_sb3.py with SB3 PPO over N vectorized OrbitWarsEnv instances (opponent = heuristic). Reward = win/loss + dense shaping: r_t = Δ(my_production − opp_production) (or Δplanets owned), plus terminal ±1. This directly counters the "spam fleets" failure mode. Log to W&B.
Done when: trained policy beats the Phase-2 heuristic >55% in arena.py.
# train/train_sb3.py (sketch)
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from orbitwars.wrapper import OrbitWarsEnv
from orbitwars.heuristics import sniper

venv = SubprocVecEnv([lambda: OrbitWarsEnv(opponent=sniper) for _ in range(8)])
model = PPO("MlpPolicy", venv, n_steps=512, batch_size=2048, ent_coef=0.01,
            gamma=0.997, gae_lambda=0.95, verbose=1)
model.learn(total_timesteps=5_000_000)
model.save("checkpoints/ppo_vs_sniper")

Phase 5 — Custom policy + self-play league (A: training, B: league/eval)
Goal: push past scripted opponents via self-play.
Tasks:
policy.py: actor-critic with a shared encoder (set/attention over planets, Lux-AI-style) and separate heads (source, target, fraction) with action masking; softmax at train, argmax at inference.
league.py: maintain a pool of frozen policy snapshots; sample opponents (start uniform, move to prioritized/PFSP weighted by win-rate). Add a fresh snapshot every K updates.
train_selfplay.py: custom PPO (rollouts → GAE → clipped update) where the opponent is sampled from the league each episode. Keep the learner's opponent frozen per rollout for stability.
Stability tips: start self-play vs a fixed strong heuristic, mix in snapshots gradually; cap KL; keep entropy bonus up early; evaluate vs a held-out set, not just the current opponent, to detect cycling.
Done when: the league's newest policy beats all earlier snapshots and the heuristic, with a rising held-out win-rate.
Phase 6 — Package & submit (B)
Goal: a self-contained submission/agent.py that runs in Kaggle's runtime.
Tasks: export weights; write inference agent importing only numpy + torch (no training deps); reuse features.py/actions.py logic inlined or vendored; re-apply the trig swap and comet rule in the decoder; validate env.run([agent, "starter"]); submit (Kaggle CLI or notebook). Record score.
Done when: submission scores above your heuristic baseline on the leaderboard.
# submission/agent.py (sketch — must be self-contained)
import numpy as np, torch
_POLICY = torch.jit.load("policy.ts")   # or rebuild + load_state_dict
_POLICY.eval()

def agent(observation, configuration):
    feats, mask = _build_features(observation, configuration)
    with torch.no_grad():
        logits = _POLICY(torch.as_tensor(feats)[None])
    return _decode_action(logits, mask, observation, configuration)  # trig swap here

Phase 7 — Iterate / advanced (both)
Faster env for higher steps/sec: vectorized or JAX reimplementation of the game (top competitors rewrote it; biggest single lever on iteration speed).
Seeding: behaviour-clone the heuristic to warm-start the policy.
Ablations: reward shaping variants, action-space granularity, encoder type.
4-player variant (focus-fire weakest opponent) once 1v1 is solid.

5. Two-person split (suggested)
Track
Owner
Phases
Infra, wrapper, training engine, policy
A
1, 3 (wrapper/actions), 4, 5 (training)
Heuristics, features, arena/eval, league, submission
B
2, 3 (features), 5 (league), 6
Schema recon, design reviews, ablations
both
0, 7

Interfaces to agree on before splitting (so you can work independently): build_features(obs, config) -> (tensor, mask), decode_action(net_out, obs, config) -> game_action, and the agent callable signature agent(obs, config).

6. Git / collaboration workflow
main protected; feature branches feat/<name>; PR + 1 review to merge.
Small PRs. Keep orbitwars/ interfaces stable; coordinate changes to features.py/actions.py (both tracks depend on them).
Pin seeds; log every run to a shared W&B project with the git SHA.
.gitignore: wandb/, checkpoints/, *.pt, *.ts, *.zip, .ipynb_checkpoints/.
Weights → GitHub Release or a shared HF model repo, referenced by URL/sha.

7. Pitfalls checklist (revisit each phase)
[ ] NumPy stayed <2? (else gymnasium/SB3 break at runtime)
[ ] Trig swap applied in the action decoder?
[ ] Not dispatching fleets into expiring comets?
[ ] Action masking prevents illegal moves (no source you don't own)?
[ ] Reward shaped beyond pure win/loss (avoids "spam fleets")?
[ ] Eval uses a held-out opponent set, not just the training opponent?
[ ] Submission imports only numpy/torch and runs env.run([agent,"starter"])?

