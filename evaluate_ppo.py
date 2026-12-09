"""Compare PPO, DQN et Q-table sur les MÊMES cartes de test (mêmes graines qu'evaluate.py).

    python evaluate_ppo.py                  # 200 cartes
    python evaluate_ppo.py --parties 50
"""
import argparse
import random
import statistics as st
from pathlib import Path

from agent_dqn import AgentDQN
from agent_ppo import AgentPPO, PPO_FILE
from agent_q import AgentQ
from observation import observer
from planificateur import Planificateur
from settings import PPO_HORIZON, PPO_NOEUDS
from rl_env import EnvCrossy
from settings import DQN_FILE, Q_TABLE_FILE
from train import MAX_PAS


def jouer(env, choisir, graine, max_pas=MAX_PAS):
    etat = env.reset(graine)
    for _ in range(max_pas):
        agir = choisir.choisir if hasattr(choisir, "choisir") else choisir       # planificateur : il lit le jeu, pas l'état
        etat, _, fini = env.step(agir(env.jeu) if hasattr(choisir, "choisir") else agir(etat))
        if fini:
            break
    return env.score


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--parties", type=int, default=200)
    args.add_argument("--ppo", type=Path, default=PPO_FILE)
    args.add_argument("--plan", action="store_true", help="ajoute PPO + calcul à l'avance (plus lent : ~30 ms par décision)")
    args.add_argument("--max_pas", type=int, default=MAX_PAS, help="plafond de pas par partie (utile avec --plan)")
    a = args.parse_args()
    random.seed(0)
    candidats = []
    if Path(Q_TABLE_FILE).exists():
        q = AgentQ.charger(Q_TABLE_FILE)
        candidats.append(("Q-learning", EnvCrossy(), q.meilleure_action))
    if Path(DQN_FILE).exists():
        d = AgentDQN.charger(DQN_FILE)
        candidats.append(("DQN", EnvCrossy(observer), d.meilleure_action))
    if a.ppo.exists():
        p = AgentPPO.charger(a.ppo)
        candidats.append(("PPO", EnvCrossy(observer), p.meilleure_action))
        if a.plan:
            plan = Planificateur(p, PPO_HORIZON, PPO_NOEUDS)
            candidats.append(("PPO + plan", EnvCrossy(observer), plan))
    print(f"{'agent':<12}{'moyenne':>9}{'médiane':>9}{'max':>6}   (niveaux = rangées / 25)")
    for nom, env, choisir in candidats:
        s = [jouer(env, choisir, 10**9 + i, a.max_pas) for i in range(a.parties)]
        print(f"{nom:<12}{st.mean(s):>9.1f}{st.median(s):>9.1f}{max(s):>6}   niveau moyen {1 + st.mean(s) // 25:.1f}")
