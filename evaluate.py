"""Compare les agents sur les MÊMES cartes (jamais vues à l'entraînement) :
aléatoire, agent à règles écrites à la main, Q-learning (Q-table), DQN et PPO (réseaux), sans exploration.

    python evaluate.py --parties 200
    python evaluate.py --parties 50 --plan    # ajoute l'agent model-based (lent : environ 30 ms par décision)
"""
import argparse
import random
import statistics
from pathlib import Path

from agent_dqn import AgentDQN
from agent_ppo import AgentPPO
from agent_q import AgentQ, ACTIONS
from observation import observer
from planificateur import Planificateur
from rl_env import EnvCrossy
from settings import Q_TABLE_FILE, DQN_FILE, PPO_FILE
from train import MAX_PAS

GRAINE_TEST = 10**9                                    # cartes de test distinctes de celles d'entraînement


def jouer(env, choisir, graine):
    """Joue une partie complète et renvoie le score (rangées traversées)."""
    etat = env.reset(graine)
    for _ in range(MAX_PAS):
        etat, _, fini = env.step(choisir(etat))
        if fini:
            break
    return env.score


def evaluer(parties=100, q_table=Q_TABLE_FILE, dqn=DQN_FILE, ppo=PPO_FILE, plan=False):
    random.seed(0)
    env = EnvCrossy()                                  # état discret pour la Q-table
    env_dqn = EnvCrossy(observer)                      # observation riche pour le réseau
    agent = AgentQ.charger(q_table)
    reseau = AgentDQN.charger(dqn)
    regles = env.jeu.ai

    def choisir_regles(_):
        coup = regles.choose_action(env.jeu)
        return ACTIONS.index(coup)                     # None = attendre

    agents = {"aléatoire": lambda _: random.randrange(len(ACTIONS)),
              "règles (à la main)": choisir_regles,
              "Q-learning": agent.meilleure_action}
    res = {nom: [jouer(env, choisir, GRAINE_TEST + i) for i in range(parties)] for nom, choisir in agents.items()}
    res["DQN"] = [jouer(env_dqn, reseau.meilleure_action, GRAINE_TEST + i) for i in range(parties)]
    if ppo.exists():                                   # PPO : même observation que le DQN
        policy = AgentPPO.charger(ppo)
        res["PPO"] = [jouer(env_dqn, policy.meilleure_action, GRAINE_TEST + i) for i in range(parties)]
    if plan:                                           # model-based : simule l'avenir sur des copies du jeu
        planif = Planificateur(reseau)
        res["DQN + simulation"] = [jouer(env_dqn, lambda _: planif.choisir(env_dqn.jeu)[0], GRAINE_TEST + i)
                                   for i in range(parties)]
    return res


def tracer(resultats, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    noms = list(resultats)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.boxplot([resultats[n] for n in noms], showmeans=True)
    ax.set_xticks(range(1, len(noms) + 1), noms)
    ax.set(ylabel="rangées traversées", title=f"Score sur {len(resultats[noms[0]])} cartes de test")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--parties", type=int, default=200)
    args.add_argument("--q_table", type=Path, default=Q_TABLE_FILE)
    args.add_argument("--dqn", type=Path, default=DQN_FILE)
    args.add_argument("--ppo", type=Path, default=PPO_FILE)
    args.add_argument("--plan", action="store_true", help="ajoute l'agent model-based (lent)")
    a = args.parse_args()
    res = evaluer(a.parties, a.q_table, a.dqn, a.ppo, a.plan)
    print(f"{'agent':20s} {'moyenne':>8s} {'médiane':>8s} {'max':>5s}")
    for nom, s in res.items():
        print(f"{nom:20s} {statistics.mean(s):8.1f} {statistics.median(s):8.1f} {max(s):5d}")
    nom = "comparaison_avec_plan.png" if a.plan else "comparaison_agents.png"                 # ne pas écraser la figure à 200 cartes
    tracer(res, a.q_table.with_name(nom if a.q_table == Q_TABLE_FILE else "comparaison_" + a.q_table.stem + ".png"))
