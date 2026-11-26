"""Entraînement de l'agent Q-learning sur le vrai jeu (sans affichage).

    python train.py                       # 30 000 épisodes, gamma = 0.95
    python train.py --episodes 5000 --gamma 0.5 --sortie results/q_table_g05.json
"""
import argparse
import random
from pathlib import Path

from agent_q import AgentQ
from rl_env import EnvCrossy
from settings import Q_TABLE_FILE

MAX_PAS = 1500                                         # limite de pas : chaque épisode se termine


def entrainer(episodes=30000, alpha=0.1, gamma=0.95, eps_debut=1.0, eps_fin=0.02, graine=0, afficher=True):
    """Boucle de Q-learning du cours. Renvoie l'agent et le score de chaque épisode."""
    random.seed(graine)
    env, agent = EnvCrossy(), AgentQ(alpha, gamma, eps_debut)
    decroissance = (eps_fin / eps_debut) ** (1 / (0.8 * episodes))   # ε atteint eps_fin à 80 % de l'entraînement
    scores = []
    for ep in range(episodes):
        etat = env.reset(graine * 100000 + ep)        # une carte différente à chaque épisode
        for _ in range(MAX_PAS):
            action = agent.choisir(etat)
            suivant, recompense, fini = env.step(action)
            agent.apprendre(etat, action, recompense, suivant, fini)
            etat = suivant
            if fini:
                break
        scores.append(env.score)
        agent.epsilon = max(eps_fin, agent.epsilon * decroissance)
        if afficher and (ep + 1) % 100 == 0:
            moy = sum(scores[-100:]) / 100
            print(f"épisode {ep + 1:5d} | score moyen (100 derniers) {moy:6.1f} | ε = {agent.epsilon:.3f} | états vus {len(agent.q)}")
    return agent, scores


def moyenne_glissante(valeurs, n=100):
    return [sum(valeurs[max(0, i - n + 1):i + 1]) / (i - max(0, i - n + 1) + 1) for i in range(len(valeurs))]


def tracer(scores, chemin, titre):
    """Courbe d'apprentissage : score par épisode + moyenne glissante."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(scores, color="#9ecae1", lw=0.6, label="score de l'épisode")
    ax.plot(moyenne_glissante(scores), color="#08519c", lw=2.2, label="moyenne sur 100 épisodes")
    ax.set(xlabel="épisode", ylabel="rangées traversées", title=titre)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--episodes", type=int, default=30000)
    args.add_argument("--alpha", type=float, default=0.1)
    args.add_argument("--gamma", type=float, default=0.95)
    args.add_argument("--graine", type=int, default=0)
    args.add_argument("--sortie", type=Path, default=Q_TABLE_FILE)
    a = args.parse_args()
    agent, scores = entrainer(a.episodes, a.alpha, a.gamma, graine=a.graine)
    agent.epsilon = 0.0
    agent.sauver(a.sortie)
    tracer(scores, a.sortie.with_name("courbe_" + a.sortie.stem + ".png"),
           f"CrossyQ : apprentissage par Q-learning (α={a.alpha}, γ={a.gamma})")
    print(f"Q-table sauvegardée : {a.sortie} ({len(agent.q)} états)")
