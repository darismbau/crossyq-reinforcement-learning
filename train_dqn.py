"""Entraînement de l'agent DQN sur le vrai jeu (sans affichage).

    python train_dqn.py                    # 1 000 000 de pas (environ 30 min)
    python train_dqn.py --pas 300000 --sortie results/dqn_test.npz
"""
import argparse
import random
from pathlib import Path

import numpy as np

from agent_dqn import AgentDQN, Memoire
from observation import observer, TAILLE
from rl_env import EnvCrossy
from settings import DQN_FILE

MAX_PAS = 1500                                         # limite de pas par partie (comme train.py)
GRAINE_VALIDATION = 3 * 10**9                          # cartes pour garder le meilleur réseau


def jouer_sans_explorer(env, agent, graines):
    """Score moyen du réseau actuel (ε = 0) sur quelques cartes de validation."""
    scores = []
    for g in graines:
        obs = env.reset(g)
        for _ in range(MAX_PAS):
            obs, _, fini = env.step(agent.meilleure_action(obs))
            if fini:
                break
        scores.append(env.score)
    return sum(scores) / len(scores)


def entrainer(pas_total=1_000_000, gamma=0.99, lr=2.5e-4, graine=1, sortie=DQN_FILE):
    random.seed(graine)
    env, agent = EnvCrossy(observer), AgentDQN(TAILLE, gamma=gamma, lr=lr, graine=graine)
    memoire = Memoire(200_000, TAILLE)                 # replay buffer
    pas_exploration = int(0.3 * pas_total)             # ε : 1 -> 0,02 sur les 30 premiers % des pas
    meilleur, historique, scores = -1.0, [], []
    obs, partie, pas_partie = env.reset(graine * 100000), 0, 0
    for pas in range(1, pas_total + 1):
        agent.epsilon = max(0.02, 1 - 0.98 * pas / pas_exploration)
        action = agent.choisir(obs)
        obs2, recompense, fini = env.step(action)
        memoire.ajouter(obs, action, recompense, obs2, float(fini))
        obs, pas_partie = obs2, pas_partie + 1
        if fini or pas_partie >= MAX_PAS:              # nouvelle partie, sur une nouvelle carte
            scores.append(env.score)
            partie, pas_partie = partie + 1, 0
            obs = env.reset(graine * 100000 + partie)
        if memoire.n >= 5000 and pas % 2 == 0:         # on apprend un pas sur deux
            agent.apprendre(memoire)
        if pas % 2000 == 0:                            # target network mis à jour
            agent.cible.copier_depuis(agent.reseau)
        if pas % 50_000 == 0:
            val = jouer_sans_explorer(env, agent, range(GRAINE_VALIDATION, GRAINE_VALIDATION + 40))
            historique.append((pas, float(np.mean(scores[-200:])), val))
            print(f"pas {pas:8d} | parties {partie:6d} | score entraînement {historique[-1][1]:6.1f}"
                  f" | validation (ε=0) {val:6.1f} | ε = {agent.epsilon:.3f}", flush=True)
            if val > meilleur:                         # on garde le meilleur réseau rencontré
                meilleur = val
                agent.sauver(sortie)
            obs, pas_partie = env.reset(graine * 100000 + partie), 0
    return historique


def tracer(historique, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pas, entr, val = zip(*historique)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(pas, entr, color="#9ecae1", lw=2, label="entraînement (avec exploration)")
    ax.plot(pas, val, color="#08519c", lw=2.4, marker="o", ms=3, label="validation, 40 cartes (ε = 0)")
    ax.set(xlabel="pas d'apprentissage", ylabel="rangées traversées", title="CrossyQ : apprentissage du DQN")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--pas", type=int, default=1_000_000)
    args.add_argument("--gamma", type=float, default=0.99)
    args.add_argument("--lr", type=float, default=2.5e-4)
    args.add_argument("--graine", type=int, default=1)
    args.add_argument("--sortie", type=Path, default=DQN_FILE)
    a = args.parse_args()
    h = entrainer(a.pas, a.gamma, a.lr, a.graine, a.sortie)
    tracer(h, a.sortie.with_name("courbe_" + a.sortie.stem + ".png"))
    print(f"Meilleur réseau sauvegardé : {a.sortie}")
