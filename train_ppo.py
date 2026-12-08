"""Entraînement de l'agent PPO sur le vrai jeu (sans affichage).

    python train_ppo.py                    # 3 millions de pas
    python train_ppo.py --pas 1000000 --sortie results/ppo_test.npz
"""
import argparse
import random
from pathlib import Path

import numpy as np

from agent_ppo import AgentPPO
from observation import observer, TAILLE
from rl_env import EnvCrossy
from settings import PPO_FILE
from train_dqn import jouer_sans_explorer, GRAINE_VALIDATION, MAX_PAS

PAS_PAR_COLLECTE = 4096                                # on joue 4096 pas, puis une mise à jour PPO
ECHELLE_REWARD = 0.1                                   # +1 / -10 deviennent +0,1 / -1 pour le critique


def entrainer(pas_total=3_000_000, lr=2.5e-4, entropie=0.003, graine=3, sortie=PPO_FILE):
    random.seed(graine)
    env, agent = EnvCrossy(observer), AgentPPO(TAILLE, lr=lr, entropie=entropie, graine=graine)
    n = PAS_PAR_COLLECTE
    S, S2 = np.zeros((n, TAILLE), np.float32), np.zeros((n, TAILLE), np.float32)
    A, LOGP, R, FINI, COUPE = (np.zeros(n, t) for t in (np.int64, np.float32, np.float32, np.float32, np.float32))
    meilleur, historique, scores = -1.0, [], []
    obs, partie, pas_partie, prochaine_validation = env.reset(graine * 100000), 0, 0, 100_000
    for collecte in range(pas_total // n):
        agent.lr = lr * (1 - collecte / (pas_total // n))   # learning rate qui baisse jusqu'à 0 : stabilise la fin
        for i in range(n):                             # 1. jouer avec la policy actuelle
            a, logp = agent.choisir(obs)
            obs2, r, fini = env.step(a)
            pas_partie += 1
            coupe = fini or pas_partie >= MAX_PAS or i == n - 1
            S[i], A[i], LOGP[i], R[i], S2[i], FINI[i], COUPE[i] = obs, a, logp, r * ECHELLE_REWARD, obs2, fini, coupe
            obs = obs2
            if fini or pas_partie >= MAX_PAS:          # nouvelle partie, nouvelle carte
                scores.append(env.score)
                partie, pas_partie = partie + 1, 0
                obs = env.reset(graine * 100000 + partie)
        agent.apprendre(S, A, LOGP, R, S2, FINI, COUPE)   # 2. améliorer la policy sur ces pas
        pas = (collecte + 1) * n
        if pas >= prochaine_validation:
            prochaine_validation += 100_000
            val = jouer_sans_explorer(env, agent, range(GRAINE_VALIDATION, GRAINE_VALIDATION + 40))
            historique.append((pas, float(np.mean(scores[-200:])), val))
            print(f"pas {pas:8d} | parties {partie:6d} | score entraînement {historique[-1][1]:6.1f}"
                  f" | validation {val:6.1f}", flush=True)
            if val > meilleur:                         # on garde la meilleure policy rencontrée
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
    ax.plot(pas, entr, color="#fdae6b", lw=2, label="entraînement (actions tirées au hasard selon π)")
    ax.plot(pas, val, color="#d94801", lw=2.4, marker="o", ms=3, label="validation, 40 cartes (action la plus probable)")
    ax.set(xlabel="pas d'apprentissage", ylabel="rangées traversées", title="CrossyQ : apprentissage de PPO")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--pas", type=int, default=3_000_000)
    args.add_argument("--lr", type=float, default=2.5e-4)
    args.add_argument("--entropie", type=float, default=0.003)
    args.add_argument("--graine", type=int, default=3)
    args.add_argument("--sortie", type=Path, default=PPO_FILE)
    a = args.parse_args()
    h = entrainer(a.pas, a.lr, a.entropie, a.graine, a.sortie)
    tracer(h, a.sortie.with_name("courbe_" + a.sortie.stem + ".png"))
    print(f"Meilleure policy sauvegardée : {a.sortie}")
