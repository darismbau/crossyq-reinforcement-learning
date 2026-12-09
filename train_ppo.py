"""Entraînement de l'agent PPO sur le vrai jeu, avec plusieurs parties en parallèle (un processus par cœur).

    python train_ppo.py                              # tous les cœurs, 3 000 000 de pas
    python train_ppo.py --pas 500000 --envs 4        # test rapide
    python train_ppo.py --r_rangee 0.04              # + petite récompense par rangée si ça démarre trop lentement
    python train_ppo.py --reprendre results/ppo.npz --lr 2e-4 --ent 0.005   # continuer un réseau existant

Récompense : +1 par niveau franchi (tous les 25 rangées), -1 à la mort. Observation : celle du DQN (observation.py).
Le débit (pas/s) est affiché : il est proportionnel au nombre de cœurs.
"""
import argparse
import os
import random
import time
from pathlib import Path

import numpy as np

from agent_ppo import AgentPPO, PPO_FILE
from observation import observer, TAILLE
from rl_env import EnvCrossy
from vec_env import EnvsParalleles

MAX_PAS = 1500                                         # limite de pas par partie (comme train.py / train_dqn.py)
GRAINE_VALIDATION = 4 * 10**9                          # cartes pour garder le meilleur réseau (≠ test, ≠ DQN)


def jouer_sans_explorer(env, agent, graines):
    """Score moyen de la politique gloutonne sur des cartes fixes."""
    scores = []
    for g in graines:
        obs = env.reset(g)
        for _ in range(MAX_PAS):
            obs, _, fini = env.step(agent.meilleure_action(obs))
            if fini:
                break
        scores.append(env.score)
    return sum(scores) / len(scores)


def avantages(rec, dones, vals, derniere_val, gamma, lam):
    """GAE(λ) : avantage de chaque pas (de combien l'action a fait mieux que prévu)."""
    T = len(rec)
    adv, dernier = np.zeros_like(rec), 0.0
    for t in reversed(range(T)):
        suite = derniere_val if t == T - 1 else vals[t + 1]
        non_fin = 1.0 - dones[t]
        delta = rec[t] + gamma * suite * non_fin - vals[t]
        dernier = delta + gamma * lam * non_fin * dernier
        adv[t] = dernier
    return adv


def entrainer(pas_total, n_envs, rollout, gamma, lam, lr, clip, c_ent, epoques, minibatch,
              r_niveau, r_mort, r_rangee, graine, sortie, eval_tous, reprendre=None, val_cartes=100):
    random.seed(graine)
    agent = AgentPPO(TAILLE, graine=graine)
    if reprendre:                                                        # on repart d'un réseau déjà entraîné
        agent.reseau.p = AgentPPO.charger(reprendre).reseau.p
    envs = EnvsParalleles(n_envs, graine, r_niveau, r_mort, r_rangee, MAX_PAS)
    env_val = EnvCrossy(observer)
    obs = envs.reset()
    rollout = rollout or max(64, 2048 // n_envs)
    pas_par_maj, pas, meilleur, historique, finis = rollout * n_envs, 0, -1.0, [], []
    prochain_eval, t0, t_debut = eval_tous, time.time(), time.time()
    while pas < pas_total:
        lr_act = lr * max(0.1, 1 - pas / pas_total)                      # le learning rate diminue peu à peu
        O = np.zeros((rollout, n_envs, TAILLE), np.float32)
        A, LP = np.zeros((rollout, n_envs), np.int64), np.zeros((rollout, n_envs), np.float32)
        V, R, D = (np.zeros((rollout, n_envs), np.float32) for _ in range(3))
        for t in range(rollout):                                         # 1. on JOUE avec la politique actuelle
            actions, logp, vals = agent.agir(obs)
            obs2, r, mort, tronq, finale, score = envs.step(actions)
            for i in range(n_envs):
                if score[i] is not None:
                    finis.append(score[i])
                if tronq[i]:                                             # fin artificielle : on garde la valeur future
                    r[i] += gamma * agent.reseau.predire(finale[i][None])[1][0]
            O[t], A[t], LP[t], V[t], R[t], D[t] = obs, actions, logp, vals, r, mort | tronq
            obs = obs2
        pas += pas_par_maj
        derniere_val = agent.reseau.predire(obs)[1]
        adv = np.stack([avantages(R[:, i], D[:, i], V[:, i], derniere_val[i], gamma, lam) for i in range(n_envs)], 1)
        ret = adv + V
        x, a, lp, ad, rt = (z.reshape(-1, *z.shape[2:]) for z in (O, A, LP, adv, ret))
        for _ in range(epoques):                                         # 2. on APPREND sur ces données
            ordre = np.random.default_rng(pas).permutation(len(x))
            for d in range(0, len(x), minibatch):
                k = ordre[d:d + minibatch]
                adv_n = (ad[k] - ad[k].mean()) / (ad[k].std() + 1e-8)
                perte, entropie, part_clip = agent.reseau.corriger(x[k], a[k], lp[k], adv_n, rt[k], lr_act, clip, c_ent)
        if pas >= prochain_eval or pas >= pas_total:
            prochain_eval += eval_tous
            val = jouer_sans_explorer(env_val, agent, range(GRAINE_VALIDATION, GRAINE_VALIDATION + val_cartes))
            ent = float(np.mean(finis[-200:])) if finis else 0.0
            historique.append((pas, ent, val))
            print(f"pas {pas:9d} | {pas / (time.time() - t_debut):6.0f} pas/s | score entraînement {ent:6.1f}"
                  f" | validation (glouton) {val:6.1f} | entropie {entropie:.2f} | part clippée {part_clip:.0%}", flush=True)
            if val > meilleur:
                meilleur = val
                agent.sauver(sortie)
    envs.fermer()
    return historique


def tracer(historique, chemin):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pas, entr, val = zip(*historique)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(pas, entr, color="#fdae6b", lw=2, label="entraînement (politique stochastique)")
    ax.plot(pas, val, color="#d94801", lw=2.4, marker="o", ms=3, label="validation (glouton)")
    ax.set(xlabel="pas d'apprentissage", ylabel="rangées traversées", title="CrossyQ : apprentissage du PPO")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(chemin, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--pas", type=int, default=3_000_000)
    args.add_argument("--envs", type=int, default=min(os.cpu_count() or 1, 16), help="parties en parallèle (défaut : nb de cœurs)")
    args.add_argument("--rollout", type=int, default=0, help="pas par partie entre deux mises à jour (0 = automatique)")
    args.add_argument("--gamma", type=float, default=0.99)
    args.add_argument("--lam", type=float, default=0.95)
    args.add_argument("--lr", type=float, default=3e-4)
    args.add_argument("--clip", type=float, default=0.2)
    args.add_argument("--ent", type=float, default=0.01, help="bonus d'entropie (encourage à explorer)")
    args.add_argument("--epoques", type=int, default=4)
    args.add_argument("--minibatch", type=int, default=256)
    args.add_argument("--r_niveau", type=float, default=1.0)
    args.add_argument("--r_mort", type=float, default=-1.0)
    args.add_argument("--r_rangee", type=float, default=0.0)
    args.add_argument("--graine", type=int, default=1)
    args.add_argument("--eval_tous", type=int, default=100_000)
    args.add_argument("--sortie", type=Path, default=PPO_FILE)
    args.add_argument("--val_cartes", type=int, default=100, help="cartes de validation (30 était trop peu : le 'meilleur' réseau était souvent un coup de chance)")
    args.add_argument("--reprendre", type=Path, default=None, help="réseau .npz à continuer d'entraîner")
    a = args.parse_args()
    h = entrainer(a.pas, a.envs, a.rollout, a.gamma, a.lam, a.lr, a.clip, a.ent, a.epoques, a.minibatch,
                  a.r_niveau, a.r_mort, a.r_rangee, a.graine, a.sortie, a.eval_tous, a.reprendre, a.val_cartes)
    tracer(h, a.sortie.with_name("courbe_" + a.sortie.stem + ".png"))
    print(f"Meilleur réseau sauvegardé : {a.sortie}")
