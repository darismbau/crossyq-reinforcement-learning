"""Plusieurs parties du vrai jeu en parallèle (un processus par cœur), pour entraîner le PPO beaucoup plus vite.

Récompense du PPO (simple, comme demandé) :
    +r_niveau  à chaque nouveau niveau franchi (une rangée-palier toutes les LEVEL_STEP = 25 rangées)
    +r_mort    à la mort (négatif : écrasé, noyé ou attrapé par l'aigle)
    +r_rangee  par rangée avancée (0 par défaut : désactivé ; utile si l'apprentissage démarre trop lentement)
"""
import multiprocessing as mp

import numpy as np

from observation import observer
from rl_env import EnvCrossy
from settings import LEVEL_STEP


class EnvPPO:
    """Une partie : récompense du PPO, remise à zéro automatique sur une nouvelle carte à chaque fin."""

    def __init__(self, graine, r_niveau, r_mort, r_rangee, max_pas):
        self.env = EnvCrossy(observer)
        self.graine, self.compteur = graine, 0
        self.r_niveau, self.r_mort, self.r_rangee, self.max_pas = r_niveau, r_mort, r_rangee, max_pas

    def reset(self):
        obs = self.env.reset(self.graine * 100000 + self.compteur)
        self.compteur += 1
        self.pas, self.score = 0, 0
        return obs

    def step(self, action):
        """Renvoie (obs, récompense, mort, tronquée, obs_finale, score_final)."""
        obs, _, mort = self.env.step(int(action))
        score = self.env.score
        r = self.r_niveau * (score // LEVEL_STEP - self.score // LEVEL_STEP) + self.r_rangee * (score - self.score)
        r += self.r_mort if mort else 0.0
        self.score, self.pas = score, self.pas + 1
        tronquee = (not mort) and self.pas >= self.max_pas          # limite de pas : pas une vraie fin de partie
        if mort or tronquee:
            return self.reset(), r, mort, tronquee, obs, score
        return obs, r, False, False, None, None


def _travailleur(conn, args):
    env = EnvPPO(*args)
    while True:
        cmd, donnee = conn.recv()
        if cmd == "reset":
            conn.send(env.reset())
        elif cmd == "step":
            conn.send(env.step(donnee))
        else:
            break


class EnvsParalleles:
    """n parties en même temps. n = 1 : tout dans ce processus (pas de surcoût)."""

    def __init__(self, n, graine=1, r_niveau=1.0, r_mort=-1.0, r_rangee=0.0, max_pas=1500):
        self.n = n
        if n == 1:
            self.envs = [EnvPPO(graine, r_niveau, r_mort, r_rangee, max_pas)]
        else:
            ctx = mp.get_context("spawn")
            self.conns, self.procs = [], []
            for i in range(n):
                parent, enfant = ctx.Pipe()
                p = ctx.Process(target=_travailleur, args=(enfant, (graine * 100 + i, r_niveau, r_mort, r_rangee, max_pas)), daemon=True)
                p.start()
                self.conns.append(parent)
                self.procs.append(p)

    def reset(self):
        if self.n == 1:
            return np.stack([self.envs[0].reset()])
        for c in self.conns:
            c.send(("reset", None))
        return np.stack([c.recv() for c in self.conns])

    def step(self, actions):
        if self.n == 1:
            res = [self.envs[0].step(actions[0])]
        else:
            for c, a in zip(self.conns, actions):
                c.send(("step", a))
            res = [c.recv() for c in self.conns]
        obs, r, mort, tronq, finale, score = zip(*res)
        return np.stack(obs), np.array(r, np.float32), np.array(mort), np.array(tronq), finale, score

    def fermer(self):
        if self.n > 1:
            for c in self.conns:
                c.send(("stop", None))
