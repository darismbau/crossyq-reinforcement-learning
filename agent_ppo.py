"""Agent PPO (Proximal Policy Optimization), écrit avec numpy seulement.

PPO est model-free comme le Q-learning et le DQN, mais il apprend directement une POLITIQUE π(a | s)
(une probabilité par action) au lieu de valeurs Q. Le réseau a deux sorties (architecture "acteur-critique") :
    - l'acteur : 5 scores -> softmax -> probabilité de chaque action ;
    - le critique : V(s), l'estimation de ce que l'agent va gagner à partir de l'état s.
L'avantage A = (ce qui s'est vraiment passé) - V(s) dit si une action a été meilleure que prévu.
PPO augmente la probabilité des actions à avantage positif, mais "clippe" le changement pour ne jamais trop
modifier la politique d'un coup : c'est ce qui rend l'entraînement stable.

    perte = -min(ratio·A, clip(ratio, 1-ε, 1+ε)·A)   +  c_v·(V - retour)²/2   -  c_ent·entropie
    avec ratio = π_nouveau(a|s) / π_ancien(a|s)
"""
from pathlib import Path

import numpy as np

PPO_FILE = Path(__file__).resolve().parent / "results" / "ppo.npz"


class ReseauPPO:
    """entrée -> 256 -> 256 (ReLU) -> [5 logits de la politique | 1 valeur V(s)], optimiseur Adam."""

    def __init__(self, entree, n_actions=5, cachee=256, graine=0, dtype=np.float32):
        rng = np.random.default_rng(graine)
        he = lambda a, b: rng.normal(0, np.sqrt(2 / a), (a, b)).astype(dtype)
        self.p = [he(entree, cachee), np.zeros(cachee, dtype), he(cachee, cachee), np.zeros(cachee, dtype),
                  (rng.normal(0, 0.01, (cachee, n_actions))).astype(dtype), np.zeros(n_actions, dtype),   # tête politique (petite)
                  (rng.normal(0, 1.0, (cachee, 1)) / np.sqrt(cachee)).astype(dtype), np.zeros(1, dtype)]  # tête valeur
        self.m = [np.zeros_like(w) for w in self.p]
        self.v = [np.zeros_like(w) for w in self.p]
        self.t = 0

    def avant(self, x):
        W1, b1, W2, b2, Wp, bp, Wv, bv = self.p
        h1 = np.maximum(0, x @ W1 + b1)
        h2 = np.maximum(0, h1 @ W2 + b2)
        return h1, h2, h2 @ Wp + bp, (h2 @ Wv + bv)[:, 0]

    def predire(self, x):
        """(logits, valeurs) pour un paquet d'observations (n, entree)."""
        _, _, logits, v = self.avant(x)
        return logits, v

    def gradients(self, x, a, logp_old, adv, ret, clip=0.2, c_ent=0.01, c_v=0.5):
        """Perte PPO et son gradient (rétropropagation écrite à la main)."""
        W1, b1, W2, b2, Wp, bp, Wv, bv = self.p
        n = len(x)
        h1, h2, logits, v = self.avant(x)
        z = logits - logits.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        logp_tout = np.log(p + 1e-12)
        logp = logp_tout[np.arange(n), a]
        ratio = np.exp(logp - logp_old)
        actif = ~(((adv > 0) & (ratio > 1 + clip)) | ((adv < 0) & (ratio < 1 - clip)))    # hors zone clippée
        entropie = -(p * logp_tout).sum(1)
        perte = (-np.minimum(ratio * adv, np.clip(ratio, 1 - clip, 1 + clip) * adv)).mean() \
            + c_v * 0.5 * ((v - ret) ** 2).mean() - c_ent * entropie.mean()
        un_a = np.zeros_like(p)
        un_a[np.arange(n), a] = 1.0
        dlogits = (-adv * ratio * actif / n)[:, None] * (un_a - p)                        # terme politique
        dlogits += c_ent * p * (logp_tout + entropie[:, None]) / n                         # bonus d'entropie
        dv = (c_v * (v - ret) / n)[:, None]                                                # terme valeur
        dh2 = (dlogits @ Wp.T + dv @ Wv.T) * (h2 > 0)
        dh1 = (dh2 @ W2.T) * (h1 > 0)
        grads = [x.T @ dh1, dh1.sum(0), h1.T @ dh2, dh2.sum(0), h2.T @ dlogits, dlogits.sum(0), h2.T @ dv, dv.sum(0)]
        return perte, grads, float(entropie.mean()), float((~actif).mean())

    def corriger(self, x, a, logp_old, adv, ret, lr, clip=0.2, c_ent=0.01, c_v=0.5, norme_max=0.5):
        perte, grads, entropie, part_clip = self.gradients(x, a, logp_old, adv, ret, clip, c_ent, c_v)
        norme = float(np.sqrt(sum((g.astype(np.float64) ** 2).sum() for g in grads)))
        if norme > norme_max:                                                              # gradient clipping
            grads = [g * (norme_max / norme) for g in grads]
        self.t += 1
        for i, g in enumerate(grads):                                                      # Adam
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh, vh = self.m[i] / (1 - 0.9 ** self.t), self.v[i] / (1 - 0.999 ** self.t)
            self.p[i] -= lr * mh / (np.sqrt(vh) + 1e-8)
        return perte, entropie, part_clip


class AgentPPO:
    def __init__(self, taille_obs, n_actions=5, graine=0):
        self.reseau = ReseauPPO(taille_obs, n_actions, graine=graine)
        self.rng = np.random.default_rng(graine)
        self.n_actions = n_actions

    def agir(self, obs):
        """Tire une action selon π pour un paquet d'observations. Renvoie (actions, log π(a|s), V(s))."""
        logits, v = self.reseau.predire(obs)
        z = logits - logits.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        u = self.rng.random((len(obs), 1))
        actions = np.minimum((p.cumsum(1) < u).sum(1), self.n_actions - 1)
        return actions, np.log(p[np.arange(len(obs)), actions] + 1e-12), v

    def valeurs(self, obs):
        """Probabilités de chaque action pour une observation (pour l'affichage)."""
        logits, _ = self.reseau.predire(obs[None])
        z = np.exp(logits[0] - logits[0].max())
        return z / z.sum()

    def meilleure_action(self, obs):
        """Politique gloutonne (sans hasard), utilisée à l'évaluation."""
        return int(np.argmax(self.reseau.predire(obs[None])[0][0]))

    def sauver(self, chemin):
        chemin = Path(chemin)
        chemin.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(chemin, *self.reseau.p)

    @classmethod
    def charger(cls, chemin):
        d = np.load(chemin)
        poids = [d[f"arr_{i}"] for i in range(8)]
        agent = cls(poids[0].shape[0], poids[4].shape[1])
        agent.reseau.p = poids
        return agent
