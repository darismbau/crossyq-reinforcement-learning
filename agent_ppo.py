"""Agent PPO (Proximal Policy Optimization, Schulman et al. 2017), écrit avec numpy seulement.

Autre famille que le DQN : au lieu d'apprendre Q(s, a), on apprend directement la POLICY.
  - l'acteur  (actor)  : réseau observation -> probabilités des 5 actions, π(a|s) ;
  - le critique (critic) : réseau observation -> V(s), la valeur de la situation.
Boucle : on joue 4096 pas avec la policy actuelle, puis on l'améliore sur ces pas :
  avantage A = "cette action a-t-elle fait mieux que prévu par V(s) ?" (méthode GAE) ;
  on augmente la probabilité des actions à avantage positif, on baisse les autres,
  mais sans s'éloigner de plus de 20 % de l'ancienne policy (le "clip" de PPO, gage de stabilité).
Même observation que le DQN (observation.py), même reward.
"""
import numpy as np


class Perceptron:
    """Réseau entrée -> 256 -> 256 -> sortie (ReLU), avec rétropropagation et Adam."""

    def __init__(self, entree, sortie, rng, echelle_sortie=1.0, cachee=256):
        tailles = [entree, cachee, cachee, sortie]
        self.poids = []
        for i, (a, b) in enumerate(zip(tailles, tailles[1:])):
            e = np.sqrt(2 / a) * (echelle_sortie if i == 2 else 1.0)    # dernière couche petite au départ
            self.poids += [rng.normal(0, e, (a, b)).astype(np.float32), np.zeros(b, np.float32)]
        self.m = [np.zeros_like(w) for w in self.poids]
        self.v = [np.zeros_like(w) for w in self.poids]
        self.t = 0

    def avant(self, x):
        """Propagation avant ; renvoie la sortie et les activations (pour la rétropropagation)."""
        couches = [x]
        for i in range(0, 4, 2):
            couches.append(np.maximum(0, couches[-1] @ self.poids[i] + self.poids[i + 1]))
        return couches[-1] @ self.poids[4] + self.poids[5], couches

    def arriere(self, couches, d, lr):
        """Rétropropagation de d = dPerte/dSortie, puis un pas d'Adam."""
        grads = [None] * 6
        for i in (4, 2, 0):
            grads[i], grads[i + 1] = couches[i // 2].T @ d, d.sum(0)
            if i:
                d = (d @ self.poids[i].T) * (couches[i // 2] > 0)
        norme = np.sqrt(sum(float((g * g).sum()) for g in grads))
        if norme > 0.5:                                  # gradient borné (stabilité)
            grads = [g * 0.5 / norme for g in grads]
        self.t += 1
        for i, g in enumerate(grads):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh, vh = self.m[i] / (1 - 0.9 ** self.t), self.v[i] / (1 - 0.999 ** self.t)
            self.poids[i] -= lr * mh / (np.sqrt(vh) + 1e-8)


def softmax(z):
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


class AgentPPO:
    def __init__(self, taille_obs, n_actions=5, gamma=0.99, lam=0.95, lr=2.5e-4, clip=0.2, entropie=0.01, graine=0):
        self.rng = np.random.default_rng(graine)
        self.acteur = Perceptron(taille_obs, n_actions, self.rng, echelle_sortie=0.01)   # π(a|s), presque uniforme au départ
        self.critique = Perceptron(taille_obs, 1, self.rng)                              # V(s)
        self.gamma, self.lam, self.lr, self.clip, self.c_entropie = gamma, lam, lr, clip, entropie

    def probabilites(self, obs):
        """π(.|s) pour une observation."""
        return softmax(self.acteur.avant(obs[None])[0][0])

    def valeurs(self, obs):
        """Pour le panneau du jeu : log π(a|s) (plus c'est haut, plus l'action est choisie)."""
        return np.log(self.probabilites(obs) + 1e-8)

    def meilleure_action(self, obs):
        """En jeu et en évaluation : l'action la plus probable (pas de tirage au hasard)."""
        return int(np.argmax(self.acteur.avant(obs[None])[0][0]))

    def choisir(self, obs):
        """Pendant l'entraînement : on TIRE l'action selon π(.|s) (c'est l'exploration de PPO, pas de ε)."""
        p = self.probabilites(obs)
        a = int(self.rng.choice(len(p), p=p))
        return a, float(np.log(p[a] + 1e-8))

    def avantages(self, r, v, v_suivant, fini, coupe):
        """GAE : A_t = δ_t + γλ δ_{t+1} + ...,  avec δ_t = r_t + γ V(s_{t+1}) - V(s_t)."""
        delta = r + self.gamma * v_suivant * (1 - fini) - v
        a, suite = np.zeros_like(r), 0.0
        for t in range(len(r) - 1, -1, -1):
            suite = delta[t] + self.gamma * self.lam * suite * (1 - coupe[t])   # coupe = fin de partie
            a[t] = suite
        return a

    def apprendre(self, s, a, logp_ancien, r, s2, fini, coupe, epoques=4, paquet=256):
        """Une mise à jour PPO sur les pas joués."""
        v = self.critique.avant(s)[0][:, 0]
        v_suivant = self.critique.avant(s2)[0][:, 0]
        adv = self.avantages(r, v, v_suivant, fini, coupe)
        retours = adv + v                                # cible du critique
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)    # avantages normalisés
        n = len(s)
        for _ in range(epoques):
            for k in np.array_split(self.rng.permutation(n), n // paquet):
                # --- acteur : objectif "clippé" de PPO ---
                z, couches = self.acteur.avant(s[k])
                p = softmax(z)
                logp = np.log(p[np.arange(len(k)), a[k]] + 1e-8)
                ratio = np.exp(logp - logp_ancien[k])                      # π_nouveau / π_ancien
                A = adv[k]
                actif = ~(((A >= 0) & (ratio > 1 + self.clip)) | ((A < 0) & (ratio < 1 - self.clip)))
                g = -A * ratio * actif                                     # dPerte / dlog π(a|s)
                un = np.zeros_like(p)
                un[np.arange(len(k)), a[k]] = 1
                logp_tout = np.log(p + 1e-8)
                h = -(p * logp_tout).sum(1, keepdims=True)                 # entropie : garde de l'exploration
                dz = g[:, None] * (un - p) + self.c_entropie * p * (logp_tout + h)
                self.acteur.arriere(couches, dz / len(k), self.lr)
                # --- critique : V(s) vers le retour observé ---
                vk, couches = self.critique.avant(s[k])
                self.critique.arriere(couches, (vk[:, 0] - retours[k])[:, None] / len(k), self.lr)

    def sauver(self, chemin):
        chemin.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(chemin, *self.acteur.poids)

    @classmethod
    def charger(cls, chemin):
        d = np.load(chemin)
        poids = [d[f"arr_{i}"] for i in range(6)]
        agent = cls(poids[0].shape[0], poids[-1].shape[0])
        agent.acteur.poids = poids
        return agent
