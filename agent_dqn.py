"""Agent DQN (Deep Q-Network, cours IA séance 3, diapo 44), écrit avec numpy seulement.

Même idée que le Q-learning : apprendre Q(s, a) et jouer argmax_a Q(s, a).
Différence : Q n'est plus un tableau mais un RÉSEAU DE NEURONES qui prend l'observation
(nombres réels) et sort les 5 valeurs Q(s, .). Il généralise aux situations jamais vues.

Les 3 ingrédients du DQN :
  1. replay buffer : on garde les dernières transitions (s, a, r, s', fini) et on apprend
     sur des paquets tirés au hasard (casse la corrélation entre pas successifs) ;
  2. target network : une copie figée du réseau calcule la cible r + γ max Q(s', a'),
     mise à jour de temps en temps (sinon la cible bouge à chaque pas) ;
  3. ε-greedy, comme pour le Q-learning.
Variante "Double DQN" : le réseau principal choisit a', la copie l'évalue (moins de surestimation).
"""
import numpy as np


class Reseau:
    """Perceptron multicouche : entrée -> 256 -> 256 -> 5, activation ReLU, optimiseur Adam."""

    def __init__(self, entree, sortie, cachee=256, graine=0):
        rng = np.random.default_rng(graine)
        tailles = [entree, cachee, cachee, sortie]
        self.poids = []
        for a, b in zip(tailles, tailles[1:]):           # initialisation de He
            self.poids += [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32)]
        self.m = [np.zeros_like(w) for w in self.poids]  # moments d'Adam
        self.v = [np.zeros_like(w) for w in self.poids]
        self.t = 0

    def predire(self, x):
        """Q(s, .) pour un paquet d'observations x (n, entree) -> (n, 5)."""
        for i in range(0, len(self.poids) - 2, 2):
            x = np.maximum(0, x @ self.poids[i] + self.poids[i + 1])
        return x @ self.poids[-2] + self.poids[-1]

    def corriger(self, x, actions, cibles, lr):
        """Une descente de gradient sur la perte de Huber entre Q(s, a) et la cible."""
        couches = [x]                                    # propagation avant en gardant les activations
        for i in range(0, len(self.poids) - 2, 2):
            couches.append(np.maximum(0, couches[-1] @ self.poids[i] + self.poids[i + 1]))
        q = couches[-1] @ self.poids[-2] + self.poids[-1]
        n = len(x)
        erreur = q[np.arange(n), actions] - cibles
        dq = np.zeros_like(q)
        dq[np.arange(n), actions] = np.clip(erreur, -1, 1) / n   # dérivée de Huber
        grads = [None] * len(self.poids)
        d = dq
        for i in range(len(self.poids) - 2, -1, -2):     # rétropropagation
            grads[i], grads[i + 1] = couches[i // 2].T @ d, d.sum(0)
            if i:
                d = (d @ self.poids[i].T) * (couches[i // 2] > 0)
        self.t += 1
        for i, g in enumerate(grads):                    # Adam
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh, vh = self.m[i] / (1 - 0.9 ** self.t), self.v[i] / (1 - 0.999 ** self.t)
            self.poids[i] -= lr * mh / (np.sqrt(vh) + 1e-8)
        return float(np.mean(erreur ** 2))

    def copier_depuis(self, autre):
        self.poids = [w.copy() for w in autre.poids]


class Memoire:
    """Replay buffer circulaire."""

    def __init__(self, capacite, taille_obs):
        self.s = np.zeros((capacite, taille_obs), np.float32)
        self.s2 = np.zeros((capacite, taille_obs), np.float32)
        self.a = np.zeros(capacite, np.int64)
        self.r = np.zeros(capacite, np.float32)
        self.fini = np.zeros(capacite, np.float32)
        self.capacite, self.i, self.n = capacite, 0, 0

    def ajouter(self, s, a, r, s2, fini):
        self.s[self.i], self.a[self.i], self.r[self.i], self.s2[self.i], self.fini[self.i] = s, a, r, s2, fini
        self.i = (self.i + 1) % self.capacite
        self.n = min(self.n + 1, self.capacite)

    def tirer(self, taille, rng):
        k = rng.integers(0, self.n, taille)
        return self.s[k], self.a[k], self.r[k], self.s2[k], self.fini[k]


class AgentDQN:
    def __init__(self, taille_obs, n_actions=5, gamma=0.99, lr=2.5e-4, graine=0):
        self.reseau = Reseau(taille_obs, n_actions, graine=graine)      # réseau principal
        self.cible = Reseau(taille_obs, n_actions, graine=graine)       # target network
        self.cible.copier_depuis(self.reseau)
        self.gamma, self.lr, self.epsilon = gamma, lr, 1.0
        self.n_actions = n_actions
        self.rng = np.random.default_rng(graine)

    def valeurs(self, obs):
        """Q(s, .) pour une seule observation."""
        return self.reseau.predire(obs[None])[0]

    def meilleure_action(self, obs):
        return int(np.argmax(self.valeurs(obs)))

    def choisir(self, obs):
        """ε-greedy."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return self.meilleure_action(obs)

    def apprendre(self, memoire, taille=64):
        """Un pas de DQN sur un paquet tiré du replay buffer."""
        s, a, r, s2, fini = memoire.tirer(taille, self.rng)
        a2 = np.argmax(self.reseau.predire(s2), 1)                     # Double DQN : le réseau choisit a'
        q2 = self.cible.predire(s2)[np.arange(taille), a2]             # ... la copie figée l'évalue
        cibles = r + self.gamma * q2 * (1 - fini)                      # r + γ Q(s', a'), juste r si fini
        return self.reseau.corriger(s, a, cibles, self.lr)

    def sauver(self, chemin):
        chemin.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(chemin, gamma=self.gamma, *self.reseau.poids)

    @classmethod
    def charger(cls, chemin):
        d = np.load(chemin)
        poids = [d[f"arr_{i}"] for i in range(6)]
        agent = cls(poids[0].shape[0], poids[-1].shape[0], gamma=float(d["gamma"]))
        agent.reseau.poids = poids
        agent.epsilon = 0.0
        return agent
