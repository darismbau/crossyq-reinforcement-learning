"""Agent Q-learning tabulaire (cours IA, séance 3) : Q-table + politique ε-greedy."""
import json
import random

NOMS_ACTIONS = ["haut", "gauche", "droite", "bas", "attendre"]
ACTIONS = [(0, 1), (-1, 0), (1, 0), (0, -1), None]     # None = ne rien faire pendant un pas


class AgentQ:
    def __init__(self, alpha=0.1, gamma=0.95, epsilon=1.0):
        self.alpha = alpha            # learning rate
        self.gamma = gamma            # discount factor
        self.epsilon = epsilon        # probabilité d'explorer
        self.q = {}                   # Q-table : état -> [Q(s, a) pour les 5 actions]

    def valeurs(self, etat):
        """Q(s, .) ; un état jamais vu démarre à 0 pour toutes les actions."""
        return self.q.setdefault(etat, [0.0] * len(ACTIONS))

    def meilleure_action(self, etat):
        """argmax_a Q(s, a), égalités départagées au hasard."""
        q = self.valeurs(etat)
        meilleur = max(q)
        return random.choice([a for a, v in enumerate(q) if v == meilleur])

    def choisir(self, etat):
        """ε-greedy : action aléatoire avec la probabilité ε (exploration), sinon la meilleure (exploitation)."""
        if random.random() < self.epsilon:
            return random.randrange(len(ACTIONS))
        return self.meilleure_action(etat)

    def apprendre(self, etat, action, recompense, etat_suivant, fini):
        """Q(s,a) <- Q(s,a) + α [r + γ max_a' Q(s',a') - Q(s,a)]  (cible = r si l'état suivant est terminal)."""
        cible = recompense if fini else recompense + self.gamma * max(self.valeurs(etat_suivant))
        q = self.valeurs(etat)
        q[action] += self.alpha * (cible - q[action])

    def sauver(self, chemin):
        chemin.parent.mkdir(parents=True, exist_ok=True)
        donnees = {",".join(map(str, s)): [round(v, 4) for v in q] for s, q in self.q.items()}
        chemin.write_text(json.dumps({"alpha": self.alpha, "gamma": self.gamma, "q": donnees}, indent=0))

    @classmethod
    def charger(cls, chemin):
        donnees = json.loads(chemin.read_text())
        agent = cls(donnees["alpha"], donnees["gamma"], epsilon=0.0)
        agent.q = {tuple(int(v) for v in s.split(",")): q for s, q in donnees["q"].items()}
        return agent
