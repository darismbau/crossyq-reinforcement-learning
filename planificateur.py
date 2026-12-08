"""Agent MODEL-BASED (hors consigne, pour comparer) : recherche arborescente sur des copies du jeu, guidée par le DQN.

Différence avec les autres agents : celui-ci CONNAÎT le modèle de l'environnement. À chaque décision,
il copie le jeu (le "modèle parfait", y compris le hasard à venir) et simule l'avenir avant de jouer.
C'est de la planification, comme A* ou Minimax (séance 2) et la Dynamic Programming qui suppose P connue
(cm3, diapos 21-28), pas du Reinforcement Learning model-free.

Algorithme (recherche en profondeur limitée, guidée par une valeur apprise, idée d'AlphaGo) :
    1. les actions sont essayées dans l'ordre des Q-valeurs du DQN (la plus prometteuse d'abord) ;
       une action que la perception juge mortelle passe en dernier ;
    2. pour chaque action, on cherche sur les copies une suite de HORIZON décisions (environ 1,8 s) qui survit ;
    3. on joue la première action, dans l'ordre du DQN, qui a une suite sûre ;
       sinon celle qui survit le plus longtemps.
Le DQN choisit où aller (stratégie), la simulation écarte les pièges qu'il ne voit pas (garde-fou).
"""
import copy
import math

from agent_q import ACTIONS
from observation import observer
from perception import percevoir, MORTEL, BLOQUE
from settings import AI_STEP

DT = 1 / 60                                            # comme rl_env.py : 11 images de 1/60 s par décision
IMAGES_PAR_PAS = math.ceil(AI_STEP / DT)

HORIZON = 10                                           # décisions simulées à l'avance (10 x 0,18 s = 1,8 s)
BUDGET = 150                                           # copies simulées au plus par décision (cas courant)
BUDGET_SECOURS = 1500                                  # si aucune suite sûre n'est trouvée : on cherche plus loin
ORDRE_DEFAUT = [0, 4, 1, 2, 3]                         # en profondeur : avancer, attendre, côtés, reculer


def _rien(*args, **kwargs):
    return None


def copier(jeu):
    """Copie du jeu (monde, joueur, police) : c'est le modèle de l'environnement. Sons et sauvegarde coupés."""
    c = copy.copy(jeu)
    d = copy.deepcopy({"monde": jeu.world, "joueur": jeu.p, "police": jeu.cop_row})   # un seul mémo : liens cohérents
    c.world, c.p, c.cop_row = d["monde"], d["joueur"], d["police"]
    c.parts, c.snd, c.ai_mode = [], {}, None
    c.save = c.play = c.burst = c.stop_siren = _rien
    return c


def simuler(jeu, action):
    """Joue une décision sur la copie (comme rl_env.step). Vrai si le poulet est encore en vie."""
    if ACTIONS[action] is not None:
        jeu.try_hop(*ACTIONS[action])
    for _ in range(IMAGES_PAR_PAS):
        jeu.update(DT)
        if jeu.state != "play":
            return False
    return True


class Planificateur:
    def __init__(self, agent_dqn, horizon=HORIZON, budget=BUDGET, secours=BUDGET_SECOURS):
        self.dqn, self.horizon, self.budget, self.secours = agent_dqn, horizon, budget, secours

    def ordre(self, jeu):
        """Actions de la plus prometteuse à la moins prometteuse : Q-valeurs du DQN, coups mortels à la fin."""
        q = self.dqn.valeurs(observer(jeu))
        danger = percevoir(jeu)
        return sorted(range(5), key=lambda a: (danger[a] == MORTEL, -q[a]))

    def survie(self, jeu, profondeur, reste):
        """Nombre de décisions qu'on peut survivre depuis cette copie (au plus l'horizon), recherche en profondeur."""
        if profondeur >= self.horizon:
            return profondeur
        meilleur = profondeur
        danger = percevoir(jeu)                        # élagage bon marché : sauts bloqués ignorés, mortels en dernier
        for a in sorted((a for a in ORDRE_DEFAUT if danger[a] != BLOQUE), key=lambda a: danger[a] == MORTEL):
            if reste[0] <= 0:
                break
            reste[0] -= 1
            c = copier(jeu)
            if simuler(c, a):
                meilleur = max(meilleur, self.survie(c, profondeur + 1, reste))
                if meilleur >= self.horizon:           # une suite sûre suffit : on arrête de chercher
                    break
        return meilleur

    def choisir(self, jeu):
        """Action à jouer maintenant. Renvoie (action, ordre du DQN, profondeur de survie trouvée)."""
        ordre = self.ordre(jeu)
        a, r = self.chercher(jeu, ordre, self.budget)
        if r < self.horizon:                           # situation difficile : on recherche avec plus de copies
            a, r = self.chercher(jeu, ordre, self.secours)
        return a, ordre, r

    def chercher(self, jeu, ordre, budget):
        """Première action (dans l'ordre du DQN) qui a une suite sûre jusqu'à l'horizon."""
        reste, meilleure, choix = [budget], -1, ordre[0]
        for a in ordre:
            c = copier(jeu)
            r = self.survie(c, 1, reste) if simuler(c, a) else 0
            if r >= self.horizon:
                return a, r
            if r > meilleure:
                meilleure, choix = r, a
            if reste[0] <= 0:
                break
        return choix, meilleure
