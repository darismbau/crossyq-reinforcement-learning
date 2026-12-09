"""Calcul à l'avance des prochains coups : le PPO propose, une recherche sur des COPIES du jeu vérifie.

À chaque décision, au lieu de jouer directement l'action la plus probable, on simule l'avenir :
    1. les 5 actions sont classées par la politique PPO (la plus probable d'abord) ;
    2. pour chaque action, on cherche une suite de `horizon` décisions (horizon x 0,18 s) qui SURVIT ;
    3. on joue la première action (dans l'ordre du PPO) qui a une suite sûre.
Si aucune n'en a, on joue celle qui survit le plus longtemps. Le PPO garde le rôle de "stratège" (il choisit où aller),
la simulation joue celui de "garde-fou" (elle écarte les pièges que le réseau ne voit pas au-delà de 0,9 s).

Pour réduire le nombre de calculs :
    - arrêt dès la première suite sûre trouvée (on ne compare jamais tous les coups) ;
    - coups ordonnés par le PPO : le bon coup est testé en premier, donc le plus souvent un seul coup est simulé ;
    - élagage : un coup que la perception juge mortel n'est pas simulé (testé en dernier recours seulement) ;
    - budget de simulations par décision (`noeuds`) ;
    - la simulation s'arrête dès qu'une copie meurt.
"""
import copy
import math

import numpy as np

from agent_q import ACTIONS
from observation import TAILLE, observer
from settings import AI_STEP

DT = 1 / 60
IMAGES_PAR_PAS = math.ceil(AI_STEP / DT)               # comme dans l'entraînement : 11 images par décision
ORDRE_FIXE = [0, 4, 1, 2, 3]                           # sans avis du PPO : avancer, attendre, côtés, reculer
BASE_DANGER = TAILLE - 3 - 20                          # début des 5 x 4 indicateurs de danger dans l'observation


def _rien(*a, **k):
    return None


def cloner(jeu):
    """Copie légère de l'état du jeu qui évolue (monde, joueur, police) ; sons, sauvegarde et particules neutralisés."""
    c = copy.copy(jeu)
    d = copy.deepcopy({"world": jeu.world, "p": jeu.p, "cop_row": jeu.cop_row})      # un seul mémo : références cohérentes
    c.world, c.p, c.cop_row = d["world"], d["p"], d["cop_row"]
    c.parts, c.snd = [], {}
    c.ai_mode = None                                       # la copie est pilotée par la recherche, pas par une IA intégrée
    c.save = c.burst = c.play = c.stop_siren = _rien      # une copie qui "meurt" ne doit ni sauvegarder ni faire de bruit
    return c


def avancer(jeu, action):
    """Joue une décision (comme rl_env.step) sur la copie. Renvoie True si elle est toujours en vie."""
    if ACTIONS[action] is not None:
        jeu.try_hop(*ACTIONS[action])
    for _ in range(IMAGES_PAR_PAS):
        jeu.update(DT)
        if jeu.state != "play":
            return False
    return True


class Planificateur:
    def __init__(self, agent, horizon=10, noeuds=300, prof_politique=1, elaguer=True):
        self.agent, self.horizon, self.noeuds = agent, horizon, noeuds
        self.prof_politique, self.elaguer = prof_politique, elaguer
        self.n_noeuds = self.n_decisions = self.n_sans_issue = 0

    def _ordre(self, jeu, prof):
        """Actions à essayer, de la plus prometteuse à la moins prometteuse."""
        if prof >= self.prof_politique:
            return ORDRE_FIXE
        obs = observer(jeu)
        ordre = [int(a) for a in np.argsort(-self.agent.valeurs(obs))]
        if self.elaguer:                                              # coups jugés mortels : seulement en dernier recours
            mortels = [a for a in ordre if obs[BASE_DANGER + 4 * a + 3] == 1.0]
            ordre = [a for a in ordre if a not in mortels] + mortels
            self._mortels = len(mortels)
        return ordre

    def _explorer(self, jeu, prof, budget):
        """Nombre de décisions que l'on peut encore survivre depuis cette copie (au plus `horizon`)."""
        if prof >= self.horizon:
            return self.horizon
        meilleur = prof
        for a in self._ordre(jeu, prof):
            if budget[0] <= 0:
                break
            budget[0] -= 1
            c = cloner(jeu)
            self.n_noeuds += 1
            if not avancer(c, a):
                continue
            r = self._explorer(c, prof + 1, budget)
            if r >= self.horizon:
                return self.horizon
            meilleur = max(meilleur, r)
        return meilleur

    def choisir(self, jeu):
        """Action à jouer maintenant."""
        self.n_decisions += 1
        budget, meilleur, choix = [self.noeuds], -1, 4
        for a in self._ordre(jeu, 0):
            c = cloner(jeu)
            self.n_noeuds += 1
            r = self._explorer(c, 1, budget) if avancer(c, a) else 0
            if r >= self.horizon:
                return a
            if r > meilleur:
                meilleur, choix = r, a
            if budget[0] <= 0:
                break
        self.n_sans_issue += 1
        return choix
