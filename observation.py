"""Observation du DQN : une "image" simplifiée de ce qu'il y a autour du poulet, dans le temps.

Grille de 7 colonnes x 6 rangées autour du joueur (1 rangée derrière, 4 devant).
Pour chaque case : bord du terrain ? arbre ? et sa SÉCURITÉ à 6 instants futurs (0 s à 0,9 s) :
    +1 = on peut s'y tenir sans risque, 0 = véhicule proche, -1 = mort (véhicule, train, eau).
Le réseau voit donc plusieurs coups à l'avance, ce que la Q-table ne pouvait pas faire.
Comme la perception de la Q-table, l'observation décrit le jeu, jamais quoi faire.
"""
import numpy as np

from ai import CrossyAI
from perception import percevoir
from settings import AI_STEP, COL_MAX
from utils import pd

COLONNES = range(-3, 4)                                # de 3 cases à gauche à 3 cases à droite
RANGEES = range(-1, 5)                                 # 1 rangée derrière, 4 devant
INSTANTS = [AI_STEP * k for k in range(6)]             # 0 ; 0,18 ; ... ; 0,92 s
TYPES = ("grass", "road", "rail", "river", "pads")
TAILLE = len(COLONNES) * len(RANGEES) * (2 + len(INSTANTS)) + len(RANGEES) * len(TYPES) + 3 + 5 * 4 + 3


def securite(rangee, x, t):
    """Sécurité d'une case (colonne x) à l'instant t, entre -1 (mort) et +1 (sûr)."""
    if rangee.kind == "road":
        marge = CrossyAI._road_clearance(rangee, x, t)
    elif rangee.kind == "rail":
        marge = CrossyAI._rail_clearance(rangee, x, t)
    elif rangee.kind == "river":                       # une bûche passe-t-elle sous la case ?
        decalage = rangee.shift + rangee.dir * rangee.speed * t
        dessus = any(abs(pd(x, decalage + c)) <= ln / 2 for c, ln in rangee.logs)
        return 1.0 if dessus else -1.0
    elif rangee.kind == "pads":
        return 1.0 if round(x) in rangee.pads else -1.0
    else:
        return 1.0                                     # herbe
    return max(-1.0, min(1.0, marge - 0.5))            # marge en cases -> [-1, 1]


def observer(jeu):
    """Vecteur de nombres (taille TAILLE) donné au réseau de neurones."""
    p = jeu.p
    y0, x0 = round(p.y), round(p.x)
    obs = []
    for dy in RANGEES:
        rangee = jeu.world.rows.get(y0 + dy)
        type_ = [0.0] * len(TYPES)
        if rangee is not None:
            type_[TYPES.index(rangee.kind)] = 1.0
        obs += type_
        for dx in COLONNES:
            x = (p.x if rangee is not None and rangee.kind == "river" else x0) + dx
            hors = rangee is None or abs(x) > COL_MAX + 0.5
            arbre = not hors and rangee.kind == "grass" and round(x) in rangee.trees
            obs += [float(hors), float(arbre)]
            obs += [-1.0] * len(INSTANTS) if hors else [securite(rangee, x, t) for t in INSTANTS]
    aigle = p.y - (jeu.cam_y - 1.0)                    # distance à l'aigle (rangées)
    obs += [min(aigle, 6.0) / 6.0, jeu.creep(), p.x / COL_MAX]
    etat = percevoir(jeu)                              # la perception de la Q-table, en one-hot
    for d in etat[:5]:
        obs += [float(d == k) for k in range(4)]
    obs += [float(etat[5] == k) for k in (-1, 0, 1)]
    return np.array(obs, dtype=np.float32)
