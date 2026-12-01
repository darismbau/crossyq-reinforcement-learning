"""Environnement d'entraînement : le VRAI jeu (game.py), sans affichage ni son, piloté pas à pas.

    etat = env.reset(graine)
    etat, recompense, fini = env.step(action)
"""
import math
import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")      # pas de fenêtre
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")      # pas de son
import pygame

from agent_q import ACTIONS
from game import Game
from perception import percevoir
from settings import W, H, AI_STEP

DT = 1 / 60                                            # même pas de temps que le jeu à 60 images/s
IMAGES_PAR_PAS = math.ceil(AI_STEP / DT)               # une décision toutes les 0,18 s, comme dans le jeu

# reward design : on donne l'impact des règles, pas les règles
R_AVANCE = 1.0                                         # par nouvelle rangée atteinte
R_MORT = -10.0                                         # écrasé, noyé ou attrapé par l'aigle


class EnvCrossy:
    def __init__(self, observer=percevoir):
        self.observer = observer                       # percevoir (Q-table) ou observer (DQN)
        pygame.init()
        self.jeu = Game(pygame.display.set_mode((W, H)))
        self.jeu.snd = {}                              # pas de son pendant l'entraînement
        self.jeu.save = lambda: None                   # ne pas toucher au meilleur score du joueur

    def reset(self, graine=None):
        self.jeu.reset("play", seed=graine)
        self.jeu.started = True                        # l'aigle presse l'agent dès le début
        return self.observer(self.jeu)

    def step(self, action):
        jeu = self.jeu
        avant = jeu.p.max_y
        if ACTIONS[action] is not None:
            jeu.try_hop(*ACTIONS[action])
        for _ in range(IMAGES_PAR_PAS):
            jeu.update(DT)
            if jeu.state != "play":
                break
        fini = jeu.state != "play"
        recompense = R_AVANCE * (jeu.p.max_y - avant) + (R_MORT if fini else 0.0)
        return self.observer(jeu), recompense, fini

    @property
    def score(self):
        return int(self.jeu.p.max_y)
