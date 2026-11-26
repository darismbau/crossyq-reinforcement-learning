# CrossyQ - Reinforcement Learning

Un agent apprend à jouer à un jeu de traversée en 2D isométrique, inspiré de Crossy Road, grâce au **Q-learning**.
Projet du cours *Artificial Intelligence and Reinforcement Learning* (ENSISA, 2A Informatique & Réseaux, 2026-2027).

![Agent Q-learning en action](results/demo.gif)

> Jeu original codé en Pygame (graphismes en voxels générés par le code). Projet inspiré de Crossy Road, sans lien avec Hipster Whale.

## Résultats

Score = nombre de rangées traversées, mesuré sur **200 cartes de test jamais vues pendant l'entraînement**.

| Agent | Score moyen | Médiane | Meilleur |
|---|---|---|---|
| Aléatoire | 1.9 | 2 | 7 |
| Règles écrites à la main (`ai.py`) | 39.9 | 32.5 | 136 |
| **Q-learning (30 000 épisodes)** | **61.5** | **68** | **166** |

| Courbe d'apprentissage | Comparaison des agents | Effet de γ |
|---|---|---|
| ![](results/courbe_q_table.png) | ![](results/comparaison_agents.png) | ![](results/effet_gamma.png) |

La courbe d'entraînement est plus basse que le score final : pendant l'entraînement l'agent explore encore (ε ≥ 0.02), pendant l'évaluation il exploite seulement (ε = 0).

## Modélisation (MDP)

| Élément | Choix |
|---|---|
| **State** | Pour chacune des 5 actions, le niveau de danger de la case visée : `bloqué` (arbre, bord), `libre`, `serré` (véhicule ou train proche), `mortel` (collision, eau, aigle). Plus le côté de l'ouverture la plus proche quand des arbres bloquent la rangée devant. Au plus 4⁴ × 3 × 3 = 2304 états, 865 rencontrés. |
| **Actions** | haut, gauche, droite, bas, attendre. Une décision toutes les 0,18 s. |
| **Reward** | +1 par nouvelle rangée atteinte, -10 en cas de mort (écrasé, noyé, attrapé par l'aigle). |
| **Épisode** | Une partie, jusqu'à la mort ou 1500 décisions maximum. |
| **Transitions P** | Inconnues de l'agent : apprentissage **model-free**. |

La perception (`perception.py`) décrit ce qui va arriver, jamais quoi faire : c'est la Q-table qui apprend la décision. On donne à l'agent l'impact des règles (reward), pas les règles.

## Algorithme

Q-learning tabulaire avec politique ε-greedy (`agent_q.py`) :

```
Q(s, a) ← Q(s, a) + α [ r + γ max_a' Q(s', a') − Q(s, a) ]
```

| Hyperparamètre | Valeur |
|---|---|
| α (learning rate) | 0.1 |
| γ (discount factor) | 0.95 |
| ε (exploration) | 1.0 → 0.02, décroissance exponentielle sur 80 % de l'entraînement |
| Épisodes | 30 000 (environ 8 minutes de calcul) |

L'entraînement utilise le **vrai jeu** (`game.py`) sans affichage ni son (`rl_env.py`), avec le même pas de décision qu'en jeu. La Q-table apprise est sauvegardée dans `results/q_table.json`.

**Ce qu'on a ajouté par rapport à l'algorithme de base :** décroissance de ε, expérience sur γ (γ = 0.5 donne 32.8 contre 55.2 pour γ = 0.95, à 15 000 épisodes), comparaison avec un agent à règles et un agent aléatoire sur des cartes de test, panneau en jeu qui montre ce que voit l'agent et ses Q-valeurs en direct.

## Lancer

```bash
pip install -r requirements.txt
python main.py                 # jouer ; touche I : humain -> IA Q-learning -> IA à règles
python train.py                # ré-entraîner l'agent (30 000 épisodes par défaut)
python evaluate.py --parties 200   # comparer les agents sur des cartes de test
```

Expérience sur γ :

```bash
python train.py --episodes 15000 --gamma 0.5 --sortie results/q_gamma05.json
python evaluate.py --q_table results/q_gamma05.json
```

Contrôles : flèches / ZQSD / WASD, P pause, R rejouer, C changer de personnage (écran titre), Échap quitter.

## Structure

| Fichier | Rôle |
|---|---|
| `main.py` | Point d'entrée (fenêtre, boucle de jeu) |
| `game.py`, `world.py`, `player.py` | Règles du jeu, génération du monde |
| `renderer.py`, `sprites.py`, `sounds.py` | Rendu isométrique, HUD, sons générés |
| `perception.py` | État discret de l'agent (danger par action) |
| `agent_q.py` | Agent Q-learning (Q-table, ε-greedy, mise à jour) |
| `rl_env.py` | Environnement d'entraînement sans affichage |
| `train.py`, `evaluate.py` | Entraînement, évaluation, figures |
| `ai.py` | Agent de référence à règles écrites à la main (non appris) |

## Limites et suite

- L'état est une abstraction choisie à la main : l'agent ne voit pas l'écran. Pour apprendre directement à partir des pixels, il faudrait passer au **Deep Q-learning (DQN)**, où un réseau de neurones remplace la Q-table.
- Sur 200 parties de test : 49 % des morts sur une route, 22 % sur une voie ferrée, 19 % dans l'eau. Dans 143 cas sur 200, toutes les actions étaient déjà bloquées ou mortelles à la dernière décision : l'agent s'était piégé un ou deux coups plus tôt, ce que sa perception à court terme ne voit pas.

## Auteurs

Daris MBAU et ses collègues, ENSISA 2A IR.
