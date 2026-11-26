# CrossyQ - Reinforcement Learning

Un agent apprend tout seul à traverser routes, rivières et voies ferrées, grâce au **Q-learning**.
Projet du cours *Artificial Intelligence and Reinforcement Learning* (ENSISA, 2A Informatique & Réseaux, 2026-2027).

![Agent Q-learning en action](results/demo.gif)

> Jeu original codé en Python avec Pygame (graphismes en cubes générés par le code). Inspiré de Crossy Road, sans lien avec Hipster Whale.

## Démarrer en 3 commandes

Il faut **Python 3.10 ou plus récent**.

```bash
git clone https://github.com/darismbau/crossyq-reinforcement-learning.git
cd crossyq-reinforcement-learning
pip install -r requirements.txt
python main.py
```

Sur l'écran titre, appuyer sur **I** pour laisser jouer l'IA. Chaque appui sur I change de joueur :

| Mode | Qui joue |
|---|---|
| Joueur humain | vous, au clavier |
| IA : Q-learning | l'agent entraîné (Q-table dans `results/q_table.json`) |
| IA : règles écrites à la main | un agent de comparaison, qui n'apprend rien |

En mode Q-learning, le panneau en bas à gauche montre en direct ce que voit l'agent (danger de chaque action) et ses Q-valeurs. L'action entourée en jaune est celle qu'il choisit.

**Contrôles :** flèches, ZQSD ou WASD pour bouger, Espace pour avancer, P pause, R rejouer, C changer de personnage (écran titre), Échap quitter.

**Optionnel :** environnement virtuel avant `pip install` : `python -m venv .venv`, puis `.venv\Scripts\activate` (Windows) ou `source .venv/bin/activate` (Linux, macOS).

## Le Q-learning en 2 minutes

Le Reinforcement Learning, c'est apprendre par essai-erreur. L'agent ne connaît pas les règles du jeu : il essaie une action, observe ce qui se passe, et reçoit une **reward** (une note). Il cherche à maximiser la somme des rewards sur toute la partie.

Le **Q-learning** garde un tableau, la **Q-table**. Pour chaque situation (state `s`) et chaque action `a`, la case `Q(s, a)` estime "combien je vais gagner au total si je fais `a` maintenant, puis que je joue bien". Après chaque action, l'agent corrige la case concernée :

```
Q(s, a) ← Q(s, a) + α [ r + γ max_a' Q(s', a') − Q(s, a) ]
```

| Symbole | Sens | Valeur |
|---|---|---|
| `r` | reward reçue après l'action | +1 par rangée gagnée, -10 à la mort |
| `s'` | nouvelle situation après l'action | |
| `max_a' Q(s', a')` | ce qu'on peut espérer de mieux ensuite | |
| `α` (learning rate) | vitesse de correction | 0.1 |
| `γ` (discount factor) | importance du futur (0 = seulement l'immédiat, 1 = tout le futur) | 0.95 |

Pour découvrir de bonnes actions, l'agent suit une politique **ε-greedy** : avec la probabilité ε il joue au hasard (exploration), sinon il prend l'action de plus grande Q-valeur (exploitation). ε part de 1 (tout au hasard) et descend à 0.02 au fil de l'entraînement. En jeu, ε = 0 : l'agent applique ce qu'il a appris.

## Ce qu'on a repris du cours

| Notion du cours (séance 3) | Dans le projet |
|---|---|
| Agent, environnement, state, action, reward | Le poulet, le jeu, la perception, 5 actions, +1 / -10 |
| Épisode | Une partie, jusqu'à la mort ou 1500 décisions |
| Propriété de Markov | L'état contient tout ce qui compte pour la suite : danger de chaque case, y compris les véhicules qui arrivent |
| Model-free | L'agent ne connaît pas les probabilités de transition, il apprend par l'expérience |
| ε-greedy, exploration / exploitation | ε décroissant de 1 à 0.02 |
| Discount factor γ | Expérience : γ = 0.5 rend l'agent "myope" (score 32.8 contre 55.2 avec γ = 0.95) |
| Q-learning, Q-table | `agent_q.py` |
| Limite de la Q-table, Deep Q-learning | Pour apprendre depuis les pixels, il faudrait un DQN (piste d'amélioration) |

## Modélisation

| Élément | Choix |
|---|---|
| **State** | Pour chacune des 5 actions, le danger de la case visée : `bloqué` (arbre, bord), `libre`, `serré` (véhicule ou train proche), `mortel` (collision, eau, aigle). Plus le côté de l'ouverture la plus proche quand des arbres bloquent la rangée devant. Au plus 2304 états, 865 rencontrés. |
| **Actions** | haut, gauche, droite, bas, attendre. Une décision toutes les 0,18 s. |
| **Reward** | +1 par nouvelle rangée atteinte, -10 à la mort (écrasé, noyé, attrapé par l'aigle). |
| **Épisode** | Une partie, jusqu'à la mort ou 1500 décisions. |

La perception (`perception.py`) dit ce qui va arriver, jamais quoi faire : c'est la Q-table qui apprend la décision.

## Résultats

Score = nombre de rangées traversées, sur **200 cartes jamais vues pendant l'entraînement**.

| Agent | Score moyen | Médiane | Meilleur |
|---|---|---|---|
| Aléatoire | 1.9 | 2 | 7 |
| Règles écrites à la main (`ai.py`) | 39.9 | 32.5 | 136 |
| **Q-learning (30 000 épisodes)** | **61.5** | **68** | **166** |

| Courbe d'apprentissage | Comparaison des agents | Effet de γ |
|---|---|---|
| ![](results/courbe_q_table.png) | ![](results/comparaison_agents.png) | ![](results/effet_gamma.png) |

La courbe d'entraînement est plus basse que le score final : pendant l'entraînement l'agent explore encore (ε ≥ 0.02), pendant l'évaluation il n'explore plus (ε = 0).

## Ré-entraîner et évaluer

```bash
python train.py                    # 30 000 épisodes (environ 8 minutes), écrase results/q_table.json
python evaluate.py --parties 200   # aléatoire vs règles vs Q-learning sur les mêmes cartes
```

L'entraînement utilise le **vrai jeu** (`game.py`) sans fenêtre ni son (`rl_env.py`), avec le même rythme de décision qu'en jeu.

Expérience sur γ :

```bash
python train.py --episodes 15000 --gamma 0.5 --sortie results/q_gamma05.json
python evaluate.py --q_table results/q_gamma05.json
```

## Organisation du code

| Fichier | Rôle |
|---|---|
| `main.py` | Point d'entrée : fenêtre et boucle de jeu |
| `game.py` | Règles : sauts, collisions, mort, score, caméra, modes de jeu |
| `world.py`, `player.py` | Génération des rangées, données du joueur |
| `renderer.py`, `sprites.py`, `sounds.py` | Dessin isométrique, HUD, sons générés |
| `settings.py`, `utils.py` | Constantes et petites fonctions |
| `ai.py` | Agent de comparaison à règles écrites à la main |
| `perception.py` | État discret de l'agent |
| `agent_q.py` | Agent Q-learning : Q-table, ε-greedy, mise à jour |
| `rl_env.py` | Le jeu sans affichage, pour l'entraînement |
| `train.py`, `evaluate.py` | Entraînement, évaluation, figures |
| `results/` | Q-tables entraînées, courbes, GIF de démo |

## Limites et suite

- L'état est choisi à la main : l'agent ne voit pas l'écran. Pour apprendre directement depuis les pixels, il faudrait passer au **Deep Q-learning (DQN)**, où un réseau de neurones remplace la Q-table.
- Sur 200 parties de test : 49 % des morts sur une route, 22 % sur une voie ferrée, 19 % dans l'eau. Dans 143 cas sur 200, toutes les actions étaient déjà bloquées ou mortelles à la dernière décision : l'agent s'était piégé un ou deux coups plus tôt, ce que sa perception à court terme ne voit pas.

## Auteurs

Projet de groupe, ENSISA 2A Informatique & Réseaux.
