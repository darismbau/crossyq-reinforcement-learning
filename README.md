# CrossyQ - Reinforcement Learning

Un agent apprend tout seul à traverser routes, rivières et voies ferrées. Deux algorithmes **model-free** du cours, l'un après l'autre : le **Q-learning** (une Q-table), puis le **Deep Q-Network (DQN)** (un réseau de neurones), qui est notre agent final.
Projet du cours *Artificial Intelligence and Reinforcement Learning* (ENSISA, 2A Informatique & Réseaux, 2026-2027).

![Agent en action](results/demo.gif)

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
| IA : Deep Q-Network | l'agent final, un réseau de neurones entraîné (`results/dqn.npz`) |
| IA : Q-learning | le premier agent, une Q-table (`results/q_table.json`) |
| IA : règles écrites à la main | un agent de comparaison, qui n'apprend rien |

En mode DQN ou Q-learning, le panneau en bas à gauche montre en direct le danger de chaque action et les Q-valeurs de l'agent. L'action entourée en jaune est celle qu'il choisit.

**Contrôles :** flèches, ZQSD ou WASD pour bouger, Espace pour avancer, P pause, R rejouer, C changer de personnage (écran titre), Échap quitter.

**Optionnel :** environnement virtuel avant `pip install` : `python -m venv .venv`, puis `.venv\Scripts\activate` (Windows) ou `source .venv/bin/activate` (Linux, macOS).

## Résultats

Score = nombre de rangées traversées, sur **200 cartes jamais vues pendant l'entraînement** (les mêmes pour tous les agents).

| Agent | Score moyen | Médiane | Meilleur |
|---|---|---|---|
| Aléatoire | 1.7 | 1 | 8 |
| Règles écrites à la main (`ai.py`) | 40.1 | 32.5 | 165 |
| Q-learning (Q-table, 30 000 parties) | 61.4 | 64.5 | 162 |
| **DQN (réseau de neurones, 1 million de pas)** | **92.1** | **93** | **225** |

Sur 1000 autres cartes : Q-learning 56.6 de moyenne, DQN 92.3. Le DQN fait **environ 60 % de mieux** que le Q-learning.

| Comparaison des agents | Apprentissage du DQN | Apprentissage du Q-learning |
|---|---|---|
| ![](results/comparaison_agents.png) | ![](results/courbe_dqn.png) | ![](results/courbe_q_table.png) |

Les courbes d'entraînement sont plus basses que les scores finaux : pendant l'entraînement l'agent explore encore (ε ≥ 0.02), pendant l'évaluation il n'explore plus (ε = 0).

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

**Sa limite.** Une Q-table a une case par situation : l'état doit rester petit. Le nôtre décrit seulement le danger des 5 cases voisines (865 situations rencontrées). L'agent ne voit pas plus loin qu'un coup, et plus d'entraînement n'y change rien (60 000 parties font moins bien que 30 000).

## Le DQN : remplacer la Q-table par un réseau de neurones

Même principe, même cible `r + γ max Q(s', a')`, même ε-greedy. Mais `Q(s, a)` est calculé par un **réseau de neurones** au lieu d'être lu dans un tableau. Le réseau généralise : deux situations proches donnent des Q-valeurs proches, même s'il n'a jamais vu l'une des deux. On peut donc lui donner une observation beaucoup plus riche.

**Ce qu'il voit** (`observation.py`, 392 nombres) : une grille de 7 colonnes sur 6 rangées autour du poulet (1 derrière, 4 devant). Pour chaque case : bord du terrain, arbre, et sa sécurité à 6 instants futurs, de 0 à 0,9 s (+1 sûr, 0 véhicule proche, -1 mort : véhicule, train, eau). Plus le type de chaque rangée, la distance à l'aigle et la perception de la Q-table. Il voit donc plusieurs coups à l'avance.

**Le réseau** (`agent_dqn.py`, écrit avec numpy seulement) : 392 entrées, 2 couches cachées de 256 neurones (ReLU), 5 sorties = `Q(s, haut)`, `Q(s, gauche)`, ..., `Q(s, attendre)`.

**Les ingrédients du DQN :**

| Ingrédient | Pourquoi |
|---|---|
| **Replay buffer** (200 000 transitions) | On apprend sur des paquets de 64 transitions tirées au hasard dans le passé, pas seulement sur la dernière : les exemples sont moins corrélés et chacun sert plusieurs fois. |
| **Target network** | Une copie figée du réseau calcule la cible `r + γ max Q(s', a')`, recopiée tous les 2000 pas. Sans elle, la cible bouge à chaque correction et l'apprentissage diverge. |
| **Double DQN** | Le réseau choisit `a'`, la copie l'évalue : évite de surestimer les Q-valeurs. |
| **Perte de Huber + Adam** | Descente de gradient stable sur l'erreur `Q(s, a) − cible`. |

Réglages : γ = 0.99, learning rate 2.5e-4, ε de 1 à 0.02 sur les 300 000 premiers pas, 1 million de pas (environ 16 000 parties). Pendant l'entraînement, le réseau est testé sur 40 cartes de validation tous les 50 000 pas et on garde le meilleur.

## Ce qu'on a repris du cours

| Notion du cours (séance 3) | Dans le projet |
|---|---|
| Agent, environnement, state, action, reward | Le poulet, le jeu, la perception / l'observation, 5 actions, +1 / -10 |
| Épisode | Une partie, jusqu'à la mort ou 1500 décisions |
| Propriété de Markov | L'état contient ce qui compte pour la suite : où seront les véhicules, les trains, les bûches |
| Model-free | Aucun des deux agents ne connaît les probabilités de transition, ils apprennent par l'expérience |
| ε-greedy, exploration / exploitation | ε décroissant de 1 à 0.02 |
| Discount factor γ | Expérience : γ = 0.5 rend l'agent Q-learning "myope" (score 32.8 contre 55.2 avec γ = 0.95) |
| Q-learning, Q-table | `agent_q.py` |
| Limite de la Q-table, Deep Q-learning (DQN) | `agent_dqn.py` : +60 % par rapport à la Q-table |

## Modélisation

| Élément | Q-learning | DQN |
|---|---|---|
| **State** | Danger de la case visée par chacune des 5 actions (`bloqué`, `libre`, `serré`, `mortel`) + côté de l'ouverture. Au plus 2304 états. | Grille 7 x 6 autour du poulet, sécurité de chaque case à 6 instants, 392 nombres réels. |
| **Actions** | haut, gauche, droite, bas, attendre. Une décision toutes les 0,18 s. | idem |
| **Reward** | +1 par nouvelle rangée atteinte, -10 à la mort. | idem |
| **Q(s, a)** | Une case de la Q-table | Une sortie du réseau |

L'observation dit ce qui va arriver, jamais quoi faire : c'est l'apprentissage qui trouve la décision.

## Ré-entraîner et évaluer

```bash
python train_dqn.py                # DQN, 1 million de pas (environ 30 minutes), écrase results/dqn.npz
python train.py                    # Q-learning, 30 000 parties (environ 8 minutes), écrase results/q_table.json
python evaluate.py --parties 200   # aléatoire vs règles vs Q-learning vs DQN, sur les mêmes cartes
```

L'entraînement utilise le **vrai jeu** (`game.py`) sans fenêtre ni son (`rl_env.py`), avec le même rythme de décision qu'en jeu. Pour essayer d'autres réglages sans écraser l'agent fourni : `python train_dqn.py --sortie results/essai.npz` puis `python evaluate.py --dqn results/essai.npz`.

## Organisation du code

| Fichier | Rôle |
|---|---|
| `main.py` | Point d'entrée : fenêtre et boucle de jeu |
| `game.py` | Règles : sauts, collisions, mort, score, caméra, modes de jeu |
| `world.py`, `player.py` | Génération des rangées, données du joueur |
| `renderer.py`, `sprites.py`, `sounds.py` | Dessin isométrique, HUD, sons générés |
| `settings.py`, `utils.py` | Constantes et petites fonctions |
| `ai.py` | Agent de comparaison à règles écrites à la main |
| `perception.py`, `agent_q.py`, `train.py` | Q-learning : état discret, Q-table, entraînement |
| `observation.py`, `agent_dqn.py`, `train_dqn.py` | DQN : observation, réseau + replay buffer + target network, entraînement |
| `rl_env.py` | Le jeu sans affichage, pour l'entraînement |
| `evaluate.py` | Comparaison des agents, figures |
| `results/` | Agents entraînés, courbes, GIF de démo |

## Limites et suite

- Le DQN meurt encore : sa vision s'arrête à 4 rangées devant et moins d'une seconde dans le futur. Une vision plus large (6 rangées, 1,3 s) a donné 83.6 au lieu de 92.3 : plus d'entrées demandent plus d'entraînement.
- L'observation est construite à la main à partir de l'état du jeu. L'étape suivante serait d'apprendre directement depuis les pixels avec un réseau convolutif, comme le DQN d'origine sur les jeux Atari, mais il faudrait beaucoup plus de calcul (GPU).
- Le DQN est moins régulier que le Q-learning : son score de validation oscille pendant l'entraînement, d'où la sauvegarde du meilleur réseau.

## Auteurs

Projet de groupe, ENSISA 2A Informatique & Réseaux.
