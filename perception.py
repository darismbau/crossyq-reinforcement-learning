"""Perception de l'agent : transforme la situation du jeu en un ÉTAT discret (state) pour la Q-table.

L'état décrit, pour chaque action possible, le niveau de danger de la case visée :
    BLOQUE (arbre, bord)  |  LIBRE  |  SERRE (véhicule proche)  |  MORTEL (collision, eau, aigle)
+ le côté de l'ouverture la plus proche quand la rangée devant est bloquée par des arbres.

La perception dit "ce qui va se passer", jamais "quoi faire" : c'est la Q-table qui apprend la décision.
"""
from ai import CrossyAI
from settings import HOP_T, AI_STEP

BLOQUE, LIBRE, SERRE, MORTEL = 0, 1, 2, 3
DEPLACEMENTS = ((0, 1), (-1, 0), (1, 0), (0, -1))      # haut, gauche, droite, bas
HORIZON = 6                                            # nombre d'instants testés dans le futur
VUE_LOIN = {"rail": 1.2, "road": 0.6}                  # anticipation (s) : un train arrive très vite
_capteur = CrossyAI()                                  # on réutilise ses prédictions de trajectoires


def niveau(marge):
    """Convertit une marge de sécurité (en cases) en niveau de danger."""
    if marge <= 0.12:
        return MORTEL
    return SERRE if marge < 1.0 else LIBRE


def marge_case(jeu, rangee, x, y, t, derive):
    """Marge de sécurité si le joueur se trouve en (x, y) à l'instant t (derive = temps passé sur la bûche)."""
    m = y - (jeu.cam_y + jeu.creep() * t - 1.0)        # distance à l'aigle (la caméra avance toute seule)
    if rangee is None:
        return m
    if rangee.kind == "road":
        m = min(m, CrossyAI._road_clearance(rangee, x, t))
    elif rangee.kind == "rail":
        m = min(m, CrossyAI._rail_clearance(rangee, x, t))
    elif rangee.kind == "river":                       # la bûche emporte le joueur vers le bord
        m = min(m, 5.4 - abs(x + rangee.dir * rangee.speed * derive))
    return m


def menace_lointaine(rangee, x, t0):
    """Vrai si un train / véhicule passera sur la case x un peu plus tard (on risque d'y être encore)."""
    duree = VUE_LOIN.get(rangee.kind) if rangee is not None else None
    if duree is None:
        return False
    for k in range(1, 9):
        t = t0 + duree * k / 8
        m = CrossyAI._road_clearance(rangee, x, t) if rangee.kind == "road" else CrossyAI._rail_clearance(rangee, x, t)
        if m <= 0.12:
            return True
    return False


def danger_attente(jeu):
    """Danger si l'agent reste sur place jusqu'à sa prochaine possibilité de bouger."""
    p = jeu.p
    rangee = jeu.world.rows.get(round(p.y))
    fin = AI_STEP + HOP_T
    d = niveau(min(marge_case(jeu, rangee, p.x, p.y, fin * k / HORIZON, fin * k / HORIZON)
                   for k in range(1, HORIZON + 1)))
    return SERRE if d == LIBRE and menace_lointaine(rangee, p.x, fin) else d


def danger_deplacement(jeu, dx, dy):
    """Danger d'un saut (dx, dy) : pendant le saut, puis en attendant la décision suivante."""
    cible = _capteur._target(jeu, dx, dy)
    if cible is None:
        return BLOQUE
    x, y, rangee = cible
    if rangee.kind == "grass" and round(x) in rangee.trees:
        return BLOQUE
    if not _capteur._valid_landing(jeu, rangee, x, HOP_T):
        return MORTEL                                  # atterrissage dans l'eau
    sur, marge = _capteur._path_is_safe(jeu, x, y, HOP_T)
    if not sur:
        return MORTEL                                  # véhicule ou train pendant le saut
    for k in range(1, HORIZON + 1):                    # immobile après l'atterrissage
        t = HOP_T + AI_STEP * k / HORIZON
        marge = min(marge, marge_case(jeu, rangee, x, y, t, t - HOP_T))
    d = niveau(marge)
    return SERRE if d == LIBRE and menace_lointaine(rangee, x, HOP_T + AI_STEP) else d


def ouverture(jeu):
    """-1 / 0 / +1 : côté de la case libre la plus proche sur la rangée devant (arbres, nénuphars)."""
    p = jeu.p
    rangee = jeu.world.rows.get(round(p.y) + 1)
    if rangee is None or rangee.kind not in ("grass", "pads"):
        return 0
    x = round(p.x)
    libres = [c for c in range(-4, 5) if jeu.world.standable(rangee, c)]
    if not libres:
        return 0
    c = min(libres, key=lambda c: (abs(c - x), c))
    return (c > x) - (c < x)


def percevoir(jeu):
    """État discret : (haut, gauche, droite, bas, attendre, ouverture). Au plus 4^4 x 3 x 3 = 2304 états."""
    return tuple(danger_deplacement(jeu, dx, dy) for dx, dy in DEPLACEMENTS) + (danger_attente(jeu), ouverture(jeu))
