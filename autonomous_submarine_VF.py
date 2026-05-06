"""
submarine_sonar_nav.py
Navigation par écart de position (point A → point B) avec évitement
sonar local + DYNAMIQUE RÉALISTE D'UN SOUS-MARIN.

================================================================
5 entrées (commandes du pilote)
================================================================
  thrust   ∈ [-1, +1]   poussée de l'hélice (-1 = pleine arrière, +1 = pleine avant)
  ballast  ∈ [ 0, +1]   remplissage des ballasts (0 = vide → flotte ;
                                                  1 = plein → coule ;
                                                  0.5 = neutre = stationnaire)
  stern    ∈ [-1, +1]   barres de plongée ARRIÈRE (commande principale de tangage)
  bow      ∈ [-1, +1]   barres de plongée AVANT  (commande secondaire de tangage)
  rudder   ∈ [-1, +1]   gouvernail / safran (lacet, cap)

Convention de signe : +1 sur stern ou bow → CABRER (nez en haut).
                      +1 sur rudder       → BARRE À DROITE (yaw décroît).

================================================================
14 sorties observables
================================================================
   1. x                position monde X (m)
   2. y                position monde Y (m)
   3. z                position monde Z (m)        (Z = altitude, surface = WORLD_D)
   4. roll             roulis (deg)
   5. pitch            tangage (deg)
   6. yaw              lacet  (deg, [0, 360[)
   7. speed            vitesse longitudinale |u| (m/s)
   8. stern_angle      angle réel des barres arrière (deg)
   9. bow_angle        angle réel des barres avant   (deg)
  10. rudder_angle     angle réel du gouvernail      (deg)
  11. ballast_level    niveau réel des ballasts      (0..1)
  12. propeller_speed  régime hélice (RPM)
  13. horizontal_speed √(vx² + vy²) (m/s)
  14. vertical_speed   vz monde     (m/s)

PRINCIPE PHYSIQUE
-----------------
- Chaque actionneur suit sa consigne via un filtre du 1er ordre (τ).
- Les gouvernes (stern / bow / rudder) ne créent du couple que
  proportionnellement à la vitesse longitudinale.
- Le sous-marin se déplace le long de son axe corps :
        v_world = speed * (cos yaw·cos pitch, sin yaw·cos pitch, sin pitch)
- La flottabilité ajoute une vitesse verticale indépendante
  (différence ballast - neutre).
- Roulis : banking modéré induit par le virage (esthétique).

MODES
-----
  MANUEL    pilotage des 5 commandes au clavier
  AUTONOME  le sous-marin se dirige en permanence vers le point B :
            la vitesse désirée est dictée par l'écart de position
            (goal - sub). Si le sonar voit un obstacle plus près que
            SAFETY_DISTANCE, une déviation locale est mélangée à la
            direction nominale (manœuvre d'évitement) tout en gardant
            le cap général vers B. À l'arrivée (d < ARRIVAL_RADIUS),
            les commandes sont coupées.

CONTRÔLES MANUEL
----------------
  ↑ / ↓       thrust  + / -                (incrémental, conservé)
  Q / D       rudder  gauche / droite      (maintenu, recentre au relâchement)
  Z / S       stern   cabrer / piquer      (maintenu)
  I / K       bow     cabrer / piquer      (maintenu)
  + / -       ballast remplir / vidanger   (incrémental, conservé)
  ESPACE      mise au neutre (thrust=0, ballast=0.5)
  TAB         basculer  MANUEL ↔ AUTONOME
  LMB drag    orbiter la caméra
  Molette     zoom
  ESC     quitter
"""

import sys, math
import numpy as np

from direct.showbase.ShowBase import ShowBase
from direct.showbase.ShowBaseGlobal import globalClock
from direct.gui.OnscreenText import OnscreenText
from direct.task import Task
from panda3d.core import (
    LColor, LineSegs, CardMaker,
    GeomVertexFormat, GeomVertexData, GeomVertexWriter,
    Geom, GeomPoints, GeomNode,
    AmbientLight, DirectionalLight,
    TransparencyAttrib, TextNode,
    RenderModeAttrib,
)


# =====================================================================
# Volume du monde
# =====================================================================
WORLD_W, WORLD_H, WORLD_D = 200, 200, 100
SURFACE_Z          = WORLD_D
SONAR_PORTEE_MAX   = 100.0
N_RAY_PHI          = 50
N_RAY_THETA        = 50
REFRESH_SONAR      = 15

# =====================================================================
# Navigation : pilotage par écart de position (point A → point B)
# =====================================================================
ARRIVAL_RADIUS      = 0.1   # m — tolérance d'arrivée autour du point B
SAFETY_DISTANCE     = 20.0  # m — distance sous laquelle un obstacle déclenche l'évitement
AVOID_GAIN          = 1.5   # poids du vecteur d'évitement dans le mix
SPEED_CRUISE        = 5.0   # m/s — vitesse de croisière demandée
SPEED_APPROACH_GAIN = 0.4   # m/s par mètre restant (ralentissement à l'approche)

# =====================================================================
# Physique du sous-marin
# =====================================================================
# --- limites des actionneurs ---
MAX_PROP_RPM     = 200.0
MAX_STERN_ANGLE  = math.radians(25.0)
MAX_BOW_ANGLE    = math.radians(25.0)
MAX_RUDDER_ANGLE = math.radians(30.0)
BALLAST_NEUTRAL  = 0.5

# --- constantes de temps des actionneurs (1er ordre, en s) ---
TAU_PROP    = 3.0
TAU_BALLAST = 8.0
TAU_STERN   = 0.7
TAU_BOW     = 0.7
TAU_RUDDER  = 0.5
TAU_ROLL    = 1.5

# --- coefficients hydrodynamiques ---
K_THRUST     = 1.2     # accel max longitudinale (m/s²) à pleine RPM
K_DRAG_FWD   = 0.020   # traînée quadratique avant
K_BUOY       = 4.0     # accel verticale par unité d'écart de ballast (m/s²)
K_DRAG_VERT  = 0.5     # traînée quadratique verticale
K_RUDDER     = 0.05    # rad/s de lacet par (rad gouvernail × m/s)
K_STERN      = 0.07    # rad/s de tangage par (rad stern × m/s)
K_BOW        = 0.03    # idem, plus faible (surface plus petite)
K_ROLL_BANK  = 0.6     # rad de roulis par rad/s de lacet
PITCH_LIMIT  = math.radians(45.0)

# =====================================================================
# Palette
# =====================================================================
COL_BG        = (0.02, 0.05, 0.12, 1)
COL_FLOOR     = (0.03, 0.05, 0.12, 1)
COL_SURFACE   = (0.08, 0.28, 0.60, 0.18)
COL_GRID      = (0.16, 0.30, 0.54, 1)
COL_BOX       = (0.12, 0.22, 0.45, 1)
COL_OBS_FILL  = (0.10, 0.35, 0.82, 0.40)
COL_OBS_RING  = (0.35, 0.65, 1.00, 1)
COL_SUB       = (0.10, 0.72, 0.52, 1)
COL_SUB_TOWER = (0.08, 0.55, 0.40, 1)
COL_SUB_FIN   = (0.95, 0.85, 0.20, 1)
COL_PT_A      = (0.15, 1.00, 0.55, 1)
COL_PT_B      = (1.00, 0.82, 0.10, 1)
COL_RED       = (1.00, 0.15, 0.15, 1)



class Obstacle:
    def __init__(self, cx, cy, cz, r):
        self.cx, self.cy, self.cz = cx, cy, cz
        self.rayon = r


# =====================================================================
# Sonar 3D — inchangé
# =====================================================================
def sonar_scan(sx, sy, sz, obstacles):
    """Rayons sphériques (phi azimut * theta élévation)."""
    pts = []
    phis   = np.linspace(0, 2*np.pi, N_RAY_PHI)
    thetas = np.linspace(0, 2*np.pi, N_RAY_THETA)
    for th in thetas:
        cth = math.cos(th)
        sth = math.sin(th)
        for phi in phis:
            dx = sth * math.cos(phi)
            dy = sth * math.sin(phi)
            dz = cth
            dmax = SONAR_PORTEE_MAX
            for obs in obstacles:
                fx = sx - obs.cx; fy = sy - obs.cy; fz = sz - obs.cz
                b = 2*(fx*dx + fy*dy + fz*dz)
                c = fx*fx + fy*fy + fz*fz - obs.rayon*obs.rayon
                delta = b*b - 4*c
                if delta >= 0:
                    t = (-b - math.sqrt(delta)) / 2.0
                    if 0 < t < dmax:
                        pts.append((sx + t*dx, sy + t*dy, sz + t*dz))
    return pts


# =====================================================================
"""Navigation : produit le VECTEUR VITESSE désiré (m/s) à partir
de l'écart entre la position courante et la position désirée (point B).
Le sonar ne sert qu'à amorcer une manœuvre d'évitement quand un
obstacle est plus près que SAFETY_DISTANCE."""
# =====================================================================
def compute_desired_velocity(sx, sy, sz, sonar_pts, goal):
    """Renvoie (vx, vy, vz, ax, ay, az, avoiding, arrived).
       (vx,vy,vz) : vitesse désirée à transmettre à l'autopilote
       (ax,ay,az) : vecteur d'évitement (pour visualisation)
       avoiding   : True si une manœuvre d'évitement est active
       arrived    : True si le sous-marin est dans le rayon d'arrivée du but
    """
    gx, gy, gz = goal
    dx = gx - sx; dy = gy - sy; dz = gz - sz
    d_goal = math.sqrt(dx*dx + dy*dy + dz*dz) # distance jusqu'au point d'arrivée

    # Arrivée : on ne demande plus aucune vitesse.
    if d_goal < ARRIVAL_RADIUS:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, True

    # Direction nominale = unitaire vers le but.
    nx, ny, nz = dx / d_goal, dy / d_goal, dz / d_goal

    # Vitesse demandée : croisière, qui se réduit à l'approche du but.
    speed_des = min(SPEED_CRUISE, SPEED_APPROACH_GAIN * d_goal)

    # Détection des obstacles trop proches via le sonar.
    ax = ay = az = 0.0
    avoiding = False
    for (hx, hy, hz) in sonar_pts:
        ox = sx - hx; oy = sy - hy; oz = sz - hz
        d = math.sqrt(ox**2 + oy**2 + oz**2)
        if 0.1 < d < SAFETY_DISTANCE:
            w = (SAFETY_DISTANCE - d) / SAFETY_DISTANCE   # ∈ ]0,1]
            ax += w * ox / d
            ay += w * oy / d
            az += w * oz / d
            avoiding = True

    # Mélange : direction vers le but ⊕ déviation d'évitement.
    if avoiding:
        amag = math.sqrt(ax**2 + ay**2 + az**2)
        if amag > 0.0:
            ux, uy, uz = ax / amag, ay / amag, az / amag
        else:
            ux = uy = uz = 0.0
        weight = min(1.0, AVOID_GAIN * amag)
        mx = nx * (1.0 - weight) + ux * weight
        my = ny * (1.0 - weight) + uy * weight
        mz = nz * (1.0 - weight) + uz * weight
        m = math.sqrt(mx**2 + my**2 + mz**2)
        if m > 0.0:
            nx, ny, nz = mx / m, my / m, mz / m

    return (nx * speed_des, ny * speed_des, nz * speed_des,
            ax, ay, az, avoiding, False)


# =====================================================================
# DYNAMIQUE DU SOUS-MARIN
# =====================================================================
class Submarine:
    """Modèle dynamique avec 5 entrées (set_commands) et 14 sorties (outputs)."""

    def __init__(self, x, y, z, yaw):
        self.x, self.y, self.z = x, y, z
        self.roll  = 0.0
        self.pitch = 0.0
        self.yaw   = yaw
        self.speed   = 0.0     # vitesse longitudinale (axe corps)
        self.vz_buoy = 0.0     # vitesse verticale due aux ballasts

        # --- état des actionneurs (valeurs réelles) ---
        self.prop_speed    = 0.0
        self.ballast_level = BALLAST_NEUTRAL
        self.stern_angle   = 0.0
        self.bow_angle     = 0.0
        self.rudder_angle  = 0.0

        # --- 5 commandes courantes ---
        self.thrust_cmd  = 0.0
        self.ballast_cmd = BALLAST_NEUTRAL
        self.stern_cmd   = 0.0
        self.bow_cmd     = 0.0
        self.rudder_cmd  = 0.0

    
    def set_commands(self, thrust=None, ballast=None,
                     stern=None, bow=None, rudder=None):
        """Met à jour les 5 consignes pilote (clamp [-1,+1] ou [0,1])."""
        if thrust  is not None: self.thrust_cmd  = max(-1.0, min(1.0, thrust))
        if ballast is not None: self.ballast_cmd = max( 0.0, min(1.0, ballast))
        if stern   is not None: self.stern_cmd   = max(-1.0, min(1.0, stern))
        if bow     is not None: self.bow_cmd     = max(-1.0, min(1.0, bow))
        if rudder  is not None: self.rudder_cmd  = max(-1.0, min(1.0, rudder))

    
    def step(self, dt):
        """Avance la dynamique d'un pas dt (s)."""
        # 1. Actionneurs : 1er ordre vers la consigne
        prop_target = self.thrust_cmd * MAX_PROP_RPM
        self.prop_speed    += (prop_target              - self.prop_speed   ) * dt / TAU_PROP
        self.ballast_level += (self.ballast_cmd         - self.ballast_level) * dt / TAU_BALLAST
        self.stern_angle   += (self.stern_cmd  * MAX_STERN_ANGLE  - self.stern_angle ) * dt / TAU_STERN
        self.bow_angle     += (self.bow_cmd    * MAX_BOW_ANGLE    - self.bow_angle   ) * dt / TAU_BOW
        self.rudder_angle  += (self.rudder_cmd * MAX_RUDDER_ANGLE - self.rudder_angle) * dt / TAU_RUDDER

        # 2. Vitesse longitudinale = poussée − traînée quadratique
        thrust_acc = K_THRUST * (self.prop_speed / MAX_PROP_RPM)
        drag_fwd   = K_DRAG_FWD * self.speed * abs(self.speed)
        self.speed += (thrust_acc - drag_fwd) * dt

        # 3. Vitesse verticale due aux ballasts (Archimède − traînée)
        buoy_acc = K_BUOY * (BALLAST_NEUTRAL - self.ballast_level)
        drag_v   = K_DRAG_VERT * self.vz_buoy * abs(self.vz_buoy)
        self.vz_buoy += (buoy_acc - drag_v) * dt

        # 4. Lacet : gouvernail × vitesse  (signe : rudder>0 → tribord)
        yaw_rate    = -K_RUDDER * self.rudder_angle * self.speed
        self.yaw   += yaw_rate * dt

        # 5. Tangage : (stern + bow) × vitesse, signe = "+ → cabrer"
        pitch_rate  = (K_STERN * self.stern_angle + K_BOW * self.bow_angle) * self.speed
        self.pitch += pitch_rate * dt
        self.pitch  = max(-PITCH_LIMIT, min(PITCH_LIMIT, self.pitch))

        # 6. Roulis : banking induit par le virage
        roll_target = -K_ROLL_BANK * yaw_rate
        self.roll  += (roll_target - self.roll) * dt / TAU_ROLL

        # 7. Position : déplacement le long de l'axe corps + ballast vertical
        cy_, sy_ = math.cos(self.yaw),   math.sin(self.yaw)
        cp_, sp_ = math.cos(self.pitch), math.sin(self.pitch)
        fwd_x, fwd_y, fwd_z = cy_*cp_, sy_*cp_, sp_

        self.x += self.speed * fwd_x * dt
        self.y += self.speed * fwd_y * dt
        self.z += (self.speed * fwd_z + self.vz_buoy) * dt

        # 8. Bornes du monde (rebond mou)
        if self.x < 1.0:           self.x = 1.0;          self.speed *= 0.5
        if self.x > WORLD_W - 1:   self.x = WORLD_W - 1;  self.speed *= 0.5
        if self.y < 1.0:           self.y = 1.0;          self.speed *= 0.5
        if self.y > WORLD_H - 1:   self.y = WORLD_H - 1;  self.speed *= 0.5
        if self.z < 1.0:           self.z = 1.0;          self.vz_buoy = max(0.0, self.vz_buoy)
        if self.z > WORLD_D - 1:   self.z = WORLD_D - 1;  self.vz_buoy = min(0.0, self.vz_buoy)

    # -----------------------------------------------------------------
    @property
    def horizontal_speed(self):
        return abs(self.speed) * math.cos(self.pitch)

    @property
    def vertical_speed(self):
        return self.speed * math.sin(self.pitch) + self.vz_buoy

    def outputs(self):
        """Renvoie un dict des 14 sorties observables."""
        return {
            "x": self.x, "y": self.y, "z": self.z,
            "roll":  math.degrees(self.roll),
            "pitch": math.degrees(self.pitch),
            "yaw":   math.degrees(self.yaw) % 360,
            "speed": abs(self.speed),
            "stern_angle":      math.degrees(self.stern_angle),
            "bow_angle":        math.degrees(self.bow_angle),
            "rudder_angle":     math.degrees(self.rudder_angle),
            "ballast_level":    self.ballast_level,
            "propeller_speed":  self.prop_speed,
            "horizontal_speed": self.horizontal_speed,
            "vertical_speed":   self.vertical_speed,
        }


# =====================================================================
# AUTOPILOTE — convertit un vecteur vitesse désiré en 5 commandes pilote.
# =====================================================================
def autopilot(sub, des_vx, des_vy, des_vz):
    des_speed = math.sqrt(des_vx*des_vx + des_vy*des_vy + des_vz*des_vz)
    if des_speed < 1e-3:
        return 0.0, BALLAST_NEUTRAL, 0.0, 0.0, 0.0

    des_yaw   = math.atan2(des_vy, des_vx)
    des_pitch = math.atan2(des_vz, math.hypot(des_vx, des_vy))

    # erreurs angulaires repliées dans [-π, π]
    yaw_err   = math.atan2(math.sin(des_yaw - sub.yaw),
                           math.cos(des_yaw - sub.yaw))
    pitch_err = des_pitch - sub.pitch
    speed_err = des_speed - sub.speed

    # --- thrust : feed-forward d'équilibre + correction P sur la vitesse ---
    cruise = K_DRAG_FWD / K_THRUST * des_speed * abs(des_speed)
    thrust_cmd = max(0.0, min(1.0, cruise + 0.4 * speed_err))

    # --- rudder : signe inversé car yaw_rate = -K * rudder * v ---
    rudder_cmd = max(-1.0, min(1.0, -1.6 * yaw_err))

    # --- stern : asservissement principal de tangage ---
    stern_cmd  = max(-1.0, min(1.0,  2.5 * pitch_err))

    # --- bow : appoint, plus actif à basse vitesse ---
    low_v   = max(0.0, 1.0 - sub.speed / 4.0)
    bow_cmd = max(-1.0, min(1.0,  1.5 * pitch_err * (0.4 + low_v)))

    # --- ballast : neutre, les barres font le travail ---
    ballast_cmd = BALLAST_NEUTRAL

    return thrust_cmd, ballast_cmd, stern_cmd, bow_cmd, rudder_cmd


# =====================================================================
def make_point_cloud(points):
    fmt = GeomVertexFormat.getV3c4()
    vdata = GeomVertexData("pts", fmt, Geom.UHDynamic)
    vdata.setNumRows(len(points))
    vw = GeomVertexWriter(vdata, "vertex")
    cw = GeomVertexWriter(vdata, "color")
    prim = GeomPoints(Geom.UHDynamic)
    for i, (x, y, z) in enumerate(points):
        vw.addData3f(x, y, z)
        cw.addData4f(1.0, 0.15, 0.15, 1.0)
        prim.addVertex(i)
    geom = Geom(vdata); geom.addPrimitive(prim)
    node = GeomNode("cloud"); node.addGeom(geom)
    return node


# =====================================================================
# Application Panda3D
# =====================================================================
class SubApp(ShowBase):
    def __init__(self):
        super().__init__()
        self.setBackgroundColor(*COL_BG)
        self.disableMouse()

        # Modèle dynamique
        self.sub = Submarine(5.0, 5.0, 50.0, yaw=math.radians(45.0))

        self.modes    = ["manuel", "sonar"]
        self.mode_idx = 1                                       # commence en autonome
        self.mode     = self.modes[self.mode_idx]

        # Touches
        self.keys = {k: False for k in
                     ["arrow_left", "arrow_right", "arrow_up", "arrow_down",
                      "z", "q", "s", "d", "i", "k", "plus", "minus"]}

        # Commandes manuelles persistantes (thrust et ballast)
        self.man_thrust  = 0.0
        self.man_ballast = BALLAST_NEUTRAL

        self.tick      = 0
        self.sonar_pts = []
        self.rep_vec   = (0.0, 0.0, 0.0)
        self.avoiding  = False
        self.arrived   = False

        self.obs = [
            Obstacle( 50,  17,  48,  10.0),
            Obstacle(138, 150,  60, 10.0),
            Obstacle( 38, 160,  72, 25.0),
            Obstacle(163,  67,  32,  8.0),
            Obstacle(100, 117,  48, 15.0),
            Obstacle(175, 167,  80,  5.0),
            Obstacle( 75,  83,  24,  10.0),
            Obstacle(125,  50,  72,  5.0),
            Obstacle(100, 110,  0, 25.0),
            Obstacle(125,  17,  12,  5.0),
            Obstacle( 13, 100,  60, 12.0),
            Obstacle( 120, 85,  50,  15.0),
        ]
        self.pt_a = (5.0,   5.0, 95.0)
        self.pt_b = (190.0, 190.0, 5.0)

        self._setup_cam()
        self._setup_lights()
        self._build_scene()

        self.sonar_np = self.render.attachNewNode("sonar")
        self.force_np = self.render.attachNewNode("force")

        self.sonar_pts = sonar_scan(self.sub.x, self.sub.y, self.sub.z, self.obs)
        self._draw_sonar()
        self._build_hud()
        self._setup_keys()
        self.taskMgr.add(self._loop, "loop")


    # Caméra 
    def _setup_cam(self):
        self._cyaw   = 0.0
        self._cpitch = 35.0
        self._cdist  = 280.0
        self._ccx, self._ccy, self._ccz = WORLD_W/2, WORLD_H/2, WORLD_D/2
        self._drag = False; self._lm = None
        self._apply_cam()
        self.accept("mouse1",     lambda: (setattr(self, "_drag", True),
                                           setattr(self, "_lm", None)))
        self.accept("mouse1-up",  lambda:  setattr(self, "_drag", False))
        self.accept("wheel_up",   lambda: self._zoom(-12))
        self.accept("wheel_down", lambda: self._zoom(12))
        self.taskMgr.add(self._cam_task, "cam")

    def _zoom(self, d):
        self._cdist = max(30, min(600, self._cdist + d))
        self._apply_cam()

    def _apply_cam(self):
        yr = math.radians(self._cyaw); pr = math.radians(self._cpitch)
        ch = math.cos(pr); sh = math.sin(pr); d = self._cdist
        self.camera.setPos(self._ccx + d*ch*math.sin(yr),
                           self._ccy - d*ch*math.cos(yr),
                           self._ccz + d*sh)
        self.camera.lookAt(self._ccx, self._ccy, self._ccz)

    def _cam_task(self, task):
        if self._drag and self.mouseWatcherNode.hasMouse():
            mx = self.mouseWatcherNode.getMouseX()
            my = self.mouseWatcherNode.getMouseY()
            if self._lm:
                lx, ly = self._lm
                self._cyaw  += (mx - lx) * 60
                self._cpitch = max(-80, min(85, self._cpitch - (my-ly)*40))
                self._apply_cam()
            self._lm = (mx, my)
        return Task.cont

    # ----------------------------------------------------------------
    def _setup_lights(self):
        al = AmbientLight("a"); al.setColor(LColor(.30, .40, .55, 1))
        self.render.setLight(self.render.attachNewNode(al))
        dl = DirectionalLight("d"); dl.setColor(LColor(.85, .90, 1, 1))
        dn = self.render.attachNewNode(dl); dn.setHpr(45, -60, 0)
        self.render.setLight(dn)

    # ----------------------------------------------------------------
    def _build_scene(self):
        # Sol
        cm = CardMaker("floor"); cm.setFrame(0, WORLD_W, 0, WORLD_H)
        fl = self.render.attachNewNode(cm.generate())
        fl.setP(-90); fl.setZ(0); fl.setColor(*COL_FLOOR)

        # Surface
        cm2 = CardMaker("surf"); cm2.setFrame(0, WORLD_W, 0, WORLD_H)
        sf = self.render.attachNewNode(cm2.generate())
        sf.setP(-90); sf.setZ(SURFACE_Z); sf.setColor(*COL_SURFACE)
        sf.setTransparency(TransparencyAttrib.MAlpha)

        # Grille du fond
        grid = LineSegs(); grid.setColor(*COL_GRID); grid.setThickness(0.8)
        for x in range(0, int(WORLD_W)+1, 20):
            grid.moveTo(x, 0, 0.02); grid.drawTo(x, WORLD_H, 0.02)
        for y in range(0, int(WORLD_H)+1, 20):
            grid.moveTo(0, y, 0.02); grid.drawTo(WORLD_W, y, 0.02)
        self.render.attachNewNode(grid.create())

        # Boîte englobante
        box = LineSegs(); box.setColor(*COL_BOX); box.setThickness(1.2)
        for z in (0, SURFACE_Z):
            box.moveTo(0, 0, z); box.drawTo(WORLD_W, 0, z)
            box.drawTo(WORLD_W, WORLD_H, z); box.drawTo(0, WORLD_H, z)
            box.drawTo(0, 0, z)
        for (x, y) in [(0,0), (WORLD_W,0), (WORLD_W,WORLD_H), (0,WORLD_H)]:
            box.moveTo(x, y, 0); box.drawTo(x, y, SURFACE_Z)
        self.render.attachNewNode(box.create())

        # Obstacles
        for o in self.obs:
            sp = self.loader.loadModel("models/misc/sphere")
            sp.setScale(o.rayon); sp.setPos(o.cx, o.cy, o.cz)
            sp.setColor(*COL_OBS_FILL)
            sp.setTransparency(TransparencyAttrib.MAlpha)
            sp.reparentTo(self.render)
            ring = LineSegs(); ring.setColor(*COL_OBS_RING); ring.setThickness(1.5)
            for axis in ("xy", "xz", "yz"):
                first = True
                for i in range(49):
                    a = 2*math.pi*i/48; ca, sa = math.cos(a), math.sin(a)
                    if axis == "xy":   p = (o.cx+o.rayon*ca, o.cy+o.rayon*sa, o.cz)
                    elif axis == "xz": p = (o.cx+o.rayon*ca, o.cy, o.cz+o.rayon*sa)
                    else:              p = (o.cx, o.cy+o.rayon*ca, o.cz+o.rayon*sa)
                    (ring.moveTo if first else ring.drawTo)(*p)
                    first = False
            self.render.attachNewNode(ring.create())

        # ----- Sous-marin : coque allongée + kiosque + 3 gouvernes -----
        # Convention modèle Panda3D : forward = +Y (corps).
        self.sub_np = self.render.attachNewNode("sub")

        body = self.loader.loadModel("models/misc/sphere")
        body.setScale(1.2, 4.0, 1.2)        # cigare
        body.setColor(*COL_SUB)
        body.reparentTo(self.sub_np)

        tower = self.loader.loadModel("models/misc/sphere")
        tower.setScale(0.5, 1.2, 0.8)
        tower.setPos(0, 0.3, 1.2)
        tower.setColor(*COL_SUB_TOWER)
        tower.reparentTo(self.sub_np)

        # Stern planes (arrière, horizontales)
        self.stern_np = self.sub_np.attachNewNode("stern")
        self.stern_np.setPos(0, -3.6, 0)
        sp_stern = self.loader.loadModel("models/misc/sphere")
        sp_stern.setScale(2.2, 0.25, 0.10)
        sp_stern.setColor(*COL_SUB_FIN)
        sp_stern.reparentTo(self.stern_np)

        # Bow planes (avant, horizontales)
        self.bow_np = self.sub_np.attachNewNode("bow")
        self.bow_np.setPos(0, 2.8, 0.3)
        sp_bow = self.loader.loadModel("models/misc/sphere")
        sp_bow.setScale(1.6, 0.25, 0.10)
        sp_bow.setColor(*COL_SUB_FIN)
        sp_bow.reparentTo(self.bow_np)

        # Rudder (arrière, verticale)
        self.rudder_np = self.sub_np.attachNewNode("rudder")
        self.rudder_np.setPos(0, -3.2, 0.7)
        sp_rud = self.loader.loadModel("models/misc/sphere")
        sp_rud.setScale(0.10, 0.6, 0.9)
        sp_rud.setColor(*COL_SUB_FIN)
        sp_rud.reparentTo(self.rudder_np)

        # Points A et B
        for pt, col in [(self.pt_a, COL_PT_A), (self.pt_b, COL_PT_B)]:
            sp = self.loader.loadModel("models/misc/sphere")
            sp.setScale(1.3); sp.setPos(*pt); sp.setColor(*col)
            sp.reparentTo(self.render)
            ls = LineSegs(); ls.setColor(*col); ls.setThickness(1.5)
            ls.moveTo(pt[0], pt[1], 0); ls.drawTo(pt[0], pt[1], SURFACE_Z)
            self.render.attachNewNode(ls.create())

        self._refresh_sub_visual()

    # ----------------------------------------------------------------
    def _refresh_sub_visual(self):
        """Place et oriente le sous-marin et ses gouvernes."""
        self.sub_np.setPos(self.sub.x, self.sub.y, self.sub.z)
        # Modèle forward = +Y, monde forward souhaité = +X à yaw=0  →  H = yaw - 90°
        self.sub_np.setHpr(math.degrees(self.sub.yaw) - 90.0,
                           math.degrees(self.sub.pitch),
                           math.degrees(self.sub.roll))
        # Gouvernes en repère local
        self.stern_np.setHpr(0,  math.degrees(self.sub.stern_angle),  0)
        self.bow_np  .setHpr(0,  math.degrees(self.sub.bow_angle),    0)
        self.rudder_np.setHpr(   math.degrees(self.sub.rudder_angle), 0, 0)

    # ----------------------------------------------------------------
    def _draw_sonar(self):
        self.sonar_np.removeNode()
        self.sonar_np = self.render.attachNewNode("sonar")
        if self.sonar_pts:
            np2 = self.sonar_np.attachNewNode(make_point_cloud(self.sonar_pts))
            np2.setRenderMode(RenderModeAttrib.MPoint, 5.0)

    def _draw_force_vectors(self, dx, dy, dz, rx, ry, rz):
        self.force_np.removeNode()
        self.force_np = self.render.attachNewNode("force")
        SCALE = 9.0
        px, py, pz = self.sub.x, self.sub.y, self.sub.z
        mag = math.sqrt(dx*dx + dy*dy + dz*dz)
        if mag > 0:
            ls = LineSegs(); ls.setColor(0, 1, 1, 1); ls.setThickness(3)
            ls.moveTo(px, py, pz)
            ls.drawTo(px + dx/mag*SCALE, py + dy/mag*SCALE, pz + dz/mag*SCALE)
            self.force_np.attachNewNode(ls.create())
        rmag = math.sqrt(rx*rx + ry*ry + rz*rz)
        if rmag > 0.01:
            ls2 = LineSegs(); ls2.setColor(1, 0.52, 0.05, 1); ls2.setThickness(2)
            ls2.moveTo(px, py, pz)
            ls2.drawTo(px + rx/rmag*SCALE*0.65,
                       py + ry/rmag*SCALE*0.65,
                       pz + rz/rmag*SCALE*0.65)
            self.force_np.attachNewNode(ls2.create())

    # ----------------------------------------------------------------
    # HUD
    # ----------------------------------------------------------------
    def _build_hud(self):
        self.h_state = OnscreenText('', pos=(-1.90, .90), scale=.05,
                                    fg=(.62, .78, .88, 1), align=TextNode.ALeft,
                                    mayChange=True)
        self.h_ctrl  = OnscreenText('', pos=(1.25, .90), scale=.05,
                                    fg=(.95, .85, .25, 1), align=TextNode.ALeft,
                                    mayChange=True)
        self.h_help  = OnscreenText('', pos=(-1.90, -.60), scale=.05,
                                    fg=(.55, .68, .78, 1), align=TextNode.ALeft,
                                    mayChange=True)
        self.h_dist  = OnscreenText('', pos=(-0.30, .80), scale=.05,
                                    fg=(.92, .83, .20, 1), align=TextNode.ALeft,
                                    mayChange=True)
        self.h_mode  = OnscreenText('', pos=(-0.30, .90), scale=.05,
                                    fg=(1.00, 0.15, 0.15, 1), align=TextNode.ALeft,
                                    mayChange=True)
        self.h_help.setText(
            "Contrôle manuel  :\n"
            "Flèche UP/DOWN       thrust  + / -\n"
            "Q / D : gauche / droite\n"
            "Z / S : cabrer/piquer\n"
            # "I / K       bow     cabrer/piquer\n"
            "+ / - : remplir/vider ballast\n"
            # "ESPACE      neutre (thrust=0, ballast=0.5)\n"
            "\n"
            "switch Manuel-Auto \n" 
            "ESC quitter"
        )

    def _update_hud(self):
        o = self.sub.outputs()
        self.h_state.setText(
            f"position (x,y,z)  : ({o['x']:6.1f}, {o['y']:6.1f}, {o['z']:5.1f}) m\n"
            f"profondeur   : {SURFACE_Z - o['z']:5.1f} m\n"
            f"Roll/Pitch/Yaw: {o['roll']:+6.1f} / {o['pitch']:+6.1f} / {o['yaw']:6.1f} deg\n"
            f"Speed        : {o['speed']:5.2f} m/s\n"
            # f"horizontal speed / vertical speed : {o['horizontal_speed']:+5.2f} / {o['vertical_speed']:+5.2f} m/s\n"
            f"Propeller    : {o['propeller_speed']:+6.1f} RPM\n"
            f"Ballast      : {o['ballast_level']*100:5.1f} %  (neutre = {BALLAST_NEUTRAL*100:.0f}%)\n"
            f"Stern / Bow / Rudder : "
            f"{o['stern_angle']:+5.1f} / {o['bow_angle']:+5.1f} / {o['rudder_angle']:+5.1f} deg"
        )
        self.h_ctrl.setText(
            f"COMMANDES (5 Inputs)\n"
            f"Thrust   : {self.sub.thrust_cmd:+5.2f}\n"
            f"Ballast  : {self.sub.ballast_cmd:5.2f}\n"
            f"Stern    : {self.sub.stern_cmd:+5.2f}\n"
            f"Bow      : {self.sub.bow_cmd:+5.2f}\n"
            f"Rudder   : {self.sub.rudder_cmd:+5.2f}"
        )
        gx, gy, gz = self.pt_b
        d_goal = math.sqrt((gx-self.sub.x)**2 + (gy-self.sub.y)**2 + (gz-self.sub.z)**2)
        self.h_dist.setText(f"Arrivée dans : {d_goal:5.1f} m")
        suffix = ""
        if self.mode != "manuel":
            if self.arrived:    suffix = "  [ARRIVE]"
            elif self.avoiding: suffix = "  [EVITEMENT]"
        self.h_mode.setText(f"MODE : {self.mode.upper()}  [TAB]{suffix}")


    # Clavier
    def _setup_keys(self):
        for k in ["arrow_left", "arrow_right", "arrow_up", "arrow_down",
                  "z", "q", "s", "d", "i", "k"]:
            self.accept(k,         self._kd, [k])
            self.accept(k + "-up", self._ku, [k])
        for ev in ("+", "="):
            self.accept(ev,         self._kd, ["plus"])
            self.accept(ev + "-up", self._ku, ["plus"])
        for ev in ("-", "_"):
            self.accept(ev,         self._kd, ["minus"])
            self.accept(ev + "-up", self._ku, ["minus"])
        self.accept("space",  self._neutralize)
        self.accept("tab",    self._toggle)
        self.accept("escape", sys.exit)

    def _kd(self, k): self.keys[k] = True
    def _ku(self, k): self.keys[k] = False

    def _toggle(self):
        self.mode_idx = (self.mode_idx + 1) % len(self.modes)
        self.mode     = self.modes[self.mode_idx]

    def _neutralize(self):
        self.man_thrust  = 0.0
        self.man_ballast = BALLAST_NEUTRAL

    # ----------------------------------------------------------------
    def _manual_commands(self, dt):
        """Convertit l'état clavier en 5 consignes pilote."""
        # Thrust : incrémental, conservé entre frames
        if self.keys["arrow_up"]: self.man_thrust = min( 1.0, self.man_thrust + 0.6*dt)  # accélérer
        if self.keys["arrow_down"]: self.man_thrust = max(-1.0, self.man_thrust - 0.6*dt)  # freiner / reculer

        # Ballast : incrémental, conservé
        if self.keys["plus"]:  self.man_ballast = min(1.0, self.man_ballast + 0.25*dt) # remplir
        if self.keys["minus"]: self.man_ballast = max(0.0, self.man_ballast - 0.25*dt) # vider

        # Rudder : maintenu, recentré au relâchement
        rud = 0.0
        if self.keys["q"]: rud -= 1.0 # gauche
        if self.keys["d"]: rud += 1.0 # droite

        # Stern : maintenu
        st = 0.0
        if self.keys["z"]:   st += 1.0   # cabrer
        if self.keys["s"]: st -= 1.0   # piquer

        # Bow : maintenu
        bw = 0.0
        if self.keys["i"]: bw += 1.0
        if self.keys["k"]: bw -= 1.0

        self.sub.set_commands(
            thrust=self.man_thrust,
            ballast=self.man_ballast,
            stern=st, bow=bw, rudder=rud,
        )


    # Boucle principale
    def _loop(self, task):
        dt = globalClock.getDt()
        if dt > 0.1: dt = 0.1   # garde-fou en cas de lag

        # 1. Choix des commandes selon le mode
        if self.mode == "manuel":
            self._manual_commands(dt)
            vx = vy = vz = rx = ry = rz = 0.0
            self.avoiding = False
            self.arrived  = False
        else:  # autonome : pilote vers le point B
            (vx, vy, vz, rx, ry, rz,
             self.avoiding, self.arrived) = compute_desired_velocity(
                self.sub.x, self.sub.y, self.sub.z, self.sonar_pts, self.pt_b)
            if self.arrived:
                # Position désirée atteinte : on coupe les commandes.
                self.sub.set_commands(thrust=0.0, ballast=BALLAST_NEUTRAL,
                                       stern=0.0, bow=0.0, rudder=0.0)
            else:
                t, b, st, bw, rud = autopilot(self.sub, vx, vy, vz)
                self.sub.set_commands(thrust=t, ballast=b,
                                       stern=st, bow=bw, rudder=rud)
            self.rep_vec = (rx, ry, rz)

        # 2. Intégration de la dynamique
        self.sub.step(dt)
        self._refresh_sub_visual()

        # 3. Sonar (rafraîchi périodiquement)
        self.tick += 1
        if self.tick >= REFRESH_SONAR:
            self.sonar_pts = sonar_scan(self.sub.x, self.sub.y, self.sub.z, self.obs)
            self._draw_sonar()
            self.tick = 0

        # 4. Vecteurs de force en mode autonome
        if self.mode == "sonar":
            self._draw_force_vectors(vx, vy, vz, rx, ry, rz)
        else:
            self.force_np.removeNode()
            self.force_np = self.render.attachNewNode("force")

        self._update_hud()
        return Task.cont


SubApp().run()
