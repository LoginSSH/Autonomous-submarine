"""
submarine_sonar_nav_2.py
Version 2 — améliorations apportées par rapport à submarine_sonar_nav_last.py :

  1. ROULIS DYNAMIQUE PROPRE
     Le roulis n'est plus un simple esclave du lacet (filtre 1er ordre vers
     un banking cible). Il est désormais régi par sa propre équation
     différentielle du second ordre :
        roll_acc = -K_METACENTER*roll - K_ROLL_DAMP*roll_rate + K_ROLL_YAW*yaw_rate
     -> ressort métacentrique (rappel à zéro) + amortissement visqueux
        + couplage induit par le virage. Donne des oscillations réalistes
        après une manœuvre brusque.

  2. SONAR BRUITÉ + PROBABILITÉ DE DÉTECTION
     - bruit gaussien (sigma absolu + relatif à la distance) sur la mesure
       de portée;
     - probabilité de détection qui décroît avec l'angle d'incidence
       du rayon par rapport à la normale de la sphère (cible vue de
       biais = écho faible).
     Révèle les comportements pathologiques du champ de potentiel quand
     les échos disparaissent par intermittence.

  3. PI + ANTI-WINDUP SUR LA PROFONDEUR
     L'autopilote utilise un PI sur l'erreur de tangage (axe le plus
     exposé aux perturbations persistantes : courant vertical, biais de
     ballast). Anti-windup : l'intégrale est gelée dès que la commande
     stern sature. Élimine l'erreur statique en présence de courant.

  4. CHAMP DE COURANT CONSTANT
     Vecteur (CURRENT_U, CURRENT_V, CURRENT_W) ajouté à la vitesse monde.
     Le sous-marin doit composer avec une dérive : l'angle de cap n'est
     plus égal à l'angle de route. Test classique pour valider que
     l'autopilote n'est pas un suiveur de consigne naïf.

  5. LOGGING CSV
     Buffer alimenté à chaque pas de simulation, dumpé dans
     'submarine_log.csv' à la fermeture. Permet de rejouer / tracer
     x(t), z(t), pitch(t), commandes(t)...

Le reste de l'interface (5 entrées / 14 sorties / clavier / HUD) est
strictement identique à la v1.
"""

import sys, math, atexit, csv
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
ARRIVAL_RADIUS      = 0.5
SAFETY_DISTANCE     = 20.0
AVOID_GAIN          = 1.5
SPEED_CRUISE        = 5.0
SPEED_APPROACH_GAIN = 0.4

# =====================================================================
# (4) COURANT MARIN CONSTANT — exprimé dans le repère monde (m/s)
# =====================================================================
CURRENT_U = 0.30   # +x
CURRENT_V = 0.20   # +y
CURRENT_W = 0.00   # +z (vertical)

# =====================================================================
# (2) SONAR : bruit et détection imparfaite
# =====================================================================
SONAR_NOISE_ABS    = 0.20   # m, écart-type fixe
SONAR_NOISE_REL    = 0.01   # 1 % de la distance mesurée
SONAR_DETECT_MIN   = 0.20   # probabilité minimale (cible vue de biais)
SONAR_RANGE_FALLOFF = 80.0  # m, portée au-delà de laquelle p_detect chute

# =====================================================================
# Physique du sous-marin
# =====================================================================
MAX_PROP_RPM     = 200.0
MAX_STERN_ANGLE  = math.radians(25.0)
MAX_BOW_ANGLE    = math.radians(25.0)
MAX_RUDDER_ANGLE = math.radians(30.0)
BALLAST_NEUTRAL  = 0.5

TAU_PROP    = 3.0
TAU_BALLAST = 8.0
TAU_STERN   = 0.7
TAU_BOW     = 0.7
TAU_RUDDER  = 0.5

K_THRUST     = 1.2
K_DRAG_FWD   = 0.020
K_BUOY       = 4.0
K_DRAG_VERT  = 0.5
K_RUDDER     = 0.05
K_STERN      = 0.07
K_BOW        = 0.03
PITCH_LIMIT  = math.radians(45.0)

# (1) ROULIS DYNAMIQUE — ressort métacentrique + amortissement
K_METACENTER = 4.0   # rappel : (rad/s²) par rad de roulis
K_ROLL_DAMP  = 1.6   # amortissement : (rad/s²) par (rad/s) de roulis
K_ROLL_YAW   = 1.2   # couplage : (rad/s²) induit par 1 rad/s de lacet

# (3) PI + ANTI-WINDUP sur l'axe tangage (profondeur)
KP_PITCH   = 2.5
KI_PITCH   = 0.8
I_MAX_PITCH = 1.0   # bornage de l'intégrale (anti-windup)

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
# (2) SONAR 3D BRUITÉ + détection probabiliste
# =====================================================================
_RNG = np.random.default_rng(seed=42)

def sonar_scan(sx, sy, sz, obstacles):
    """Rayons sphériques avec :
       - bruit gaussien sur la portée mesurée;
       - probabilité de détection qui décroît avec l'angle d'incidence
         (rasance) et la portée."""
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
            best_t = None
            best_obs = None
            for obs in obstacles:
                fx = sx - obs.cx; fy = sy - obs.cy; fz = sz - obs.cz
                b = 2*(fx*dx + fy*dy + fz*dz)
                c = fx*fx + fy*fy + fz*fz - obs.rayon*obs.rayon
                delta = b*b - 4*c
                if delta >= 0:
                    t = (-b - math.sqrt(delta)) / 2.0
                    if 0 < t < SONAR_PORTEE_MAX and (best_t is None or t < best_t):
                        best_t = t
                        best_obs = obs
            if best_t is None:
                continue

            # Point d'impact théorique
            ix = sx + best_t * dx
            iy = sy + best_t * dy
            iz = sz + best_t * dz

            # Angle d'incidence : 0 = frappe normale (max écho), pi/2 = rasant
            nxn = (ix - best_obs.cx) / best_obs.rayon
            nyn = (iy - best_obs.cy) / best_obs.rayon
            nzn = (iz - best_obs.cz) / best_obs.rayon
            cos_inc = abs(nxn*dx + nyn*dy + nzn*dz)  # ∈ [0,1]

            # Probabilité de détection : produit (incidence × portée)
            p_range = max(0.0, 1.0 - best_t / SONAR_RANGE_FALLOFF)
            p_detect = max(SONAR_DETECT_MIN, cos_inc) * (0.4 + 0.6 * p_range)
            if _RNG.random() > p_detect:
                continue   # écho perdu

            # Bruit sur la portée
            sigma = SONAR_NOISE_ABS + SONAR_NOISE_REL * best_t
            t_noisy = best_t + _RNG.normal(0.0, sigma)
            if t_noisy <= 0.0:
                continue
            pts.append((sx + t_noisy*dx, sy + t_noisy*dy, sz + t_noisy*dz))
    return pts


# =====================================================================
# Navigation : produit le VECTEUR VITESSE désiré
# =====================================================================
def compute_desired_velocity(sx, sy, sz, sonar_pts, goal):
    gx, gy, gz = goal
    dx = gx - sx; dy = gy - sy; dz = gz - sz
    d_goal = math.sqrt(dx*dx + dy*dy + dz*dz)

    if d_goal < ARRIVAL_RADIUS:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, True

    nx, ny, nz = dx / d_goal, dy / d_goal, dz / d_goal
    speed_des = min(SPEED_CRUISE, SPEED_APPROACH_GAIN * d_goal)

    ax = ay = az = 0.0
    avoiding = False
    for (hx, hy, hz) in sonar_pts:
        ox = sx - hx; oy = sy - hy; oz = sz - hz
        d = math.sqrt(ox**2 + oy**2 + oz**2)
        if 0.1 < d < SAFETY_DISTANCE:
            w = (SAFETY_DISTANCE - d) / SAFETY_DISTANCE
            ax += w * ox / d
            ay += w * oy / d
            az += w * oz / d
            avoiding = True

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

    # Compensation du courant : on demande à l'autopilote la vitesse
    # SOL désirée, donc la vitesse EAU à fournir doit retrancher le courant.
    v_world_x = nx * speed_des - CURRENT_U
    v_world_y = ny * speed_des - CURRENT_V
    v_world_z = nz * speed_des - CURRENT_W

    return (v_world_x, v_world_y, v_world_z,
            ax, ay, az, avoiding, False)


# =====================================================================
# DYNAMIQUE DU SOUS-MARIN
# =====================================================================
class Submarine:
    def __init__(self, x, y, z, yaw):
        self.x, self.y, self.z = x, y, z
        self.roll  = 0.0
        self.roll_rate = 0.0     # (1) état dynamique propre du roulis
        self.pitch = 0.0
        self.yaw   = yaw
        self.speed   = 0.0
        self.vz_buoy = 0.0

        self.prop_speed    = 0.0
        self.ballast_level = BALLAST_NEUTRAL
        self.stern_angle   = 0.0
        self.bow_angle     = 0.0
        self.rudder_angle  = 0.0

        self.thrust_cmd  = 0.0
        self.ballast_cmd = BALLAST_NEUTRAL
        self.stern_cmd   = 0.0
        self.bow_cmd     = 0.0
        self.rudder_cmd  = 0.0

    def set_commands(self, thrust=None, ballast=None,
                     stern=None, bow=None, rudder=None):
        if thrust  is not None: self.thrust_cmd  = max(-1.0, min(1.0, thrust))
        if ballast is not None: self.ballast_cmd = max( 0.0, min(1.0, ballast))
        if stern   is not None: self.stern_cmd   = max(-1.0, min(1.0, stern))
        if bow     is not None: self.bow_cmd     = max(-1.0, min(1.0, bow))
        if rudder  is not None: self.rudder_cmd  = max(-1.0, min(1.0, rudder))

    def step(self, dt):
        # 1. Actionneurs
        prop_target = self.thrust_cmd * MAX_PROP_RPM
        self.prop_speed    += (prop_target              - self.prop_speed   ) * dt / TAU_PROP
        self.ballast_level += (self.ballast_cmd         - self.ballast_level) * dt / TAU_BALLAST
        self.stern_angle   += (self.stern_cmd  * MAX_STERN_ANGLE  - self.stern_angle ) * dt / TAU_STERN
        self.bow_angle     += (self.bow_cmd    * MAX_BOW_ANGLE    - self.bow_angle   ) * dt / TAU_BOW
        self.rudder_angle  += (self.rudder_cmd * MAX_RUDDER_ANGLE - self.rudder_angle) * dt / TAU_RUDDER

        # 2. Vitesse longitudinale
        thrust_acc = K_THRUST * (self.prop_speed / MAX_PROP_RPM)
        drag_fwd   = K_DRAG_FWD * self.speed * abs(self.speed)
        self.speed += (thrust_acc - drag_fwd) * dt

        # 3. Vitesse verticale ballasts
        buoy_acc = K_BUOY * (BALLAST_NEUTRAL - self.ballast_level)
        drag_v   = K_DRAG_VERT * self.vz_buoy * abs(self.vz_buoy)
        self.vz_buoy += (buoy_acc - drag_v) * dt

        # 4. Lacet
        yaw_rate    = -K_RUDDER * self.rudder_angle * self.speed
        self.yaw   += yaw_rate * dt

        # 5. Tangage
        pitch_rate  = (K_STERN * self.stern_angle + K_BOW * self.bow_angle) * self.speed
        self.pitch += pitch_rate * dt
        self.pitch  = max(-PITCH_LIMIT, min(PITCH_LIMIT, self.pitch))

        # 6. (1) ROULIS DYNAMIQUE PROPRE — second ordre
        roll_acc = (-K_METACENTER * self.roll
                    - K_ROLL_DAMP * self.roll_rate
                    + K_ROLL_YAW * yaw_rate)
        self.roll_rate += roll_acc * dt
        self.roll      += self.roll_rate * dt

        # 7. Position : axe corps + ballast vertical + (4) COURANT MONDE
        cy_, sy_ = math.cos(self.yaw),   math.sin(self.yaw)
        cp_, sp_ = math.cos(self.pitch), math.sin(self.pitch)
        fwd_x, fwd_y, fwd_z = cy_*cp_, sy_*cp_, sp_

        self.x += (self.speed * fwd_x + CURRENT_U) * dt
        self.y += (self.speed * fwd_y + CURRENT_V) * dt
        self.z += (self.speed * fwd_z + self.vz_buoy + CURRENT_W) * dt

        # 8. Bornes
        if self.x < 1.0:           self.x = 1.0;          self.speed *= 0.5
        if self.x > WORLD_W - 1:   self.x = WORLD_W - 1;  self.speed *= 0.5
        if self.y < 1.0:           self.y = 1.0;          self.speed *= 0.5
        if self.y > WORLD_H - 1:   self.y = WORLD_H - 1;  self.speed *= 0.5
        if self.z < 1.0:           self.z = 1.0;          self.vz_buoy = max(0.0, self.vz_buoy)
        if self.z > WORLD_D - 1:   self.z = WORLD_D - 1;  self.vz_buoy = min(0.0, self.vz_buoy)

    @property
    def horizontal_speed(self):
        return abs(self.speed) * math.cos(self.pitch)

    @property
    def vertical_speed(self):
        return self.speed * math.sin(self.pitch) + self.vz_buoy

    def outputs(self):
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
# (3) AUTOPILOTE — PI + anti-windup sur le tangage
# =====================================================================
class Autopilot:
    def __init__(self):
        self.pitch_int = 0.0   # intégrale PI

    def reset(self):
        self.pitch_int = 0.0

    def __call__(self, sub, des_vx, des_vy, des_vz, dt):
        des_speed = math.sqrt(des_vx*des_vx + des_vy*des_vy + des_vz*des_vz)
        if des_speed < 1e-3:
            return 0.0, BALLAST_NEUTRAL, 0.0, 0.0, 0.0

        des_yaw   = math.atan2(des_vy, des_vx)
        des_pitch = math.atan2(des_vz, math.hypot(des_vx, des_vy))

        yaw_err   = math.atan2(math.sin(des_yaw - sub.yaw),
                               math.cos(des_yaw - sub.yaw))
        pitch_err = des_pitch - sub.pitch
        speed_err = des_speed - sub.speed

        # thrust : feed-forward + P
        cruise = K_DRAG_FWD / K_THRUST * des_speed * abs(des_speed)
        thrust_cmd = max(0.0, min(1.0, cruise + 0.4 * speed_err))

        # rudder : P
        rudder_cmd = max(-1.0, min(1.0, -1.6 * yaw_err))

        # stern : PI + anti-windup
        # On calcule d'abord la commande non bornée pour décider si on
        # gèle l'intégrale.
        stern_unsat = KP_PITCH * pitch_err + KI_PITCH * self.pitch_int
        saturated = abs(stern_unsat) > 1.0
        # Anti-windup : n'incrémente l'intégrale que si on n'est pas saturé
        # OU si l'erreur tend à ramener la commande dans la zone non saturée.
        if not saturated or (stern_unsat * pitch_err < 0):
            self.pitch_int += pitch_err * dt
            self.pitch_int  = max(-I_MAX_PITCH, min(I_MAX_PITCH, self.pitch_int))
        stern_cmd = max(-1.0, min(1.0,
                                  KP_PITCH * pitch_err + KI_PITCH * self.pitch_int))

        # bow : appoint
        low_v   = max(0.0, 1.0 - sub.speed / 4.0)
        bow_cmd = max(-1.0, min(1.0, 1.5 * pitch_err * (0.4 + low_v)))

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

        self.sub = Submarine(5.0, 5.0, 50.0, yaw=math.radians(45.0))
        self.autopilot = Autopilot()

        self.modes    = ["manuel", "sonar"]
        self.mode_idx = 1
        self.mode     = self.modes[self.mode_idx]

        self.keys = {k: False for k in
                     ["arrow_left", "arrow_right", "arrow_up", "arrow_down",
                      "a", "d", "w", "s", "i", "k", "plus", "minus"]}

        self.man_thrust  = 0.0
        self.man_ballast = BALLAST_NEUTRAL

        self.tick      = 0
        self.sonar_pts = []
        self.rep_vec   = (0.0, 0.0, 0.0)
        self.avoiding  = False
        self.arrived   = False

        # (5) LOGGING
        self.t_sim     = 0.0
        self.log_rows  = []
        self.log_path  = "submarine_log.csv"
        atexit.register(self._dump_log)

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

    # ----------------------------------------------------------------
    def _dump_log(self):
        if not self.log_rows:
            return
        try:
            with open(self.log_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "t","x","y","z","roll","pitch","yaw","speed",
                    "vx_world","vy_world","vz_world",
                    "thrust_cmd","ballast_cmd","stern_cmd","bow_cmd","rudder_cmd",
                    "stern_angle","bow_angle","rudder_angle","ballast_level",
                    "mode","avoiding","arrived",
                    "current_u","current_v","current_w",
                ])
                w.writerows(self.log_rows)
            print(f"[log] {len(self.log_rows)} lignes -> {self.log_path}")
        except Exception as e:
            print(f"[log] échec écriture : {e}")

    # ----------------------------------------------------------------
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

    def _setup_lights(self):
        al = AmbientLight("a"); al.setColor(LColor(.30, .40, .55, 1))
        self.render.setLight(self.render.attachNewNode(al))
        dl = DirectionalLight("d"); dl.setColor(LColor(.85, .90, 1, 1))
        dn = self.render.attachNewNode(dl); dn.setHpr(45, -60, 0)
        self.render.setLight(dn)

    def _build_scene(self):
        cm = CardMaker("floor"); cm.setFrame(0, WORLD_W, 0, WORLD_H)
        fl = self.render.attachNewNode(cm.generate())
        fl.setP(-90); fl.setZ(0); fl.setColor(*COL_FLOOR)

        cm2 = CardMaker("surf"); cm2.setFrame(0, WORLD_W, 0, WORLD_H)
        sf = self.render.attachNewNode(cm2.generate())
        sf.setP(-90); sf.setZ(SURFACE_Z); sf.setColor(*COL_SURFACE)
        sf.setTransparency(TransparencyAttrib.MAlpha)

        grid = LineSegs(); grid.setColor(*COL_GRID); grid.setThickness(0.8)
        for x in range(0, int(WORLD_W)+1, 20):
            grid.moveTo(x, 0, 0.02); grid.drawTo(x, WORLD_H, 0.02)
        for y in range(0, int(WORLD_H)+1, 20):
            grid.moveTo(0, y, 0.02); grid.drawTo(WORLD_W, y, 0.02)
        self.render.attachNewNode(grid.create())

        box = LineSegs(); box.setColor(*COL_BOX); box.setThickness(1.2)
        for z in (0, SURFACE_Z):
            box.moveTo(0, 0, z); box.drawTo(WORLD_W, 0, z)
            box.drawTo(WORLD_W, WORLD_H, z); box.drawTo(0, WORLD_H, z)
            box.drawTo(0, 0, z)
        for (x, y) in [(0,0), (WORLD_W,0), (WORLD_W,WORLD_H), (0,WORLD_H)]:
            box.moveTo(x, y, 0); box.drawTo(x, y, SURFACE_Z)
        self.render.attachNewNode(box.create())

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

        self.sub_np = self.render.attachNewNode("sub")

        body = self.loader.loadModel("models/misc/sphere")
        body.setScale(1.2, 4.0, 1.2)
        body.setColor(*COL_SUB)
        body.reparentTo(self.sub_np)

        tower = self.loader.loadModel("models/misc/sphere")
        tower.setScale(0.5, 1.2, 0.8)
        tower.setPos(0, 0.3, 1.2)
        tower.setColor(*COL_SUB_TOWER)
        tower.reparentTo(self.sub_np)

        self.stern_np = self.sub_np.attachNewNode("stern")
        self.stern_np.setPos(0, -3.6, 0)
        sp_stern = self.loader.loadModel("models/misc/sphere")
        sp_stern.setScale(2.2, 0.25, 0.10)
        sp_stern.setColor(*COL_SUB_FIN)
        sp_stern.reparentTo(self.stern_np)

        self.bow_np = self.sub_np.attachNewNode("bow")
        self.bow_np.setPos(0, 2.8, 0.3)
        sp_bow = self.loader.loadModel("models/misc/sphere")
        sp_bow.setScale(1.6, 0.25, 0.10)
        sp_bow.setColor(*COL_SUB_FIN)
        sp_bow.reparentTo(self.bow_np)

        self.rudder_np = self.sub_np.attachNewNode("rudder")
        self.rudder_np.setPos(0, -3.2, 0.7)
        sp_rud = self.loader.loadModel("models/misc/sphere")
        sp_rud.setScale(0.10, 0.6, 0.9)
        sp_rud.setColor(*COL_SUB_FIN)
        sp_rud.reparentTo(self.rudder_np)

        for pt, col in [(self.pt_a, COL_PT_A), (self.pt_b, COL_PT_B)]:
            sp = self.loader.loadModel("models/misc/sphere")
            sp.setScale(1.3); sp.setPos(*pt); sp.setColor(*col)
            sp.reparentTo(self.render)
            ls = LineSegs(); ls.setColor(*col); ls.setThickness(1.5)
            ls.moveTo(pt[0], pt[1], 0); ls.drawTo(pt[0], pt[1], SURFACE_Z)
            self.render.attachNewNode(ls.create())

        self._refresh_sub_visual()

    def _refresh_sub_visual(self):
        self.sub_np.setPos(self.sub.x, self.sub.y, self.sub.z)
        self.sub_np.setHpr(math.degrees(self.sub.yaw) - 90.0,
                           math.degrees(self.sub.pitch),
                           math.degrees(self.sub.roll))
        self.stern_np.setHpr(0,  math.degrees(self.sub.stern_angle),  0)
        self.bow_np  .setHpr(0,  math.degrees(self.sub.bow_angle),    0)
        self.rudder_np.setHpr(   math.degrees(self.sub.rudder_angle), 0, 0)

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
        # Vecteur courant (vert) à titre indicatif
        cmag = math.sqrt(CURRENT_U**2 + CURRENT_V**2 + CURRENT_W**2)
        if cmag > 1e-3:
            ls3 = LineSegs(); ls3.setColor(0.2, 1.0, 0.4, 1); ls3.setThickness(2)
            ls3.moveTo(px, py, pz)
            ls3.drawTo(px + CURRENT_U/cmag*SCALE*0.9,
                       py + CURRENT_V/cmag*SCALE*0.9,
                       pz + CURRENT_W/cmag*SCALE*0.9)
            self.force_np.attachNewNode(ls3.create())

    # ----------------------------------------------------------------
    def _build_hud(self):
        self.h_state = OnscreenText('', pos=(-1.90, .92), scale=.05,
                                    fg=(.62, .78, .88, 1), align=TextNode.ALeft,
                                    mayChange=True)
        self.h_ctrl  = OnscreenText('', pos=(1.25, .35), scale=.05,
                                    fg=(.95, .85, .25, 1), align=TextNode.ALeft,
                                    mayChange=True)
        self.h_help  = OnscreenText('', pos=(-1.90, -.60), scale=.04,
                                    fg=(.55, .68, .78, 1), align=TextNode.ALeft,
                                    mayChange=True)
        self.h_dist  = OnscreenText('', pos=(1.25, .92), scale=.05,
                                    fg=(.92, .83, .20, 1), align=TextNode.ALeft,
                                    mayChange=True)
        self.h_mode  = OnscreenText('', pos=(-0.35, .92), scale=.07,
                                    fg=(1.00, 0.15, 0.15, 1), align=TextNode.ALeft,
                                    mayChange=True)
        self.h_help.setText(
            "MANUEL :\n"
            "W / S       thrust  + / -\n"
            "A / D       rudder  G / D\n"
            "UP / DOWN   stern   cabrer/piquer\n"
            "I / K       bow     cabrer/piquer\n"
            "+ / -       ballast remplir/vider\n"
            "ESPACE      neutre (thrust=0, ballast=0.5)\n"
            "\n"
            "TAB Manuel/Auto    Q/ESC quitter"
        )

    def _update_hud(self):
        o = self.sub.outputs()
        self.h_state.setText(
            f"position (x,y,z)  : ({o['x']:6.1f}, {o['y']:6.1f}, {o['z']:5.1f}) m\n"
            f"profondeur   : {SURFACE_Z - o['z']:5.1f} m\n"
            f"Roll/Pitch/Yaw: {o['roll']:+6.1f} / {o['pitch']:+6.1f} / {o['yaw']:6.1f} deg\n"
            f"Speed        : {o['speed']:5.2f} m/s\n"
            f"horizontal speed / vertical speed : {o['horizontal_speed']:+5.2f} / {o['vertical_speed']:+5.2f} m/s\n"
            f"Propeller    : {o['propeller_speed']:+6.1f} RPM\n"
            f"Ballast      : {o['ballast_level']*100:5.1f} %  (neutre = {BALLAST_NEUTRAL*100:.0f}%)\n"
            f"Stern / Bow / Rudder : "
            f"{o['stern_angle']:+5.1f} / {o['bow_angle']:+5.1f} / {o['rudder_angle']:+5.1f} deg\n"
            f"Courant (u,v,w): ({CURRENT_U:+.2f}, {CURRENT_V:+.2f}, {CURRENT_W:+.2f}) m/s   "
            f"PI_int(pitch) : {self.autopilot.pitch_int:+.2f}"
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

    # ----------------------------------------------------------------
    def _setup_keys(self):
        for k in ["arrow_left", "arrow_right", "arrow_up", "arrow_down",
                  "a", "d", "w", "s", "i", "k"]:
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
        self.accept("q",      sys.exit)
        self.accept("escape", sys.exit)

    def _kd(self, k): self.keys[k] = True
    def _ku(self, k): self.keys[k] = False

    def _toggle(self):
        self.mode_idx = (self.mode_idx + 1) % len(self.modes)
        self.mode     = self.modes[self.mode_idx]
        self.autopilot.reset()   # évite un saut d'intégrale au switch

    def _neutralize(self):
        self.man_thrust  = 0.0
        self.man_ballast = BALLAST_NEUTRAL

    def _manual_commands(self, dt):
        if self.keys["w"]: self.man_thrust = min( 1.0, self.man_thrust + 0.6*dt)
        if self.keys["s"]: self.man_thrust = max(-1.0, self.man_thrust - 0.6*dt)

        if self.keys["plus"]:  self.man_ballast = min(1.0, self.man_ballast + 0.25*dt)
        if self.keys["minus"]: self.man_ballast = max(0.0, self.man_ballast - 0.25*dt)

        rud = 0.0
        if self.keys["a"]: rud -= 1.0
        if self.keys["d"]: rud += 1.0

        st = 0.0
        if self.keys["arrow_up"]:   st += 1.0
        if self.keys["arrow_down"]: st -= 1.0

        bw = 0.0
        if self.keys["i"]: bw += 1.0
        if self.keys["k"]: bw -= 1.0

        self.sub.set_commands(
            thrust=self.man_thrust,
            ballast=self.man_ballast,
            stern=st, bow=bw, rudder=rud,
        )

    # ----------------------------------------------------------------
    def _loop(self, task):
        dt = globalClock.getDt()
        if dt > 0.1: dt = 0.1
        self.t_sim += dt

        if self.mode == "manuel":
            self._manual_commands(dt)
            vx = vy = vz = rx = ry = rz = 0.0
            self.avoiding = False
            self.arrived  = False
        else:
            (vx, vy, vz, rx, ry, rz,
             self.avoiding, self.arrived) = compute_desired_velocity(
                self.sub.x, self.sub.y, self.sub.z, self.sonar_pts, self.pt_b)
            if self.arrived:
                self.sub.set_commands(thrust=0.0, ballast=BALLAST_NEUTRAL,
                                       stern=0.0, bow=0.0, rudder=0.0)
                self.autopilot.reset()
            else:
                t, b, st, bw, rud = self.autopilot(self.sub, vx, vy, vz, dt)
                self.sub.set_commands(thrust=t, ballast=b,
                                       stern=st, bow=bw, rudder=rud)
            self.rep_vec = (rx, ry, rz)

        self.sub.step(dt)
        self._refresh_sub_visual()

        self.tick += 1
        if self.tick >= REFRESH_SONAR:
            self.sonar_pts = sonar_scan(self.sub.x, self.sub.y, self.sub.z, self.obs)
            self._draw_sonar()
            self.tick = 0

        if self.mode == "sonar":
            self._draw_force_vectors(vx, vy, vz, rx, ry, rz)
        else:
            self.force_np.removeNode()
            self.force_np = self.render.attachNewNode("force")

        # (5) LOG
        o = self.sub.outputs()
        cy_, sy_ = math.cos(self.sub.yaw),   math.sin(self.sub.yaw)
        cp_, sp_ = math.cos(self.sub.pitch), math.sin(self.sub.pitch)
        vx_w = self.sub.speed * cy_*cp_ + CURRENT_U
        vy_w = self.sub.speed * sy_*cp_ + CURRENT_V
        vz_w = self.sub.speed * sp_ + self.sub.vz_buoy + CURRENT_W
        self.log_rows.append([
            f"{self.t_sim:.3f}",
            f"{o['x']:.3f}", f"{o['y']:.3f}", f"{o['z']:.3f}",
            f"{o['roll']:.3f}", f"{o['pitch']:.3f}", f"{o['yaw']:.3f}",
            f"{o['speed']:.3f}",
            f"{vx_w:.3f}", f"{vy_w:.3f}", f"{vz_w:.3f}",
            f"{self.sub.thrust_cmd:.3f}", f"{self.sub.ballast_cmd:.3f}",
            f"{self.sub.stern_cmd:.3f}", f"{self.sub.bow_cmd:.3f}",
            f"{self.sub.rudder_cmd:.3f}",
            f"{o['stern_angle']:.3f}", f"{o['bow_angle']:.3f}",
            f"{o['rudder_angle']:.3f}", f"{o['ballast_level']:.3f}",
            self.mode, int(self.avoiding), int(self.arrived),
            f"{CURRENT_U:.3f}", f"{CURRENT_V:.3f}", f"{CURRENT_W:.3f}",
        ])

        self._update_hud()
        return Task.cont


SubApp().run()
