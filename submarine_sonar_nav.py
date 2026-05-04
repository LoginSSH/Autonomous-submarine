"""
submarine_sonar_nav.py
Extension de submarine_simulation3D_last.py

Navigation par champ de potentiel de Khatib guidée par le sonar.
  - Chaque écho sonar dans le rayon d'influence génère une force répulsive
  - Le point B génère une force attractive
  - Le sous-marin suit la résultante (navigation réactive)

Modes :
  MANUEL  — contrôle clavier
  SONAR   — champ de potentiel guidé par les retours sonar

Visualisation en mode SONAR :
  Flèche cyan   = vecteur de déplacement résultant
  Flèche orange = composante répulsive (sonar)

Contrôles
  WASD / Flèches  déplacement horizontal  (mode manuel)
  + / -           remonter / plonger      (mode manuel)
  TAB             basculer MANUEL ↔ SONAR
  LMB drag        orbiter la caméra
  Molette         zoom
  Q / ESC         quitter
"""

import sys, math
import numpy as np

from direct.showbase.ShowBase import ShowBase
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

# ── Volume du monde ───────────────────────────────────────────────────────────
WORLD_W, WORLD_H, WORLD_D = 80.0, 60.0, 25.0
SURFACE_Z      = WORLD_D
PORTEE_MAX     = 30.0
N_RAY_THETA    = 50
N_RAY_PHI      = 50
REFRESH_SONAR  = 15

# ── Paramètres champ de potentiel (navigation sonar) ─────────────────────────
K_ATTRACTION           = 1.0    # gain de la force attractive vers le le but l'objectif
K_REPULSION          = 25.0   # gain des forces répulsives depuis les échos sonar
INFLUENCE_RANGE = 12.0   # distance max à partir de laquelle un écho sonar repousse
SPEED_SONAR     = 0.15   # vitesse de déplacement en mode sonar

# ── Domaine ───────────────────────────────────────────────────────────────────
class Obstacle:
    def __init__(self, cx, cy, cz, r):
        self.cx = cx; self.cy = cy; self.cz = cz; self.rayon = r

# ── Sonar 3D ──────────────────────────────────────────────────────────────────
def sonar_scan(sx, sy, sz, obstacles):
    """Rayons sphériques (theta azimut × phi élévation)."""
    pts = []
    thetas = np.linspace(0, 2*np.pi, N_RAY_THETA, endpoint=False)
    phis   = np.linspace(-np.pi/2 + 0.05, np.pi/2 - 0.05, N_RAY_PHI)
    for phi in phis:
        cphi = math.cos(phi)
        sphi = math.sin(phi)
        for th in thetas:
            dx = cphi * math.cos(th)
            dy = cphi * math.sin(th)
            dz = sphi
            dmin = PORTEE_MAX
            hit = False
            for obs in obstacles:
                fx = sx - obs.cx
                fy = sy - obs.cy
                fz = sz - obs.cz
                b = 2*(fx*dx + fy*dy + fz*dz)
                c = fx*fx + fy*fy + fz*fz - obs.rayon*obs.rayon
                disc = b*b - 4*c
                if disc >= 0:
                    rd = math.sqrt(disc)
                    for t in [(-b - rd)/2, (-b + rd)/2]:
                        if 0.1 < t < dmin:
                            dmin = t; hit = True
            if hit:
                pts.append((sx + dmin*dx, sy + dmin*dy, sz + dmin*dz))
    return pts


# ── Navigation par champ de potentiel (sonar) ─────────────────────────────────
def compute_sonar_navigation(sx, sy, sz, sonar_pts, goal):
    """
    Calcule le vecteur de déplacement par champ de potentiel de Khatib.

    Principe :
      F_totale = F_attractive(but) + Σ F_répulsive(écho_sonar_proche)

      F_att  = K_ATTRACTION  * (goal - pos) / |goal - pos|
      F_rep  = K_REPULSION  * (1/d - 1/d_max) / d²  ×  (pos - écho) / d
               (nul si d > INFLUENCE_RANGE)

    Retourne :
      (dx, dy, dz)     vecteur de déplacement normalisé × SPEED_SONAR
      (rx, ry, rz)     composante répulsive brute (pour visualisation HUD)
    """
    gx, gy, gz = goal
    dx_g = gx - sx; dy_g = gy - sy; dz_g = gz - sz
    d_goal = math.sqrt(dx_g**2 + dy_g**2 + dz_g**2)

    if d_goal < 1.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    # Force attractive (unité)
    ax = K_ATTRACTION * dx_g / d_goal
    ay = K_ATTRACTION * dy_g / d_goal
    az = K_ATTRACTION * dz_g / d_goal

    # Forces répulsives issues des échos sonar dans le rayon d'influence
    rx, ry, rz = 0.0, 0.0, 0.0
    for (hx, hy, hz) in sonar_pts:
        ddx = sx - hx; ddy = sy - hy; ddz = sz - hz
        d_hit = math.sqrt(ddx**2 + ddy**2 + ddz**2)

        if d_hit < 0.1 or d_hit > INFLUENCE_RANGE:
            continue

        # Gradient du potentiel répulsif de Khatib :  (1/d − 1/d_max) / d²
        factor = K_REPULSION * (1.0 / d_hit - 1.0 / INFLUENCE_RANGE) / (d_hit ** 2)
        rx += factor * ddx / d_hit
        ry += factor * ddy / d_hit
        rz += factor * ddz / d_hit

    # Résultante
    fx = ax + rx
    fy = ay + ry
    fz = az + rz

    mag = math.sqrt(fx**2 + fy**2 + fz**2)
    if mag == 0:
        return 0.0, 0.0, 0.0, rx, ry, rz

    return (fx / mag * SPEED_SONAR,
            fy / mag * SPEED_SONAR,
            fz / mag * SPEED_SONAR,
            rx, ry, rz)

# ── Nuage de points sonar ─────────────────────────────────────────────────────
def make_point_cloud(points, color=(1, 0.24, 0.24, 1)):
    fmt = GeomVertexFormat.getV3c4()
    vdata = GeomVertexData("pts", fmt, Geom.UHDynamic)
    vdata.setNumRows(len(points))
    vw = GeomVertexWriter(vdata, "vertex")
    cw = GeomVertexWriter(vdata, "color")
    prim = GeomPoints(Geom.UHDynamic)
    for i, (x, y, z) in enumerate(points):
        vw.addData3f(x, y, z)
        cw.addData4f(*color)
        prim.addVertex(i)
    geom = Geom(vdata); geom.addPrimitive(prim)
    node = GeomNode("cloud"); node.addGeom(geom)
    return node

# ── Application ───────────────────────────────────────────────────────────────
class SubApp(ShowBase):
    def __init__(self):
        super().__init__()
        self.setBackgroundColor(0.04, 0.06, 0.12, 1)
        self.disableMouse()

        self.sx, self.sy, self.sz = 5.0, 5.0, 12.0
        self.cap   = 0.0
        self.spd   = 0.18
        self.spd_z = 0.15

        # Deux modes : manuel ↔ sonar
        self.modes    = ["manuel", "sonar"]
        self.mode_idx = 1          # démarre en mode sonar
        self.mode     = self.modes[self.mode_idx]

        self.keys = {k: False for k in
                     ["arrow_left","arrow_right","arrow_up","arrow_down",
                      "a","d","w","s","plus","minus"]}
        self.tick      = 0
        self.sonar_pts = []
        self.rep_vec     = (0.0, 0.0, 0.0)  # composante répulsive courante

        self.obs = [
            Obstacle(20,  5, 12, 3.0),
            Obstacle(55, 45, 15, 4.0),
            Obstacle(15, 48, 18, 10.0),
            Obstacle(65, 20,  8, 3.0),
            Obstacle(40, 35, 12, 10),
            Obstacle(70, 50, 20, 2.0),
            Obstacle(30, 25,  6, 2.5),
            Obstacle(50, 15, 18, 2.0),
            Obstacle(40, 33,  5, 10.0),
            Obstacle(50,  5,  3, 2.0),
            Obstacle( 5, 30, 15, 5.0),
        ]
        self.pt_a = (2.0, 2.0, 25.0)
        self.pt_b = (74.0, 54.0, 1.0)

        self._setup_cam()
        self._setup_lights()
        self._build_scene()

        self.sonar_np = self.render.attachNewNode("sonar")
        self.force_np = self.render.attachNewNode("force")

        self.sonar_pts = sonar_scan(self.sx, self.sy, self.sz, self.obs)
        self._draw_sonar()
        self._build_hud()
        self._setup_keys()
        self.taskMgr.add(self._loop, "loop")

    # ── Caméra ────────────────────────────────────────────────────────────────
    def _setup_cam(self):
        self._cyaw   = 0.0
        self._cpitch = 35.0
        self._cdist  = 110.0
        self._ccx, self._ccy, self._ccz = WORLD_W/2, WORLD_H/2, WORLD_D/2
        self._drag = False; self._lm = None
        self._apply_cam()
        self.accept("mouse1",     lambda: (setattr(self,"_drag",True), setattr(self,"_lm",None)))
        self.accept("mouse1-up",  lambda:  setattr(self,"_drag",False))
        self.accept("wheel_up",   lambda: self._zoom(-8))
        self.accept("wheel_down", lambda: self._zoom( 8))
        self.taskMgr.add(self._cam_task, "cam")

    def _zoom(self, d):
        self._cdist = max(20, min(220, self._cdist + d))
        self._apply_cam()

    def _apply_cam(self):
        yr = math.radians(self._cyaw); pr = math.radians(self._cpitch)
        ch = math.cos(pr); sh = math.sin(pr); d = self._cdist
        x = self._ccx + d*ch*math.sin(yr)
        y = self._ccy - d*ch*math.cos(yr)
        z = self._ccz + d*sh
        self.camera.setPos(x, y, z)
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

    # ── Lumières ──────────────────────────────────────────────────────────────
    def _setup_lights(self):
        al = AmbientLight("a"); al.setColor(LColor(.30,.40,.55,1))
        self.render.setLight(self.render.attachNewNode(al))
        dl = DirectionalLight("d"); dl.setColor(LColor(.85,.90,1,1))
        dn = self.render.attachNewNode(dl); dn.setHpr(45,-60,0)
        self.render.setLight(dn)

    # ── Scène ─────────────────────────────────────────────────────────────────
    def _build_scene(self):
        cm = CardMaker("floor"); cm.setFrame(0, WORLD_W, 0, WORLD_H)
        fl = self.render.attachNewNode(cm.generate())
        fl.setP(-90); fl.setZ(0); fl.setColor(.04,.07,.15,1)

        cm2 = CardMaker("surf"); cm2.setFrame(0, WORLD_W, 0, WORLD_H)
        sf = self.render.attachNewNode(cm2.generate())
        sf.setP(-90); sf.setZ(SURFACE_Z); sf.setColor(.10,.30,.55,.25)
        sf.setTransparency(TransparencyAttrib.MAlpha)

        cube = LineSegs(); cube.setColor(.15,.25,.40,1); cube.setThickness(1)
        for z in (0, SURFACE_Z):
            cube.moveTo(0,0,z); cube.drawTo(WORLD_W,0,z)
            cube.drawTo(WORLD_W,WORLD_H,z); cube.drawTo(0,WORLD_H,z)
            cube.drawTo(0,0,z)
        for (x, y) in [(0,0),(WORLD_W,0),(WORLD_W,WORLD_H),(0,WORLD_H)]:
            cube.moveTo(x,y,0); cube.drawTo(x,y,SURFACE_Z)
        for x in range(0, int(WORLD_W)+1, 10):
            cube.moveTo(x,0,0.02); cube.drawTo(x,WORLD_H,0.02)
        for y in range(0, int(WORLD_H)+1, 10):
            cube.moveTo(0,y,0.02); cube.drawTo(WORLD_W,y,0.02)
        self.render.attachNewNode(cube.create())

        for o in self.obs:
            sp = self.loader.loadModel("models/misc/sphere")
            sp.setScale(o.rayon, o.rayon, o.rayon)
            sp.setPos(o.cx, o.cy, o.cz)
            sp.setColor(.15,.40,.85,.55)
            sp.setTransparency(TransparencyAttrib.MAlpha)
            sp.reparentTo(self.render)
            ring = LineSegs(); ring.setColor(.30,.60,1,1); ring.setThickness(1.5)
            for axis in ("xy","xz","yz"):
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
        body.setScale(2.2, 0.95, 0.75); body.setColor(0,.95,.55,1)
        body.reparentTo(self.sub_np)
        safe = self.loader.loadModel("models/misc/sphere")
        safe.setScale(3.0)
        safe.setColor(.85,.20,.20,.10); safe.setTransparency(TransparencyAttrib.MAlpha)
        safe.reparentTo(self.sub_np)
        sr = self.loader.loadModel("models/misc/sphere")
        sr.setScale(PORTEE_MAX)
        sr.setColor(0,.78,.39,.025); sr.setTransparency(TransparencyAttrib.MAlpha)
        sr.reparentTo(self.sub_np)
        self._sync_sub()

        for pt, col, lbl in [(self.pt_a,(0,1,.47,1),"A"),
                             (self.pt_b,(1,.78,0,1),"B")]:
            sp = self.loader.loadModel("models/misc/sphere")
            sp.setScale(1.1); sp.setPos(*pt); sp.setColor(*col)
            sp.reparentTo(self.render)
            ls = LineSegs(); ls.setColor(*col); ls.setThickness(2)
            ls.moveTo(pt[0], pt[1], 0)
            ls.drawTo(pt[0], pt[1], SURFACE_Z)
            self.render.attachNewNode(ls.create())

    def _sync_sub(self):
        self.sub_np.setPos(self.sx, self.sy, self.sz)
        self.sub_np.setH(-math.degrees(self.cap))

    # ── Dessins dynamiques ────────────────────────────────────────────────────
    def _draw_sonar(self):
        self.sonar_np.removeNode()
        self.sonar_np = self.render.attachNewNode("sonar")
        if self.sonar_pts:
            node = make_point_cloud(self.sonar_pts)
            np2  = self.sonar_np.attachNewNode(node)
            np2.setRenderMode(RenderModeAttrib.MPoint, 6.0)

    def _draw_force_vectors(self, dx, dy, dz, rx, ry, rz):
        """
        Affiche deux flèches depuis le sous-marin :
          cyan   = vecteur de déplacement résultant
          orange = composante répulsive sonar
        """
        self.force_np.removeNode()
        self.force_np = self.render.attachNewNode("force")
        SCALE = 8.0
        px, py, pz = self.sx, self.sy, self.sz

        mag = math.sqrt(dx**2 + dy**2 + dz**2)
        if mag > 0:
            ls = LineSegs(); ls.setColor(0, 1, 1, 1); ls.setThickness(3)
            ls.moveTo(px, py, pz)
            ls.drawTo(px + dx/mag*SCALE, py + dy/mag*SCALE, pz + dz/mag*SCALE)
            self.force_np.attachNewNode(ls.create())

        rmag = math.sqrt(rx**2 + ry**2 + rz**2)
        if rmag > 0.01:
            ls2 = LineSegs(); ls2.setColor(1, 0.5, 0, 1); ls2.setThickness(2)
            ls2.moveTo(px, py, pz)
            ls2.drawTo(px + rx/rmag*SCALE*0.6,
                       py + ry/rmag*SCALE*0.6,
                       pz + rz/rmag*SCALE*0.6)
            self.force_np.attachNewNode(ls2.create())

    # ── HUD ───────────────────────────────────────────────────────────────────
    def _build_hud(self):
        self.h_pos   = OnscreenText("", pos=(-1.30, .92), scale=.050,
                                    fg=(.7,.8,.86,1), align=TextNode.ALeft, mayChange=True)
        self.h_mode  = OnscreenText("", pos=( .42,  .92), scale=.060,
                                    fg=(0,.78,.47,1), align=TextNode.ALeft, mayChange=True)
        self.h_sonar = OnscreenText("", pos=( .42,  .76), scale=.045,
                                    fg=(1,.6,0,1),   align=TextNode.ALeft, mayChange=True)

    def _update_hud(self):
        cap_d = math.degrees(self.cap) % 360
        prof  = SURFACE_Z - self.sz
        self.h_pos.setText(
            f"Position : ({self.sx:.1f}m, {self.sy:.1f}m, {self.sz:.1f}m)\n"
            f"Profondeur: {prof:.1f} m\n"
            f"Cap      : {cap_d:.1f} deg\n"
            f"Echos    : {len(self.sonar_pts)}\n"
            f"Portee   : {PORTEE_MAX} m\n\n"
            f"WASD/Fleches : X-Y  (manuel)\n"
            f"+ / -        : remonter / plonger\n"
            f"TAB          : MANUEL / SONAR\n"
            f"LMB drag     : orbiter camera\n"
            f"Q / ESC      : quitter"
        )

        mode_colors = {
            "manuel": (1, .70, 0,   1),
            "sonar":  (1, .40, .10, 1),
        }
        self.h_mode.setFg(mode_colors.get(self.mode, (.7,.8,.86,1)))
        self.h_mode.setText(f"MODE : {self.mode.upper()}  [TAB]")

        if self.mode == "sonar":
            rx, ry, rz = self.rep_vec
            rmag = math.sqrt(rx**2 + ry**2 + rz**2)
            n_close = sum(
                1 for (hx, hy, hz) in self.sonar_pts
                if math.sqrt((self.sx-hx)**2 + (self.sy-hy)**2 + (self.sz-hz)**2) < INFLUENCE_RANGE
            )
            intensity  = min(rmag / (K_REP * 0.5), 1.0)
            filled     = int(intensity * 10)
            bar        = "█" * filled + "░" * (10 - filled)
            self.h_sonar.setText(
                f"SONAR NAV (champ de potentiel)\n"
                f"Echos dans influence : {n_close}\n"
                f"Force repulsive      : {rmag:.2f}\n"
                f"Intensite : [{bar}]\n"
                f"  cyan   = vecteur resultant\n"
                f"  orange = composante repulsion"
            )
            self.h_sonar.show()
        else:
            self.h_sonar.hide()

    # ── Clavier ───────────────────────────────────────────────────────────────
    def _setup_keys(self):
        for k in ["arrow_left","arrow_right","arrow_up","arrow_down","a","d","w","s"]:
            self.accept(k,         self._kd, [k])
            self.accept(k + "-up", self._ku, [k])
        for ev in ("+", "="):
            self.accept(ev,         self._kd, ["plus"])
            self.accept(ev + "-up", self._ku, ["plus"])
        for ev in ("-", "_"):
            self.accept(ev,         self._kd, ["minus"])
            self.accept(ev + "-up", self._ku, ["minus"])
        self.accept("tab",    self._toggle)
        self.accept("c",      sys.exit)
        self.accept("escape", sys.exit)

    def _kd(self, k): self.keys[k] = True
    def _ku(self, k): self.keys[k] = False

    def _toggle(self):
        self.mode_idx = (self.mode_idx + 1) % len(self.modes)
        self.mode     = self.modes[self.mode_idx]

    # ── Boucle principale ─────────────────────────────────────────────────────
    def _loop(self, task):
        dx, dy, dz = 0.0, 0.0, 0.0
        rx, ry, rz = 0.0, 0.0, 0.0

        if self.mode == "manuel":
            s = self.spd; sz = self.spd_z
            if self.keys["arrow_left"]  or self.keys["a"]: dx -= s
            if self.keys["arrow_right"] or self.keys["d"]: dx += s
            if self.keys["arrow_up"]    or self.keys["w"]: dy += s
            if self.keys["arrow_down"]  or self.keys["s"]: dy -= s
            if self.keys["plus"]:  dz += sz
            if self.keys["minus"]: dz -= sz

        elif self.mode == "sonar":
            # Calcul des forces à partir du nuage sonar courant
            dx, dy, dz, rx, ry, rz = compute_sonar_navigation(
                self.sx, self.sy, self.sz,
                self.sonar_pts, self.pt_b
            )
            self.rep_vec = (rx, ry, rz)

        if dx or dy:
            self.cap = math.atan2(dy, dx)

        self.sx = max(1., min(WORLD_W-1, self.sx + dx))
        self.sy = max(1., min(WORLD_H-1, self.sy + dy))
        self.sz = max(1., min(WORLD_D-1, self.sz + dz))
        self._sync_sub()

        self.tick += 1
        if self.tick >= REFRESH_SONAR or (dx or dy or dz):
            self.sonar_pts = sonar_scan(self.sx, self.sy, self.sz, self.obs)
            self._draw_sonar()
            self.tick = 0

        if self.mode == "sonar":
            self._draw_force_vectors(dx, dy, dz, rx, ry, rz)
        else:  # manuel : on efface les flèches
            self.force_np.removeNode()
            self.force_np = self.render.attachNewNode("force")

        self._update_hud()
        return Task.cont


SubApp().run()
