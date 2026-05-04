"""
submarine_sonar_nav.py
Navigation par champ de potentiel de Khatib guidée par le sonar.
  - Chaque écho sonar dans le rayon d'influence génère une force répulsive
  - Le point B génère une force attractive
  - Le sous-marin suit la résultante (navigation réactive)

Modes :
  MANUEL  — contrôle clavier
  AUTONOME — champ de potentiel guidé par les retours sonar

Visualisation en mode AUTONOME :
  Flèche cyan   = vecteur de déplacement résultant
  Flèche orange = composante répulsive (sonar)

Contrôles
  WASD / Flèches  déplacement horizontal  (mode manuel)
  + / -           remonter / plonger      (mode manuel)
  TAB             basculer MANUEL ↔ AUTONOME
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


# Volume du monde 
WORLD_W, WORLD_H, WORLD_D = 200, 200, 100
SURFACE_Z      = WORLD_D
SONAR_PORTEE_MAX     = 100.0
N_RAY_PHI      = 50   # azimut
N_RAY_THETA    = 50   # élévation
REFRESH_SONAR  = 15

# Paramètres champ de potentiel 
K_ATTRACTION    = 1.0
K_REPULSION     = 25.0
INFLUENCE_RANGE = 12.0
SPEED_SONAR     = 0.15

# Palette 
COL_BG       = (0.02, 0.05, 0.12, 1)
COL_FLOOR    = (0.03, 0.05, 0.12, 1)
COL_SURFACE  = (0.08, 0.28, 0.60, 0.18)
COL_GRID     = (0.16, 0.30, 0.54, 1)
COL_BOX      = (0.12, 0.22, 0.45, 1)
COL_OBS_FILL = (0.10, 0.35, 0.82, 0.40)
COL_OBS_RING = (0.35, 0.65, 1.00, 1)
COL_SUB      = (0.10, 0.72, 0.52, 1)
COL_PT_A     = (0.15, 1.00, 0.55, 1)
COL_PT_B     = (1.00, 0.82, 0.10, 1)


class Obstacle:
    def __init__(self, cx, cy, cz, r):
        self.cx = cx
        self.cy = cy
        self.cz = cz
        self.rayon = r


# Sonar 3D 
def sonar_scan(sx, sy, sz, obstacles):
    """Rayons sphériques (phi azimut * theta élévation)."""
    pts = []
    phis   = np.linspace(0, 2*np.pi, N_RAY_PHI)    # azimut
    thetas = np.linspace(0, 2*np.pi, N_RAY_THETA)   # élévation
    for th in thetas:
        cth = math.cos(th)
        sth = math.sin(th)
        for phi in phis:
            dx = sth * math.cos(phi)
            dy = sth * math.sin(phi)
            dz = cth
            dmax = SONAR_PORTEE_MAX
            for obs in obstacles:
                fx = sx - obs.cx
                fy = sy - obs.cy
                fz = sz - obs.cz
                a=1.0
                b = 2*(fx*dx + fy*dy + fz*dz)
                c = fx**2 + fy**2 + fz**2 - obs.rayon**2
                delta = b**2 - 4*a*c
                if delta >= 0:
                    racine_delta = math.sqrt(delta)
                    t = (-b - racine_delta) / (2*a)
                    if 0 < t < dmax:
                        pts.append((sx + t*dx, sy + t*dy, sz + t*dz))
    return pts


# Navigation par champ de potentiel 
def compute_sonar_navigation(sx, sy, sz, sonar_pts, goal):
    """
    F_totale = F_attractive(but) + Σ F_répulsive(écho sonar proche)
    Retourne (dx, dy, dz, rx, ry, rz).
    """
    gx, gy, gz = goal
    dx_g = gx - sx; dy_g = gy - sy; dz_g = gz - sz
    d_goal = math.sqrt(dx_g**2 + dy_g**2 + dz_g**2)
    if d_goal < 1.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    ax = K_ATTRACTION * dx_g / d_goal
    ay = K_ATTRACTION * dy_g / d_goal
    az = K_ATTRACTION * dz_g / d_goal

    rx, ry, rz = 0.0, 0.0, 0.0
    for (hx, hy, hz) in sonar_pts:
        ddx = sx - hx; ddy = sy - hy; ddz = sz - hz
        d_hit = math.sqrt(ddx**2 + ddy**2 + ddz**2)
        if d_hit < 0.1 or d_hit > INFLUENCE_RANGE:
            continue
        factor = K_REPULSION * (1.0/d_hit - 1.0/INFLUENCE_RANGE) / (d_hit**2)
        rx += factor * ddx / d_hit
        ry += factor * ddy / d_hit
        rz += factor * ddz / d_hit

    fx = ax + rx; fy = ay + ry; fz = az + rz
    mag = math.sqrt(fx**2 + fy**2 + fz**2)
    if mag == 0:
        return 0.0, 0.0, 0.0, rx, ry, rz
    return (fx/mag*SPEED_SONAR, fy/mag*SPEED_SONAR, fz/mag*SPEED_SONAR, rx, ry, rz)

def make_point_cloud(points):
    """Nuage de points rouges — intersections sonar/obstacles."""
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


# Application
class SubApp(ShowBase):
    def __init__(self):
        super().__init__()
        self.setBackgroundColor(*COL_BG)
        self.disableMouse()

        self.sx, self.sy, self.sz = 5.0, 5.0, 50.0
        self.cap   = 0.0
        self.spd   = 0.18
        self.spd_z = 0.15

        self.modes    = ["manuel", "sonar"]
        self.mode_idx = 1
        self.mode     = self.modes[self.mode_idx]

        self.keys = {k: False for k in
                     ["arrow_left", "arrow_right", "arrow_up", "arrow_down",
                      "a", "d", "w", "s", "plus", "minus"]}
        self.tick      = 0
        self.sonar_pts = []
        self.rep_vec   = (0.0, 0.0, 0.0)

        self.obs = [
            Obstacle( 50,  17,  48,  8.0),
            Obstacle(138, 150,  60, 10.0),
            Obstacle( 38, 160,  72, 25.0),
            Obstacle(163,  67,  32,  8.0),
            Obstacle(100, 117,  48, 25.0),
            Obstacle(175, 167,  80,  5.0),
            Obstacle( 75,  83,  24,  6.0),
            Obstacle(125,  50,  72,  5.0),
            Obstacle(100, 110,  20, 25.0),
            Obstacle(125,  17,  12,  5.0),
            Obstacle( 13, 100,  60, 12.0),
        ]
        self.pt_a = (5.0,   5.0, 90.0)
        self.pt_b = (190.0, 190.0, 5.0)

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

    # Lumières 
    def _setup_lights(self):
        al = AmbientLight("a"); al.setColor(LColor(.30, .40, .55, 1))
        self.render.setLight(self.render.attachNewNode(al))
        dl = DirectionalLight("d"); dl.setColor(LColor(.85, .90, 1, 1))
        dn = self.render.attachNewNode(dl); dn.setHpr(45, -60, 0)
        self.render.setLight(dn)

    # Scène 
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

        # Grille du fond (pas de 20 m)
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

        # Obstacles : sphère + 3 anneaux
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

        # Sous-marin
        self.sub_np = self.render.attachNewNode("sub")
        body = self.loader.loadModel("models/misc/sphere")
        body.setScale(1.0); body.setColor(*COL_SUB)
        body.reparentTo(self.sub_np)
        self.sub_np.setPos(self.sx, self.sy, self.sz)

        # Points A et B : sphère + ligne verticale
        for pt, col in [(self.pt_a, COL_PT_A), (self.pt_b, COL_PT_B)]:
            sp = self.loader.loadModel("models/misc/sphere")
            sp.setScale(1.3); sp.setPos(*pt); sp.setColor(*col)
            sp.reparentTo(self.render)
            ls = LineSegs(); ls.setColor(*col); ls.setThickness(1.5)
            ls.moveTo(pt[0], pt[1], 0); ls.drawTo(pt[0], pt[1], SURFACE_Z)
            self.render.attachNewNode(ls.create())

    def _draw_sonar(self):
        self.sonar_np.removeNode()
        self.sonar_np = self.render.attachNewNode("sonar")
        if self.sonar_pts:
            np2 = self.sonar_np.attachNewNode(make_point_cloud(self.sonar_pts))
            np2.setRenderMode(RenderModeAttrib.MPoint, 5.0)

    def _draw_force_vectors(self, dx, dy, dz, rx, ry, rz):
        """Cyan = résultante, orange = répulsion sonar."""
        self.force_np.removeNode()
        self.force_np = self.render.attachNewNode("force")
        SCALE = 9.0
        px, py, pz = self.sx, self.sy, self.sz

        mag = math.sqrt(dx**2 + dy**2 + dz**2)
        if mag > 0:
            ls = LineSegs(); ls.setColor(0, 1, 1, 1); ls.setThickness(3)
            ls.moveTo(px, py, pz)
            ls.drawTo(px + dx/mag*SCALE, py + dy/mag*SCALE, pz + dz/mag*SCALE)
            self.force_np.attachNewNode(ls.create())

        rmag = math.sqrt(rx**2 + ry**2 + rz**2)
        if rmag > 0.01:
            ls2 = LineSegs(); ls2.setColor(1, 0.52, 0.05, 1); ls2.setThickness(2)
            ls2.moveTo(px, py, pz)
            ls2.drawTo(px + rx/rmag*SCALE*0.65,
                       py + ry/rmag*SCALE*0.65,
                       pz + rz/rmag*SCALE*0.65)
            self.force_np.attachNewNode(ls2.create())

    def _hud_left_x(self):
        return -self.getAspectRatio() + 0.03

    def _place_hud_left(self):
        x = self._hud_left_x()
        self.h_pos.setPos(x, .92)
        self.h_dist.setPos(1.20, .82)
        self.h_mode.setPos(1.20, .92)
  

    # HUD 
    def _build_hud(self):
        x = self._hud_left_x()
        self.h_pos  = OnscreenText('', pos=(-1.90, .92), scale=.05,
                                   fg=(.62, .78, .88, 1), align=TextNode.ALeft,
                                   mayChange=True)
        self.h_dist = OnscreenText('', pos=(1.20, .82), scale=.05,
                                   fg=(.92, .83, .20, 1), align=TextNode.ALeft,
                                   mayChange=True)
        self.h_mode = OnscreenText('', pos=(1.20, .92), scale=.05,
                                   fg=(.62, .78, .88, 1), align=TextNode.ALeft,
                                   mayChange=True)
       

    def _update_hud(self):
        cap_d = math.degrees(self.cap) % 360
        prof  = SURFACE_Z - self.sz
        self.h_pos.setText(
            f"Position  : ({self.sx:.1f}, {self.sy:.1f}, {self.sz:.1f}) m\n"
            f"Profondeur: {prof:.1f} m\n"
            f"Cap       : {cap_d:.1f} deg\n"
            f"Portee    : {SONAR_PORTEE_MAX} m\n"
            f"+ / -          : profondeur\n"
            f"TAB            : Manuel / Autonome\n"
            f"Q / ESC        : quitter"
        )
        mode_colors = {"manuel": (1.00, .70, 0.00, 1), "sonar": (0.10, .90, 0.65, 1)}
        self.h_mode.setFg(mode_colors.get(self.mode, (.7, .8, .86, 1)))
        self.h_mode.setText(f"MODE : {self.mode.upper()}  [TAB]")

        gx, gy, gz = self.pt_b
        d_goal = math.sqrt((gx-self.sx)**2 + (gy-self.sy)**2 + (gz-self.sz)**2)
        self.h_dist.setText(f"Distance du point B : {d_goal:.1f} m")

    # Clavier 
    def _setup_keys(self):
        for k in ["arrow_left", "arrow_right", "arrow_up", "arrow_down", "a", "d", "w", "s"]:
            self.accept(k,         self._kd, [k])
            self.accept(k + "-up", self._ku, [k])
        for ev in ("+", "="):
            self.accept(ev,         self._kd, ["plus"])
            self.accept(ev + "-up", self._ku, ["plus"])
        for ev in ("-", "_"):
            self.accept(ev,         self._kd, ["minus"])
            self.accept(ev + "-up", self._ku, ["minus"])
        self.accept("tab",    self._toggle)
        self.accept("q",      sys.exit)
        self.accept("escape", sys.exit)

    def _kd(self, k): self.keys[k] = True
    def _ku(self, k): self.keys[k] = False

    def _toggle(self):
        self.mode_idx = (self.mode_idx + 1) % len(self.modes)
        self.mode     = self.modes[self.mode_idx]

    # Boucle principale 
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
            dx, dy, dz, rx, ry, rz = compute_sonar_navigation(
                self.sx, self.sy, self.sz, self.sonar_pts, self.pt_b)
            self.rep_vec = (rx, ry, rz)

        if dx or dy:
            self.cap = math.atan2(dy, dx)

        self.sx = max(1., min(WORLD_W-1, self.sx + dx))
        self.sy = max(1., min(WORLD_H-1, self.sy + dy))
        self.sz = max(1., min(WORLD_D-1, self.sz + dz))
        self.sub_np.setPos(self.sx, self.sy, self.sz)

        self.tick += 1
        if self.tick >= REFRESH_SONAR or (dx or dy or dz):
            self.sonar_pts = sonar_scan(self.sx, self.sy, self.sz, self.obs)
            self._draw_sonar()
            self.tick = 0

        if self.mode == "sonar":
            self._draw_force_vectors(dx, dy, dz, rx, ry, rz)
        else:
            self.force_np.removeNode()
            self.force_np = self.render.attachNewNode("force")

        self._update_hud()
        return Task.cont


SubApp().run()
