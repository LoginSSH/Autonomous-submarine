"""
submarine_panda3D.py — Sous-marin 3D avec Panda3D (vraie 3D, axe Z)

Pathfinding : RRT* en 3D 

Contrôles
  ZQSD/Flèches  déplacement horizontal (X, Y)
  +             remonter   (Z+)
  -             plonger    (Z-)
  TAB           manuel / autonome
  M             relancer la mission depuis la position actuelle
  LMB drag      orbiter la caméra
  Molette       zoom
  Q / ESC       quitter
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
WORLD_W, WORLD_H, WORLD_D = 80.0, 60.0, 25.0     # X, Y, Z 
SURFACE_Z      = WORLD_D                          # surface de l'eau (haut)
PORTEE_MAX     = 30.0
N_RAY_THETA    = 50   # rayons en azimut
N_RAY_PHI      = 50    # rayons en élévation  
RAYON_SECURITE = 3.0
REFRESH_SONAR  = 15

# ── RRT* 3D ───────────────────────────────────────────────────────────────────
class Node:
    __slots__ = ("x", "y", "z", "parent", "cost")

    def __init__(self, x, y, z):
        self.x = x; self.y = y; self.z = z
        self.parent = None
        self.cost = 0.0


def _d3(a, b):
    return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)


def near_nodes(tree, new, radius):
    return [n for n in tree if _d3(n, new) <= radius]


def plan_rrt(start, goal, obstacles, bounds,
             step=2.0, max_iter=4000,
             goal_bias=0.2, margin=0.5):

    radius = 6.0  # rayon de voisinage RRT*

    def free(n):
        return all(math.sqrt((n.x-o.cx)**2 + (n.y-o.cy)**2 + (n.z-o.cz)**2)
                   > o.rayon + margin for o in obstacles)

    def seg_free(a, b):
        d = _d3(a, b)
        steps = max(2, int(d / 0.4))
        for i in range(steps + 1):
            t = i / steps
            if not free(Node(a.x + t*(b.x-a.x),
                             a.y + t*(b.y-a.y),
                             a.z + t*(b.z-a.z))):
                return False
        return True

    ns, ng = Node(*start), Node(*goal)
    ns.cost = 0.0

    tree = [ns]

    for _ in range(max_iter):

        # ── Sampling ──
        if np.random.rand() < goal_bias:
            rnd = ng
        else:
            rnd = Node(np.random.uniform(bounds[0], bounds[3]),
                       np.random.uniform(bounds[1], bounds[4]),
                       np.random.uniform(bounds[2], bounds[5]))

        # ── Nearest ──
        near = min(tree, key=lambda n: _d3(n, rnd))
        d = _d3(near, rnd)
        if d == 0:
            continue

        r = min(step, d) / d

        new = Node(
            near.x + r*(rnd.x-near.x),
            near.y + r*(rnd.y-near.y),
            near.z + r*(rnd.z-near.z)
        )

        if not free(new) or not seg_free(near, new):
            continue

        # ── Choix du meilleur parent ──
        neighbors = near_nodes(tree, new, radius)

        best_parent = near
        best_cost = near.cost + _d3(near, new)

        for n in neighbors:
            if seg_free(n, new):
                c = n.cost + _d3(n, new)
                if c < best_cost:
                    best_parent = n
                    best_cost = c

        new.parent = best_parent
        new.cost = best_cost

        tree.append(new)

        # ── Rewiring ──
        for n in neighbors:
            if n == best_parent:
                continue

            if seg_free(new, n):
                new_cost = new.cost + _d3(new, n)
                if new_cost < n.cost:
                    n.parent = new
                    n.cost = new_cost

        # ── Connexion objectif ──
        if _d3(new, ng) < step:
            if seg_free(new, ng):
                ng.parent = new
                ng.cost = new.cost + _d3(new, ng)

                path, n = [], ng
                while n:
                    path.append((n.x, n.y, n.z))
                    n = n.parent

                return path[::-1], tree

    return None, tree

# ── Domaine ───────────────────────────────────────────────────────────────────
class Obstacle:
    def __init__(self, cx, cy, cz, r):
        self.cx = cx; self.cy = cy; self.cz = cz; self.rayon = r

class Mission:
    ATTENTE  = "attente";  CALCUL = "calcul"; EN_ROUTE = "en_route"
    ARRIVEE  = "arrivee";  ECHEC  = "echec"

    def __init__(self, a, b, obs, bounds):
        self.a = a; self.b = b; self.obs = obs; self.bounds = bounds
        self.etat = self.ATTENTE
        self.chemin = []; self.arbre = []; self.idx = 0
        self.spd = 0.10; self.thr = 1.5

    def lancer(self):
        self.etat = self.CALCUL
        p, t = plan_rrt(self.a, self.b, self.obs, self.bounds, margin=RAYON_SECURITE)
        self.arbre = t
        if p:
            self.chemin = p; self.idx = 1; self.etat = self.EN_ROUTE
        else:
            self.etat = self.ECHEC

    def update(self, sx, sy, sz):
        if self.etat != self.EN_ROUTE:
            return 0.0, 0.0, 0.0
        while self.idx < len(self.chemin):
            wx, wy, wz = self.chemin[self.idx]
            if math.sqrt((wx-sx)**2 + (wy-sy)**2 + (wz-sz)**2) < self.thr:
                self.idx += 1
            else:
                break
        else:
            self.etat = self.ARRIVEE; return 0.0, 0.0, 0.0
        if self.idx >= len(self.chemin):
            self.etat = self.ARRIVEE; return 0.0, 0.0, 0.0
        wx, wy, wz = self.chemin[self.idx]
        dx, dy, dz = wx-sx, wy-sy, wz-sz
        d = math.sqrt(dx*dx + dy*dy + dz*dz)
        if d == 0: return 0.0, 0.0, 0.0
        return dx/d*self.spd, dy/d*self.spd, dz/d*self.spd

# ── Sonar 3D ──────────────────────────────────────────────────────────────────
def sonar_scan(sx, sy, sz, obstacles):
    """Rayons sphériques (theta azimut × phi élévation)."""
    pts = []
    thetas = np.linspace(0, 2*np.pi, N_RAY_THETA, endpoint=False)
    phis   = np.linspace(-np.pi/2 + 0.05, np.pi/2 - 0.05, N_RAY_PHI)
    for phi in phis:
        cphi = math.cos(phi); sphi = math.sin(phi)
        for th in thetas:
            dx = cphi * math.cos(th)
            dy = cphi * math.sin(th)
            dz = sphi
            dmin = PORTEE_MAX; hit = False
            for o in obstacles:
                fx = sx - o.cx; fy = sy - o.cy; fz = sz - o.cz
                b = 2*(fx*dx + fy*dy + fz*dz)
                c = fx*fx + fy*fy + fz*fz - o.rayon*o.rayon
                disc = b*b - 4*c
                if disc >= 0:
                    rd = math.sqrt(disc)
                    for t in [(-b - rd)/2, (-b + rd)/2]:
                        if 0.1 < t < dmin:
                            dmin = t; hit = True
            if hit:
                pts.append((sx + dmin*dx, sy + dmin*dy, sz + dmin*dz))
    return pts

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

        # État sous-marin
        self.sx, self.sy, self.sz = 5.0, 5.0, 12.0
        self.cap  = 0.0
        self.spd  = 0.18
        self.spd_z = 0.15
        self.mode = "autonome"
        self.keys = {k: False for k in
                     ["arrow_left","arrow_right","arrow_up","arrow_down",
                      "a","d","w","s","plus","minus"]}
        self.tick        = 0
        self.prev_wp_idx = -1
        self.sonar_pts   = []

        # Obstacles 3D
        self.obs = [

            Obstacle(20,  5, 12, 3.0),
            Obstacle(55, 45, 15, 4.0),
            Obstacle(15, 48, 18, 10.0),
            Obstacle(65, 20,  8, 3.0),
            Obstacle(40, 35, 12, 10),
            Obstacle(70, 50, 20, 2.0),
            Obstacle(30, 25,  6, 2.5),
            Obstacle(50, 15, 18, 2.0),
            Obstacle(40, 33, 5, 10.0),
            Obstacle(50, 5, 3, 2.0),
            Obstacle(5, 30, 15, 5.0),
        ]
        self.pt_a   = (2.0, 2.0, 25.0)
        self.pt_b   = (74.0, 54.0, 1.0)
        self.bounds = (1.0, 1.0, 1.0, WORLD_W-1, WORLD_H-1, WORLD_D-1)
        self.mission = Mission(self.pt_a, self.pt_b, self.obs, self.bounds)
        self.mission.lancer()

        self._setup_cam()
        self._setup_lights()
        self._build_scene()

        self.sonar_np = self.render.attachNewNode("sonar")
        self.path_np  = self.render.attachNewNode("path")
        self.rrt_np   = self.render.attachNewNode("rrt")
        self._draw_rrt()
        self._draw_path()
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
        # Sol (Z=0)
        cm = CardMaker("floor"); cm.setFrame(0, WORLD_W, 0, WORLD_H)
        fl = self.render.attachNewNode(cm.generate())
        fl.setP(-90); fl.setZ(0); fl.setColor(.04,.07,.15,1)
        # Surface (Z=WORLD_D)
        cm2 = CardMaker("surf"); cm2.setFrame(0, WORLD_W, 0, WORLD_H)
        sf = self.render.attachNewNode(cm2.generate())
        sf.setP(-90); sf.setZ(SURFACE_Z); sf.setColor(.10,.30,.55,.25)
        sf.setTransparency(TransparencyAttrib.MAlpha)

        # Cube de l'arène (lignes)
        cube = LineSegs(); cube.setColor(.15,.25,.40,1); cube.setThickness(1)
        for z in (0, SURFACE_Z):
            cube.moveTo(0,0,z); cube.drawTo(WORLD_W,0,z)
            cube.drawTo(WORLD_W,WORLD_H,z); cube.drawTo(0,WORLD_H,z)
            cube.drawTo(0,0,z)
        for (x, y) in [(0,0),(WORLD_W,0),(WORLD_W,WORLD_H),(0,WORLD_H)]:
            cube.moveTo(x,y,0); cube.drawTo(x,y,SURFACE_Z)
        # Grille au sol
        for x in range(0, int(WORLD_W)+1, 10):
            cube.moveTo(x,0,0.02); cube.drawTo(x,WORLD_H,0.02)
        for y in range(0, int(WORLD_H)+1, 10):
            cube.moveTo(0,y,0.02); cube.drawTo(WORLD_W,y,0.02)
        self.render.attachNewNode(cube.create())

        # Obstacles (vraies sphères 3D)
        for o in self.obs:
            sp = self.loader.loadModel("models/misc/sphere")
            sp.setScale(o.rayon, o.rayon, o.rayon)
            sp.setPos(o.cx, o.cy, o.cz)
            sp.setColor(.15,.40,.85,.55)
            sp.setTransparency(TransparencyAttrib.MAlpha)
            sp.reparentTo(self.render)
            # Lignes du contour (3 grands cercles)
            ring = LineSegs(); ring.setColor(.30,.60,1,1); ring.setThickness(1.5)
            for axis in ("xy","xz","yz"):
                first = True
                for i in range(49):
                    a = 2*math.pi*i/48; ca, sa = math.cos(a), math.sin(a)
                    if axis == "xy":
                        p = (o.cx+o.rayon*ca, o.cy+o.rayon*sa, o.cz)
                    elif axis == "xz":
                        p = (o.cx+o.rayon*ca, o.cy, o.cz+o.rayon*sa)
                    else:
                        p = (o.cx, o.cy+o.rayon*ca, o.cz+o.rayon*sa)
                    (ring.moveTo if first else ring.drawTo)(*p)
                    first = False
            self.render.attachNewNode(ring.create())

        # Sous-marin
        self.sub_np = self.render.attachNewNode("sub")
        body = self.loader.loadModel("models/misc/sphere")
        body.setScale(2.2, 0.95, 0.75); body.setColor(0,.95,.55,1)
        body.reparentTo(self.sub_np)
        # Sphère de sécurité
        safe = self.loader.loadModel("models/misc/sphere")
        safe.setScale(RAYON_SECURITE)
        safe.setColor(.85,.20,.20,.10); safe.setTransparency(TransparencyAttrib.MAlpha)
        safe.reparentTo(self.sub_np)
        # Sphère de portée sonar
        sr = self.loader.loadModel("models/misc/sphere")
        sr.setScale(PORTEE_MAX)
        sr.setColor(0,.78,.39,.025); sr.setTransparency(TransparencyAttrib.MAlpha)
        sr.reparentTo(self.sub_np)
        self._sync_sub()

        # Points A et B (sphères + colonne verticale)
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
    def _draw_rrt(self):
        self.rrt_np.removeNode()
        self.rrt_np = self.render.attachNewNode("rrt")
        ls = LineSegs(); ls.setColor(.15,.25,.40,1); ls.setThickness(1)
        for n in self.mission.arbre:
            if n.parent:
                ls.moveTo(n.parent.x, n.parent.y, n.parent.z)
                ls.drawTo(n.x, n.y, n.z)
        if ls.getNumVertices() > 0:
            self.rrt_np.attachNewNode(ls.create())

    def _draw_path(self):
        self.path_np.removeNode()
        self.path_np = self.render.attachNewNode("path")
        ch = self.mission.chemin
        if len(ch) >= 2:
            ls = LineSegs(); ls.setColor(.55,.35,1,1); ls.setThickness(3)
            for i, (x, y, z) in enumerate(ch):
                (ls.moveTo if i == 0 else ls.drawTo)(x, y, z)
            self.path_np.attachNewNode(ls.create())
        for i, (x, y, z) in enumerate(ch):
            sp = self.loader.loadModel("models/misc/sphere")
            if i == self.mission.idx:
                sp.setColor(1, 1, 1, 1); sp.setScale(.55)
            else:
                sp.setColor(.7,.47,1,1); sp.setScale(.30)
            sp.setPos(x, y, z); sp.reparentTo(self.path_np)

    def _draw_sonar(self):
        self.sonar_np.removeNode()
        self.sonar_np = self.render.attachNewNode("sonar")
        if self.sonar_pts:
            node = make_point_cloud(self.sonar_pts)
            np2  = self.sonar_np.attachNewNode(node)
            np2.setRenderMode(RenderModeAttrib.MPoint, 6.0)

    # ── HUD ───────────────────────────────────────────────────────────────────
    def _build_hud(self):
        self.h_pos  = OnscreenText("", pos=(-1.30, .92), scale=.050,
                                   fg=(.7,.8,.86,1), align=TextNode.ALeft, mayChange=True)
        self.h_miss = OnscreenText("", pos=(-1.30,-.72), scale=.050,
                                   fg=(.7,.8,.86,1), align=TextNode.ALeft, mayChange=True)
        self.h_mode = OnscreenText("", pos=(.42, .92), scale=.060,
                                   fg=(0,.78,.47,1), align=TextNode.ALeft, mayChange=True)

    def _update_hud(self):
        cap_d = math.degrees(self.cap) % 360
        prof  = SURFACE_Z - self.sz
        self.h_pos.setText(
            f"Position : ({self.sx:.1f}m, {self.sy:.1f}m, {self.sz:.1f}m)\n"
            f"Profondeur: {prof:.1f} m\n"
            f"Cap      : {cap_d:.1f} deg\n"
            f"Echos    : {len(self.sonar_pts)}\n"
            f"Portee   : {PORTEE_MAX} m\n\n"
            f"WASD/Fleches : X-Y\n"
            f"+ / -        : remonter / plonger\n"
            f"TAB          : changer mode\n"
            f"M            : relancer mission\n"
            f"LMB drag     : orbiter camera\n"
            f"Q / ESC      : quitter"
        )
        m = self.mission
        cols = {
            m.ATTENTE: (.6,.6,.6,1), m.CALCUL: (1,.78,0,1),
            m.EN_ROUTE:(0,.78,.47,1), m.ARRIVEE:(0,1,.31,1), m.ECHEC:(1,.24,.24,1),
        }
        prog = f"{m.idx}/{len(m.chemin)}" if m.chemin else "-"
        self.h_miss.setText(
            f"MISSION AUTONOME 3D\n"
            f"Etat      : {m.etat.upper()}\n"
            f"Waypoints : {prog}\n"
            f"M : lancer / relancer"
        )
        self.h_miss.setFg(cols.get(m.etat, (.7,.8,.86,1)))
        col = (0,.78,.47,1) if self.mode == "autonome" else (1,.7,0,1)
        self.h_mode.setFg(col)
        self.h_mode.setText(f"MODE : {self.mode.upper()}  [TAB]")

    # ── Clavier ───────────────────────────────────────────────────────────────
    def _setup_keys(self):
        # Touches de mouvement
        for k in ["arrow_left","arrow_right","arrow_up","arrow_down","a","d","w","s"]:
            self.accept(k,         self._kd, [k])
            self.accept(k + "-up", self._ku, [k])
        # + et - (et leurs équivalents sans Shift)
        for ev in ("+", "="):
            self.accept(ev,        self._kd, ["plus"])
            self.accept(ev + "-up",self._ku, ["plus"])
        for ev in ("-", "_"):
            self.accept(ev,        self._kd, ["minus"])
            self.accept(ev + "-up",self._ku, ["minus"])

        self.accept("tab",    self._toggle)
        self.accept("m",      self._relaunch)
        self.accept("c",      sys.exit)
        self.accept("escape", sys.exit)

    def _kd(self, k): self.keys[k] = True
    def _ku(self, k): self.keys[k] = False

    def _toggle(self):
        self.mode = "manuel" if self.mode == "autonome" else "autonome"

    def _relaunch(self):
        self.mission = Mission((self.sx, self.sy, self.sz),
                               self.pt_b, self.obs, self.bounds)
        self.mission.lancer()
        self.mode = "autonome"
        self._draw_rrt()
        self._draw_path()
        self.prev_wp_idx = -1

    # ── Boucle principale ─────────────────────────────────────────────────────
    def _loop(self, task):
        dx, dy, dz = 0.0, 0.0, 0.0
        if self.mode == "manuel":
            s = self.spd; sz = self.spd_z
            if self.keys["arrow_left"]  or self.keys["a"]: dx -= s
            if self.keys["arrow_right"] or self.keys["d"]: dx += s
            if self.keys["arrow_up"]    or self.keys["w"]: dy += s
            if self.keys["arrow_down"]  or self.keys["s"]: dy -= s
            if self.keys["plus"]:  dz += sz
            if self.keys["minus"]: dz -= sz
        else:
            dx, dy, dz = self.mission.update(self.sx, self.sy, self.sz)

        if dx or dy:
            self.cap = math.atan2(dy, dx)
        self.sx = max(1., min(WORLD_W-1, self.sx + dx))
        self.sy = max(1., min(WORLD_H-1, self.sy + dy))
        self.sz = max(1., min(WORLD_D-1, self.sz + dz))
        self._sync_sub()

        if self.mission.idx != self.prev_wp_idx:
            self._draw_path()
            self.prev_wp_idx = self.mission.idx

        self.tick += 1
        if self.tick >= REFRESH_SONAR or (dx or dy or dz):
            self.sonar_pts = sonar_scan(self.sx, self.sy, self.sz, self.obs)
            self._draw_sonar()
            self.tick = 0

        self._update_hud()
        return Task.cont


SubApp().run()
