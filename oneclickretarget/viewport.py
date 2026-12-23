"""The 3D preview: both characters side by side, meshes and skeleton lines, with an orbit camera.

Drawing uses plain OpenGL 3.3. Meshes are skinned on the CPU with numpy, which keeps the shaders trivial
and works with any number of bones.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field

import numpy as np
import OpenGL

OpenGL.ERROR_CHECKING = False
from OpenGL import GL  # noqa: E402
from PySide6.QtCore import QPoint, QRect, Qt  # noqa: E402
from PySide6.QtGui import QSurfaceFormat  # noqa: E402
from PySide6.QtOpenGLWidgets import QOpenGLWidget  # noqa: E402
from PySide6.QtWidgets import QMenu, QToolButton  # noqa: E402

from .mathutil import qfrom_euler, qto_matrix  # noqa: E402
from .skeleton import Character, global_matrices  # noqa: E402

SOURCE_COLOUR = (1.0, 0.55, 0.1)
TARGET_COLOUR = (0.2, 0.6, 1.0)
SOURCE_MESH_COLOUR = (0.62, 0.56, 0.5)
TARGET_MESH_COLOUR = (0.5, 0.56, 0.64)

_MESH_VERTEX = """
#version 330 core
layout(location = 0) in vec3 position;
uniform mat4 view_projection;
uniform mat4 model;
out vec3 world_position;
void main() {
    vec4 world = model * vec4(position, 1.0);
    world_position = world.xyz;
    gl_Position = view_projection * world;
}
"""
_MESH_FRAGMENT = """
#version 330 core
in vec3 world_position;
uniform vec3 colour;
uniform vec3 eye;
out vec4 result;
void main() {
    vec3 normal = normalize(cross(dFdx(world_position), dFdy(world_position)));
    vec3 to_eye = normalize(eye - world_position);
    if (dot(normal, to_eye) < 0.0) normal = -normal;
    float light = 0.35 + 0.65 * max(dot(normal, normalize(to_eye + vec3(0.3, 0.8, 0.2))), 0.0);
    result = vec4(colour * light, 1.0);
}
"""
_LINE_VERTEX = """
#version 330 core
layout(location = 0) in vec3 position;
uniform mat4 view_projection;
uniform mat4 model;
void main() {
    gl_Position = view_projection * model * vec4(position, 1.0);
    gl_PointSize = 6.0;
}
"""
_LINE_FRAGMENT = """
#version 330 core
uniform vec3 colour;
out vec4 result;
void main() { result = vec4(colour, 1.0); }
"""


def configure_surface_format() -> None:
    """Has to run before the QApplication is created."""
    surface_format = QSurfaceFormat()
    surface_format.setVersion(3, 3)
    surface_format.setProfile(QSurfaceFormat.OpenGLContextProfile.CoreProfile)
    surface_format.setDepthBufferSize(24)
    surface_format.setSamples(4)
    QSurfaceFormat.setDefaultFormat(surface_format)


def _compile(vertex_source: str, fragment_source: str) -> int:
    program = GL.glCreateProgram()
    for kind, source in ((GL.GL_VERTEX_SHADER, vertex_source), (GL.GL_FRAGMENT_SHADER, fragment_source)):
        shader = GL.glCreateShader(kind)
        GL.glShaderSource(shader, source)
        GL.glCompileShader(shader)
        if not GL.glGetShaderiv(shader, GL.GL_COMPILE_STATUS):
            raise RuntimeError(GL.glGetShaderInfoLog(shader).decode("utf-8", "replace"))
        GL.glAttachShader(program, shader)
    GL.glLinkProgram(program)
    if not GL.glGetProgramiv(program, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(program).decode("utf-8", "replace"))
    return program


def _perspective(fov_degrees: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / np.tan(np.radians(fov_degrees) * 0.5)
    matrix = np.zeros((4, 4))
    matrix[0, 0] = f / aspect
    matrix[1, 1] = f
    matrix[2, 2] = (far + near) / (near - far)
    matrix[2, 3] = 2.0 * far * near / (near - far)
    matrix[3, 2] = -1.0
    return matrix


def _look_at(eye: np.ndarray, target: np.ndarray, up=(0.0, 1.0, 0.0)) -> np.ndarray:
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray(up, dtype=np.float64))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    matrix = np.eye(4)
    matrix[0, :3] = right
    matrix[1, :3] = up
    matrix[2, :3] = -forward
    matrix[:3, 3] = -matrix[:3, :3] @ eye
    return matrix


def _orthographic(half_height: float, aspect: float, near: float, far: float) -> np.ndarray:
    matrix = np.eye(4)
    matrix[0, 0] = 1.0 / (half_height * aspect)
    matrix[1, 1] = 1.0 / half_height
    matrix[2, 2] = -2.0 / (far - near)
    matrix[2, 3] = -(far + near) / (far - near)
    return matrix


@dataclass
class _GpuMesh:
    vao: int
    vbo: int
    ebo: int
    index_count: int
    vertex_count: int


@dataclass
class Actor:
    """One character in the preview."""

    character: Character | None = None
    colour: tuple[float, float, float] = SOURCE_COLOUR
    mesh_colour: tuple[float, float, float] = SOURCE_MESH_COLOUR
    offset_x: float = 0.0
    centre_x: float = 0.0
    scale: float = 1.0
    # "Source Transform" / "Target Transform": moves, turns and scales the character in the preview only
    user_location: np.ndarray = field(default_factory=lambda: np.zeros(3))
    user_rotation: np.ndarray = field(default_factory=lambda: np.zeros(3))  # degrees around X, Y, Z
    user_scale: float = 1.0
    rest_pelvis: np.ndarray = field(default_factory=lambda: np.zeros(3))
    pelvis_bone: int = -1
    # current pose, in world space
    pos: np.ndarray | None = None
    rot: np.ndarray | None = None
    gscale: np.ndarray | None = None
    gpu: list[_GpuMesh] = field(default_factory=list)
    gpu_stale: bool = True
    skinned: list[np.ndarray] = field(default_factory=list)
    line_vao: int = 0
    line_vbo: int = 0
    trail: np.ndarray | None = None  # where the pelvis goes over the whole animation, in the character's own space
    frame: int = 0


# view name -> (direction from the target to the eye, screen up); None = the orbit (perspective) camera
VIEWS = {
    "Perspective": None,
    "Top": ((0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
    "Bottom": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "Front": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "Back": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    "Side (Right)": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    "Side (Left)": ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
}
# screen layouts: key -> (menu label, default views in screen order)
LAYOUTS = {
    "1": ("1 View", ["Perspective"]),
    "2h": ("2 Views: side by side", ["Perspective", "Side (Right)"]),
    "2v": ("2 Views: one above the other", ["Perspective", "Top"]),
    "3l": ("3 Views: big on the left", ["Perspective", "Top", "Side (Right)"]),
    "3t": ("3 Views: big on top", ["Perspective", "Side (Right)", "Front"]),
    "3c": ("3 Views: three columns", ["Front", "Perspective", "Side (Right)"]),
    "4": ("4 Views: 2 x 2", ["Top", "Perspective", "Side (Right)", "Bottom"]),
}


class Pane:
    """One view of the scene: its kind and, for the flat (orthographic) views, its own pan and zoom."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.pan = np.zeros(3)
        self.half_height = 0.9  # shown above / below the centre (a character is about 1 high)

    @property
    def ortho(self) -> bool:
        return VIEWS[self.kind] is not None


class Viewport(QOpenGLWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.actors = [Actor(colour=SOURCE_COLOUR, mesh_colour=SOURCE_MESH_COLOUR), Actor(colour=TARGET_COLOUR, mesh_colour=TARGET_MESH_COLOUR)]
        self.show_bones = True
        self.show_mesh = True
        self.show_grid = True
        self.show_trail = True
        self.follow = False
        self.stay_in_place = True
        self.layout = "1"  # a key of LAYOUTS
        self.maximized: int | None = None  # with several views: the one shown big (double click)
        self.layouts = {key: [Pane(kind) for kind in kinds] for key, (_, kinds) in LAYOUTS.items()}
        self.on_views_changed = None  # called when the user picks another view for a pane
        self.on_camera_changed = None
        self._drag_pane: Pane | None = None
        self._labels = []
        for i in range(4):
            button = QToolButton(self)
            button.setStyleSheet("QToolButton { background: rgba(20, 21, 24, 170); color: #c8ccd4; border: none; border-radius: 3px;"
                                 " padding: 2px 7px; font-weight: 600; } QToolButton:hover { color: white; background: rgba(40, 44, 52, 220); }")
            button.setToolTip("Change this view")
            button.clicked.connect(lambda _=False, index=i: self._choose_view(index))
            button.hide()
            self._labels.append(button)
        self.yaw = 0.0
        self.pitch = 8.0
        self.distance = 3.3
        self.focus = np.array([0.0, 0.5, 0.0])
        self._last_mouse = QPoint()
        self._ready = False
        self._trash: list[_GpuMesh] = []
        self.setMinimumSize(320, 240)

    # ------------------------------------------------------------- scene

    def set_character(self, slot: int, character: Character | None) -> None:
        actor = self.actors[slot]
        self._trash += actor.gpu
        actor.gpu = []
        actor.character = character
        actor.gpu_stale = True
        actor.pos = actor.rot = actor.gscale = actor.trail = None
        actor.skinned = []
        self.update()

    def set_user_transform(self, slot: int, location, rotation, scale: float) -> None:
        actor = self.actors[slot]
        actor.user_location = np.asarray(location, dtype=np.float64)
        actor.user_rotation = np.asarray(rotation, dtype=np.float64)
        actor.user_scale = float(scale)
        self.update()

    def set_layout(self, slot: int, scale: float, offset_x: float, centre_x: float, pelvis_bone: int, rest_pelvis: np.ndarray) -> None:
        actor = self.actors[slot]
        actor.scale = scale
        actor.offset_x = offset_x
        actor.centre_x = centre_x
        actor.pelvis_bone = pelvis_bone
        actor.rest_pelvis = np.asarray(rest_pelvis, dtype=np.float64)

    def set_pose(self, slot: int, pos: np.ndarray, rot: np.ndarray, gscale: np.ndarray, frame: int = 0) -> None:
        actor = self.actors[slot]
        actor.pos, actor.rot, actor.gscale, actor.frame = pos, rot, gscale, frame
        self.update()

    def set_trail(self, slot: int, positions: np.ndarray | None) -> None:
        """The joints of every frame of the animation (frames, bones, 3), or None: the way of the pelvis is drawn."""
        actor = self.actors[slot]
        usable = positions is not None and len(positions) > 1 and actor.pelvis_bone >= 0
        actor.trail = np.array(positions[:, actor.pelvis_bone]) if usable else None
        self.update()

    def _travel(self) -> np.ndarray:
        """How far the characters have walked from where they stand, on the ground: what Follow adds to the camera."""
        moves = []
        if not self.stay_in_place:
            for actor in self.actors:
                if actor.pos is not None and actor.pelvis_bone >= 0:
                    x, _, z = actor.pos[actor.pelvis_bone] - actor.rest_pelvis
                    moves.append(self._turn(actor)[:3, :3] @ np.array([x, 0.0, z]))
        travel = np.mean(moves, axis=0) if moves else np.zeros(3)
        return travel * np.array([1.0, 0.0, 1.0])

    def set_follow(self, on: bool) -> None:
        """Turning Follow on or off leaves the camera where it is."""
        if on != self.follow:
            self.focus = self.focus + self._travel() * (-1.0 if on else 1.0)
            self.follow = on
            self.update()

    def _centre(self) -> np.ndarray:
        return self.focus + self._travel() if self.follow else self.focus

    def reset_camera(self) -> None:
        self.yaw, self.pitch, self.distance = 0.0, 8.0, 3.3
        self.focus = np.array([0.0, 0.5, 0.0])
        for pane in self._all_panes():
            pane.pan = np.zeros(3)
            pane.half_height = 0.9
        self.update()
        if self.on_camera_changed:
            self.on_camera_changed()

    def has_mesh(self, slot: int) -> bool:
        character = self.actors[slot].character
        return bool(character and character.meshes)

    @property
    def panes(self) -> list[Pane]:
        return self.layouts[self.layout]

    @property
    def quad(self) -> bool:  # several views on screen
        return len(self.panes) > 1

    def _all_panes(self) -> list[Pane]:
        return [pane for panes in self.layouts.values() for pane in panes]

    def view_kinds(self, layout: str) -> list[str]:
        return [pane.kind for pane in self.layouts[layout]]

    def set_view_kinds(self, layout: str, kinds) -> None:
        if isinstance(kinds, str):  # QSettings gives a one-item list back as a plain string
            kinds = [kinds]
        for pane, kind in zip(self.layouts.get(layout, []), kinds or []):
            if kind in VIEWS:
                pane.kind = kind

    def set_view_layout(self, layout: str) -> None:
        self.layout = layout if layout in LAYOUTS else "1"
        self.maximized = None
        self._place_labels()
        self.update()
        if self.on_camera_changed:
            self.on_camera_changed()

    def shows_perspective_only(self) -> bool:
        return self._visible_panes()[0][0].kind == "Perspective" and len(self._visible_panes()) == 1

    # ------------------------------------------------------------- panes
    def _visible_panes(self) -> list[tuple[Pane, QRect]]:
        """The panes on screen and their rectangles in widget (logical) pixels."""
        w, h = self.width(), self.height()
        if self.maximized is not None and self.quad:
            return [(self.panes[self.maximized], QRect(0, 0, w, h))]
        hw, hh = w // 2, h // 2
        key = self.layout
        if key == "2h":
            rects = [QRect(0, 0, hw - 1, h), QRect(hw + 1, 0, w - hw - 1, h)]
        elif key == "2v":
            rects = [QRect(0, 0, w, hh - 1), QRect(0, hh + 1, w, h - hh - 1)]
        elif key == "3l":
            big = (w * 3) // 5
            rects = [QRect(0, 0, big - 1, h), QRect(big + 1, 0, w - big - 1, hh - 1), QRect(big + 1, hh + 1, w - big - 1, h - hh - 1)]
        elif key == "3t":
            big = (h * 3) // 5
            rects = [QRect(0, 0, w, big - 1), QRect(0, big + 1, hw - 1, h - big - 1), QRect(hw + 1, big + 1, w - hw - 1, h - big - 1)]
        elif key == "3c":
            a, b = w // 3, (2 * w) // 3
            rects = [QRect(0, 0, a - 1, h), QRect(a + 1, 0, b - a - 2, h), QRect(b + 1, 0, w - b - 1, h)]
        elif key == "4":
            rects = [QRect(0, 0, hw - 1, hh - 1), QRect(hw + 1, 0, w - hw - 1, hh - 1),
                     QRect(0, hh + 1, hw - 1, h - hh - 1), QRect(hw + 1, hh + 1, w - hw - 1, h - hh - 1)]
        else:
            rects = [QRect(0, 0, w, h)]
        return list(zip(self.panes, rects))

    def _pane_at(self, point) -> tuple[Pane | None, QRect | None]:
        for pane, rect in self._visible_panes():
            if rect.contains(point):
                return pane, rect
        return None, None

    def _place_labels(self) -> None:
        visible = {id(pane): rect for pane, rect in self._visible_panes()}
        for i, button in enumerate(self._labels):
            pane = self.panes[i] if i < len(self.panes) else None
            rect = visible.get(id(pane)) if pane is not None else None
            button.setVisible(rect is not None)
            if rect is not None:
                button.setText(pane.kind + "  ▾")
                button.adjustSize()
                button.move(rect.left() + 8, rect.bottom() - button.height() - 6)

    def _choose_view(self, index: int) -> None:
        pane = self.panes[index]
        menu = QMenu(self)
        for kind in VIEWS:
            action = menu.addAction(kind)
            action.setCheckable(True)
            action.setChecked(kind == pane.kind)
        button = self._labels[index]
        chosen = menu.exec(button.mapToGlobal(button.rect().bottomLeft()))
        if chosen is not None:
            pane.kind = chosen.text()
            pane.pan = np.zeros(3)
            if self.on_views_changed:
                self.on_views_changed()
        self._place_labels()
        self.update()
        if self.on_camera_changed:
            self.on_camera_changed()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._place_labels()

    def _camera(self, pane: Pane, aspect: float):
        """(view projection, eye, target) of a pane."""
        if not pane.ortho:
            target = self._centre()
            yaw, pitch = np.radians(self.yaw), np.radians(self.pitch)
            eye = target + self.distance * np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
            return _perspective(35.0, aspect, 0.02, 200.0) @ _look_at(eye, target), eye, target
        direction, up = (np.asarray(v, float) for v in VIEWS[pane.kind])
        target = self._centre() + pane.pan
        eye = target + direction * 50.0
        return _orthographic(pane.half_height, aspect, 0.1, 200.0) @ _look_at(eye, target, up), eye, target

    # ------------------------------------------------------------ OpenGL

    def initializeGL(self) -> None:
        self._mesh_program = _compile(_MESH_VERTEX, _MESH_FRAGMENT)
        self._line_program = _compile(_LINE_VERTEX, _LINE_FRAGMENT)
        self._free = Actor()  # its line buffer draws the grid and the trails
        for actor in (*self.actors, self._free):
            actor.line_vao = GL.glGenVertexArrays(1)
            actor.line_vbo = GL.glGenBuffers(1)
            GL.glBindVertexArray(actor.line_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, actor.line_vbo)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 0, ctypes.c_void_p(0))
            actor.gpu_stale = True
        GL.glBindVertexArray(0)
        self._ready = True

    def _draw_lines(self, points: np.ndarray, colour, mode: int, width: float = 1.0) -> None:
        """Lines given in world space; the line program is in use and has its view_projection."""
        data = np.ascontiguousarray(points, dtype=np.float32)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._line_program, "model"), 1, False, np.eye(4, dtype=np.float32))
        GL.glUniform3f(GL.glGetUniformLocation(self._line_program, "colour"), *colour)
        GL.glBindVertexArray(self._free.line_vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._free.line_vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_DYNAMIC_DRAW)
        GL.glLineWidth(width)
        GL.glDrawArrays(mode, 0, len(data))

    def _draw_grid(self, centre: np.ndarray) -> None:
        """Ground grid around the view: every fourth line brighter, the X axis red, the Z axis blue."""
        step, extent = 0.25, 4.0
        cx, cz = np.round(centre[0] / step) * step, np.round(centre[2] / step) * step
        groups: dict = {}
        for value in np.arange(-extent, extent + 1e-6, step):
            for at, line, axis in ((cx + value, [[cx + value, 0.0, cz - extent], [cx + value, 0.0, cz + extent]], (0.22, 0.32, 0.55)),
                                   (cz + value, [[cx - extent, 0.0, cz + value], [cx + extent, 0.0, cz + value]], (0.55, 0.22, 0.2))):
                near = abs(at / (4 * step) - round(at / (4 * step))) < 1e-4
                colour = axis if abs(at) < 1e-6 else (0.33, 0.34, 0.37) if near else (0.25, 0.26, 0.28)
                groups.setdefault(colour, []).extend(line)
        for colour in sorted(groups, key=max):
            self._draw_lines(np.array(groups[colour]), colour, GL.GL_LINES)

    def _draw_trail(self, actor: Actor) -> None:
        """The way of the pelvis on the ground; the part already played is brighter."""
        if actor.trail is None or self.stay_in_place:
            return
        matrix = self._turn(actor)
        path = (actor.trail - np.array([actor.centre_x, 0.0, 0.0])) @ matrix[:3, :3].T + matrix[:3, 3]
        path[:, 1] = actor.user_location[1] + 0.003
        self._draw_lines(path, [c * 0.5 for c in actor.colour], GL.GL_LINE_STRIP)
        if actor.frame > 0:
            self._draw_lines(path[: actor.frame + 1], actor.colour, GL.GL_LINE_STRIP)

    def _upload(self, actor: Actor) -> None:
        actor.gpu = []
        actor.gpu_stale = False
        if actor.character is None:
            return
        for mesh in actor.character.meshes:
            vao = GL.glGenVertexArrays(1)
            vbo = GL.glGenBuffers(1)
            ebo = GL.glGenBuffers(1)
            GL.glBindVertexArray(vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, mesh.positions.nbytes, None, GL.GL_DYNAMIC_DRAW)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 0, ctypes.c_void_p(0))
            indices = np.ascontiguousarray(mesh.indices, dtype=np.uint32)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, ebo)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL.GL_STATIC_DRAW)
            actor.gpu.append(_GpuMesh(vao, vbo, ebo, int(indices.size), len(mesh.positions)))
        GL.glBindVertexArray(0)

    @staticmethod
    def _skin(actor: Actor) -> list[np.ndarray]:
        matrices = global_matrices(actor.pos, actor.rot, actor.gscale)
        result = []
        for mesh in actor.character.meshes:
            bone_matrices = np.where(
                (mesh.bone_indices >= 0)[:, None, None], matrices[np.maximum(mesh.bone_indices, 0)], np.eye(4)
            ) @ mesh.inverse_bind
            bone_matrices = bone_matrices[:, :3, :].astype(np.float32)
            homogeneous = np.concatenate([mesh.positions, np.ones((len(mesh.positions), 1), dtype=np.float32)], axis=1)
            out = np.zeros((len(mesh.positions), 3), dtype=np.float32)
            for slot in range(4):
                weight = mesh.weights[:, slot]
                if not np.any(weight):
                    continue
                out += weight[:, None] * np.einsum("nij,nj->ni", bone_matrices[mesh.joints[:, slot]], homogeneous)
            result.append(out)
        return result

    def _model_matrix(self, actor: Actor) -> np.ndarray:
        # the character is first brought to stand on the origin, then turned and scaled, then put in its place
        shift = np.array([-actor.centre_x, 0.0, 0.0])
        if self.stay_in_place and actor.pos is not None and actor.pelvis_bone >= 0:
            travelled = actor.pos[actor.pelvis_bone] - actor.rest_pelvis
            shift = shift - np.array([travelled[0], 0.0, travelled[2]])
        to_origin = np.eye(4)
        to_origin[:3, 3] = shift
        return self._turn(actor) @ to_origin

    @staticmethod
    def _turn(actor: Actor) -> np.ndarray:
        turn = np.eye(4)
        turn[:3, :3] = qto_matrix(qfrom_euler(actor.user_rotation[[1, 0, 2]], "YXZ")) * (actor.scale * actor.user_scale)
        turn[:3, 3] = np.array([actor.offset_x, 0.0, 0.0]) + actor.user_location
        return turn

    def paintGL(self) -> None:
        if not self._ready:
            return
        for old in self._trash:
            GL.glDeleteVertexArrays(1, [old.vao])
            GL.glDeleteBuffers(2, [old.vbo, old.ebo])
        self._trash = []

        # the skinned meshes go to the graphics card once, then every view draws them
        meshed = [a for a in self.actors if self.show_mesh and a.character is not None and a.pos is not None and a.character.meshes]
        for actor in meshed:
            if actor.gpu_stale:
                self._upload(actor)
            for gpu, vertices in zip(actor.gpu, self._skin(actor)):
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, gpu.vbo)
                GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, vertices.nbytes, np.ascontiguousarray(vertices))

        ratio = self.devicePixelRatioF()
        width, height = max(int(self.width() * ratio), 1), max(int(self.height() * ratio), 1)
        GL.glViewport(0, 0, width, height)
        GL.glClearColor(0.10, 0.10, 0.11, 1.0)  # the gaps between panes
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_SCISSOR_TEST)
        for pane, rect in self._visible_panes():
            x, w = int(rect.left() * ratio), max(int(rect.width() * ratio), 1)
            h = max(int(rect.height() * ratio), 1)
            y = height - int((rect.top() + rect.height()) * ratio)
            GL.glViewport(x, y, w, h)
            GL.glScissor(x, y, w, h)
            GL.glClearColor(0.16, 0.17, 0.19, 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            view_projection, eye, target = self._camera(pane, w / h)
            self._draw_scene(view_projection, eye, target, meshed)
        GL.glDisable(GL.GL_SCISSOR_TEST)
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)

    def _draw_scene(self, view_projection, eye, target, meshed: list[Actor]) -> None:
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
        vp = np.ascontiguousarray(view_projection.T, dtype=np.float32)
        GL.glUseProgram(self._line_program)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._line_program, "view_projection"), 1, False, vp)
        if self.show_grid:
            self._draw_grid(target)
        if self.show_trail:
            for actor in self.actors:
                self._draw_trail(actor)

        GL.glUseProgram(self._mesh_program)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._mesh_program, "view_projection"), 1, False, vp)
        GL.glUniform3f(GL.glGetUniformLocation(self._mesh_program, "eye"), *[float(v) for v in eye])
        for actor in meshed:
            model = np.ascontiguousarray(self._model_matrix(actor).T, dtype=np.float32)
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._mesh_program, "model"), 1, False, model)
            GL.glUniform3f(GL.glGetUniformLocation(self._mesh_program, "colour"), *actor.mesh_colour)
            for gpu in actor.gpu:
                GL.glBindVertexArray(gpu.vao)
                GL.glDrawElements(GL.GL_TRIANGLES, gpu.index_count, GL.GL_UNSIGNED_INT, ctypes.c_void_p(0))

        # skeleton lines are drawn on top of the mesh, otherwise they would be hidden inside it
        GL.glDisable(GL.GL_DEPTH_TEST)
        GL.glUseProgram(self._line_program)
        for actor in self.actors:
            character = actor.character
            if character is None or actor.pos is None:
                continue
            if not self.show_bones and (self.show_mesh and character.meshes):
                continue
            parents = character.skeleton.parents
            children = np.nonzero(parents >= 0)[0]
            segments = np.empty((len(children) * 2, 3), dtype=np.float32)
            segments[0::2] = actor.pos[parents[children]]
            segments[1::2] = actor.pos[children]
            joints = np.ascontiguousarray(actor.pos, dtype=np.float32)
            data = np.concatenate([segments, joints])
            model = np.ascontiguousarray(self._model_matrix(actor).T, dtype=np.float32)
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._line_program, "model"), 1, False, model)
            GL.glUniform3f(GL.glGetUniformLocation(self._line_program, "colour"), *actor.colour)
            GL.glBindVertexArray(actor.line_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, actor.line_vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_DYNAMIC_DRAW)
            GL.glLineWidth(2.0)
            GL.glDrawArrays(GL.GL_LINES, 0, len(segments))
            GL.glDrawArrays(GL.GL_POINTS, len(segments), len(joints))

    # ------------------------------------------------------------- mouse
    def mousePressEvent(self, event) -> None:
        point = event.position().toPoint()
        self._last_mouse = point
        pane, _ = self._pane_at(point)
        self._drag_pane = pane

    def mouseMoveEvent(self, event) -> None:
        point = event.position().toPoint()
        delta = point - self._last_mouse
        self._last_mouse = point
        pane = self._drag_pane
        if pane is None:
            return
        if pane.ortho:
            # flat views: any drag pans (they do not turn), in the plane of the view
            if event.buttons() & (Qt.MouseButton.LeftButton | Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
                direction, up = (np.asarray(v, float) for v in VIEWS[pane.kind])
                right = np.cross(-direction, up)
                _, rect = next(((p, r) for p, r in self._visible_panes() if p is pane), (None, self.rect()))
                metres = 2.0 * pane.half_height / max(rect.height(), 1)
                pane.pan = pane.pan - right * delta.x() * metres + up * delta.y() * metres
        elif event.buttons() & Qt.MouseButton.LeftButton:
            self.yaw -= delta.x() * 0.4
            self.pitch = float(np.clip(self.pitch + delta.y() * 0.4, -85.0, 85.0))
        elif event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
            yaw = np.radians(self.yaw)
            right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
            speed = self.distance * 0.0012
            self.focus = self.focus - right * delta.x() * speed + np.array([0.0, 1.0, 0.0]) * delta.y() * speed
        self.update()
        if self.on_camera_changed:
            self.on_camera_changed()

    def wheelEvent(self, event) -> None:
        pane, _ = self._pane_at(event.position().toPoint())
        closer = event.angleDelta().y() > 0
        if pane is not None and pane.ortho:
            pane.half_height = float(np.clip(pane.half_height * (0.9 if closer else 1.1), 0.1, 60.0))
        else:
            self.distance = float(np.clip(self.distance * (0.9 if closer else 1.1), 0.3, 80.0))
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        if self.quad:
            # four views: a double click shows that view big; another one goes back to four
            if self.maximized is None:
                pane, _ = self._pane_at(event.position().toPoint())
                if pane is not None:
                    self.maximized = self.panes.index(pane)
            else:
                self.maximized = None
            self._place_labels()
            self.update()
            if self.on_camera_changed:
                self.on_camera_changed()
            return
        self.reset_camera()
