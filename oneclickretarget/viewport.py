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
from PySide6.QtCore import QPoint, Qt  # noqa: E402
from PySide6.QtGui import QSurfaceFormat  # noqa: E402
from PySide6.QtOpenGLWidgets import QOpenGLWidget  # noqa: E402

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


def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    matrix = np.eye(4)
    matrix[0, :3] = right
    matrix[1, :3] = up
    matrix[2, :3] = -forward
    matrix[:3, 3] = -matrix[:3, :3] @ eye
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


class Viewport(QOpenGLWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.actors = [Actor(colour=SOURCE_COLOUR, mesh_colour=SOURCE_MESH_COLOUR), Actor(colour=TARGET_COLOUR, mesh_colour=TARGET_MESH_COLOUR)]
        self.show_bones = True
        self.show_mesh = True
        self.stay_in_place = True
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
        actor.pos = actor.rot = actor.gscale = None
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

    def set_pose(self, slot: int, pos: np.ndarray, rot: np.ndarray, gscale: np.ndarray) -> None:
        actor = self.actors[slot]
        actor.pos, actor.rot, actor.gscale = pos, rot, gscale
        self.update()

    def reset_camera(self) -> None:
        self.yaw, self.pitch, self.distance = 0.0, 8.0, 3.3
        self.focus = np.array([0.0, 0.5, 0.0])
        self.update()

    def has_mesh(self, slot: int) -> bool:
        character = self.actors[slot].character
        return bool(character and character.meshes)

    # ------------------------------------------------------------ OpenGL

    def initializeGL(self) -> None:
        self._mesh_program = _compile(_MESH_VERTEX, _MESH_FRAGMENT)
        self._line_program = _compile(_LINE_VERTEX, _LINE_FRAGMENT)
        self._grid_vao, self._grid_vbo, self._grid_count = self._make_grid()
        for actor in self.actors:
            actor.line_vao = GL.glGenVertexArrays(1)
            actor.line_vbo = GL.glGenBuffers(1)
            GL.glBindVertexArray(actor.line_vao)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, actor.line_vbo)
            GL.glEnableVertexAttribArray(0)
            GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 0, ctypes.c_void_p(0))
            actor.gpu_stale = True
        GL.glBindVertexArray(0)
        self._ready = True

    def _make_grid(self) -> tuple[int, int, int]:
        lines = []
        extent, step = 3.0, 0.25
        for value in np.arange(-extent, extent + 1e-6, step):
            lines += [[value, 0.0, -extent], [value, 0.0, extent], [-extent, 0.0, value], [extent, 0.0, value]]
        data = np.array(lines, dtype=np.float32)
        vao = GL.glGenVertexArrays(1)
        vbo = GL.glGenBuffers(1)
        GL.glBindVertexArray(vao)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 0, ctypes.c_void_p(0))
        return vao, vbo, len(data)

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
        turn = np.eye(4)
        turn[:3, :3] = qto_matrix(qfrom_euler(actor.user_rotation[[1, 0, 2]], "YXZ")) * (actor.scale * actor.user_scale)
        turn[:3, 3] = np.array([actor.offset_x, 0.0, 0.0]) + actor.user_location
        return turn @ to_origin

    def paintGL(self) -> None:
        if not self._ready:
            return
        for old in self._trash:
            GL.glDeleteVertexArrays(1, [old.vao])
            GL.glDeleteBuffers(2, [old.vbo, old.ebo])
        self._trash = []

        ratio = self.devicePixelRatioF()
        width, height = max(int(self.width() * ratio), 1), max(int(self.height() * ratio), 1)
        GL.glViewport(0, 0, width, height)
        GL.glClearColor(0.16, 0.17, 0.19, 1.0)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)

        yaw, pitch = np.radians(self.yaw), np.radians(self.pitch)
        eye = self.focus + self.distance * np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
        view_projection = _perspective(35.0, width / height, 0.02, 200.0) @ _look_at(eye, self.focus)
        vp = np.ascontiguousarray(view_projection.T, dtype=np.float32)
        identity = np.eye(4, dtype=np.float32)

        GL.glUseProgram(self._line_program)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._line_program, "view_projection"), 1, False, vp)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._line_program, "model"), 1, False, identity)
        GL.glUniform3f(GL.glGetUniformLocation(self._line_program, "colour"), 0.27, 0.28, 0.3)
        GL.glBindVertexArray(self._grid_vao)
        GL.glDrawArrays(GL.GL_LINES, 0, self._grid_count)

        if self.show_mesh:
            GL.glUseProgram(self._mesh_program)
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._mesh_program, "view_projection"), 1, False, vp)
            GL.glUniform3f(GL.glGetUniformLocation(self._mesh_program, "eye"), *[float(v) for v in eye])
            for actor in self.actors:
                if actor.character is None or actor.pos is None or not actor.character.meshes:
                    continue
                if actor.gpu_stale:
                    self._upload(actor)
                model = np.ascontiguousarray(self._model_matrix(actor).T, dtype=np.float32)
                GL.glUniformMatrix4fv(GL.glGetUniformLocation(self._mesh_program, "model"), 1, False, model)
                GL.glUniform3f(GL.glGetUniformLocation(self._mesh_program, "colour"), *actor.mesh_colour)
                for gpu, vertices in zip(actor.gpu, self._skin(actor)):
                    GL.glBindVertexArray(gpu.vao)
                    GL.glBindBuffer(GL.GL_ARRAY_BUFFER, gpu.vbo)
                    GL.glBufferSubData(GL.GL_ARRAY_BUFFER, 0, vertices.nbytes, np.ascontiguousarray(vertices))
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
        GL.glBindVertexArray(0)
        GL.glUseProgram(0)

    # ------------------------------------------------------------- mouse

    def mousePressEvent(self, event) -> None:
        self._last_mouse = event.position().toPoint()

    def mouseMoveEvent(self, event) -> None:
        point = event.position().toPoint()
        delta = point - self._last_mouse
        self._last_mouse = point
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.yaw -= delta.x() * 0.4
            self.pitch = float(np.clip(self.pitch + delta.y() * 0.4, -85.0, 85.0))
        elif event.buttons() & (Qt.MouseButton.RightButton | Qt.MouseButton.MiddleButton):
            yaw = np.radians(self.yaw)
            right = np.array([np.cos(yaw), 0.0, -np.sin(yaw)])
            speed = self.distance * 0.0012
            self.focus = self.focus - right * delta.x() * speed + np.array([0.0, 1.0, 0.0]) * delta.y() * speed
        self.update()

    def wheelEvent(self, event) -> None:
        self.distance = float(np.clip(self.distance * (0.9 if event.angleDelta().y() > 0 else 1.1), 0.3, 60.0))
        self.update()

    def mouseDoubleClickEvent(self, _event) -> None:
        self.reset_camera()
