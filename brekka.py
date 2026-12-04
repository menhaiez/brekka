# -*- coding: utf-8 -*-
"""
Draft Fix — подготовка моделей барельефа к 3-осевой фрезеровке.

Два инструмента:

1. Heightfield-пересборка (главный режим)
   Модель сэмплируется сверху в высотную карту, наклон которой ограничен
   заданным углом. Гарантирует отсутствие крутых стенок и поднутрений.
   Низ можно удлинить "юбкой" для последующего скульпта.

2. Анализ для скульпта
   Раскраска модели прямо в Sculpt Mode:
   - красный   — круче заданного угла / поднутрение;
   - оранжевый — V-фреза не проходит по углу конуса;
   - тёмно-оранжевый — сверху перекрыто: фреза не опустится;
   - маджента — щель уже диаметра фрезы: она туда не пролезет;
   - синий     — жертвенная юбка.

Установка: Edit > Preferences > Add-ons > Install from Disk... > этот файл.
Панель: 3D Viewport > N > вкладка "Draft".
"""

bl_info = {
    "name": "Brekka 1.4.06",
    "author": "Yuger Team",
    "version": (1, 4, 6),
    "blender": (4, 2, 0),
    "location": "View3D > Sidebar > Brekka",
    "description": "Brekka 1.4.06 — heightfield-фаска и анализ для 3-осевой фрезеровки",
    "category": "Mesh",
}

import math
import os
import tempfile
import time

import bmesh
import bpy
import numpy as np
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    StringProperty,
)
from bpy.types import Menu, Operator, Panel
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

# Область пересборки: длина диагонали, к которой приводятся радиусы (сетка ~0.1 мм).
REFERENCE_DIAG = 90.0


# ===========================================================================
#  1. Heightfield-пересборка
# ===========================================================================

def _find_back_plane(bm, total_area, scale):
    """Найти плоскую спину модели независимо от ориентации.

    Возвращает (rotation, normal, area) или None.
    *rotation* переводит нормаль спины в -Z: спина оказывается снизу.
    """
    bins = {}
    for f in bm.faces:
        n = f.normal
        if n.length_squared < 0.25:
            continue
        key = (round(n.x * 8.0), round(n.y * 8.0), round(n.z * 8.0))
        bins[key] = bins.get(key, 0.0) + f.calc_area()
    if not bins:
        return None

    need = 0.02 * total_area
    tol = max(1e-4, 0.15 * scale)

    for key, barea in sorted(bins.items(), key=lambda kv: -kv[1])[:4]:
        if barea < need:
            continue
        kn = Vector((key[0] / 8.0, key[1] / 8.0, key[2] / 8.0))
        if kn.length_squared < 1e-8:
            continue
        kn.normalize()

        acc = Vector((0.0, 0.0, 0.0))
        aacc = 0.0
        for f in bm.faces:
            if f.normal.dot(kn) > 0.985:
                a = f.calc_area()
                acc += f.normal * a
                aacc += a
        if aacc < need:
            continue
        n = acc.normalized()

        # спина — крайняя сторона: почти все вершины лежат по одну сторону
        for sign in (1.0, -1.0):
            nn = n * sign
            dmax = max(v.co.dot(nn) for v in bm.verts)
            area = 0.0
            for f in bm.faces:
                if f.normal.dot(nn) > 0.99 and \
                        all(abs(v.co.dot(nn) - dmax) <= tol for v in f.verts):
                    area += f.calc_area()
            if area >= need:
                q = nn.to_track_quat('-Z', 'Y')
                return q.inverted().to_matrix(), nn, area
    return None


def _sample_heightfield(bm, res, zmin, zmax, x0g, x1g, y0g, y1g):
    """Лучи сверху вниз: высота поверхности на регулярной сетке."""
    nx = int((x1g - x0g) / res) + 5
    ny = int((y1g - y0g) / res) + 5
    if nx * ny > 25_000_000:
        raise RuntimeError(
            "Слишком мелкий шаг сетки: %d x %d ячеек. Увеличьте шаг." % (nx, ny)
        )
    x0 = x0g - 2.0 * res
    y0 = y0g - 2.0 * res
    xs = x0 + np.arange(nx) * res
    ys = y0 + np.arange(ny) * res

    bvh = BVHTree.FromBMesh(bm)
    field = np.zeros((nx, ny), np.float32)
    down = Vector((0.0, 0.0, -1.0))
    for i in range(nx):
        for j in range(ny):
            hit = bvh.ray_cast(Vector((xs[i], ys[j], zmax + 5.0)), down)
            if hit[0] is not None:
                h = hit[0].z - zmin
                if h > 1e-5:
                    field[i, j] = h
    return field, xs, ys, nx, ny


def _limit_slope(field, res, draft_deg, max_iter=30):
    """Ограничить наклон: u = min_q [f(q) + |p-q| / tan(draft)]."""
    c = 1.0 / math.tan(math.radians(draft_deg))
    u = field.copy()
    w1 = c * res
    w2 = w1 * math.sqrt(2.0)
    steps = [(-1, 0, w1), (1, 0, w1), (0, -1, w1), (0, 1, w1),
             (-1, -1, w2), (-1, 1, w2), (1, -1, w2), (1, 1, w2)]
    nx, ny = field.shape
    for _ in range(max_iter):
        padded = np.pad(u, 1, constant_values=0)
        cand = u.copy()
        for di, dj, w in steps:
            cand = np.minimum(
                cand, padded[1 + di:1 + di + nx, 1 + dj:1 + dj + ny] + w
            )
        done = np.abs(cand - u).max() < 1e-4
        u = cand
        if done:
            break
    return u


def _build_field_mesh(field, u, xs, ys, nx, ny, zmin):
    """Сетка по высотной карте: лицевая поверхность + плоская спина."""
    inside = field > 0
    padded = np.pad(inside, 1, constant_values=False)
    active = np.zeros_like(inside)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            active |= padded[1 + di:1 + di + nx, 1 + dj:1 + dj + ny]

    cells = inside[:-1, :-1] | inside[1:, :-1] | inside[:-1, 1:] | inside[1:, 1:]
    ci, cj = np.nonzero(cells)
    if len(ci) == 0:
        raise RuntimeError("Не удалось построить высотную карту (пустая проекция)")

    front_index = -np.ones((nx, ny), np.int64)
    ii, jj = np.nonzero(active)
    n_front = len(ii)
    front_index[ii, jj] = np.arange(n_front)

    back_index = -np.ones((nx, ny), np.int64)
    bi, bj = np.nonzero(inside)
    n_back = len(bi)
    back_index[bi, bj] = np.arange(n_back)

    verts = np.empty((n_front + n_back, 3))
    verts[:n_front, 0] = xs[ii]
    verts[:n_front, 1] = ys[jj]
    verts[:n_front, 2] = zmin + u[ii, jj]
    verts[n_front:, 0] = xs[bi]
    verts[n_front:, 1] = ys[bj]
    verts[n_front:, 2] = zmin

    faces = []
    for a, b in zip(ci, cj):
        corners = ((a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1))
        flags = [1 if inside[i, j] else 0 for (i, j) in corners]
        fv = [front_index[i, j] for (i, j) in corners]
        bv = [n_front + back_index[i, j] if inside[i, j] else front_index[i, j]
              for (i, j) in corners]

        # Если внутри только один угол, режем диагональю через него: иначе
        # автотриангуляция создаёт плоский треугольник, дублирующий спину.
        if sum(flags) == 1:
            k = flags.index(1)
            order = [(k + n) % 4 for n in range(4)]
        else:
            order = [0, 1, 2, 3]
        o0, o1, o2, o3 = order
        faces.append((fv[o0], fv[o1], fv[o2]))
        faces.append((fv[o0], fv[o2], fv[o3]))
        faces.append((bv[o0], bv[o2], bv[o1]))
        faces.append((bv[o0], bv[o3], bv[o2]))

    return verts, faces, active


def _smooth_border(mesh, active, inside, xs, ys, zmin,
                   iterations, radius, strength):
    """Сгладить полосу у кромки, чтобы скрыть ступеньки сетки.

    Рим (z == zmin) закреплён: спина остаётся плоской.
    """
    if iterations <= 0 or radius <= 0:
        return
    border = np.nonzero(active & ~inside)
    if not len(border[0]):
        return
    bxy = np.column_stack((xs[border[0]], ys[border[1]]))
    kd = KDTree(len(bxy))
    for k in range(len(bxy)):
        kd.insert(Vector((bxy[k, 0], bxy[k, 1], 0.0)), k)
    kd.balance()

    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.verts.ensure_lookup_table()
    selected = []
    for v in bm.verts:
        if v.co.z <= zmin + 1e-4:
            continue
        _, _, dist = kd.find(Vector((v.co.x, v.co.y, 0.0)))
        if dist <= radius:
            selected.append(v)

    for _ in range(int(iterations)):
        moved = {}
        for v in selected:
            if not v.link_edges:
                continue
            avg = Vector((0.0, 0.0, 0.0))
            for e in v.link_edges:
                avg += e.other_vert(v).co
            moved[v] = v.co.lerp(avg / len(v.link_edges), strength)
        for v, co in moved.items():
            v.co = co

    bm.normal_update()
    bm.to_mesh(mesh)
    bm.free()
    mesh.update()


# ===========================================================================
#  Юбка: создание и восстановление после ремеша
# ===========================================================================

SKIRT_GROUP = "draft_skirt"     # группа вершин с тем же именем
SKIRT_EXT = "hf_base_extend"    # сколько опущено дно


def _grow_skirt(obj, depth):
    """Наростить юбку: опустить спинку модели на *depth* вниз.

    Отдельный шаг после пересборки (и после ремеша). Спинка = плоские
    нижние грани на минимальной отметке. Возвращает (сколько опущено, z_спины).
    """
    me = obj.data
    if not depth or depth <= 0 or len(me.vertices) == 0:
        return None
    if not len(me.polygons):
        return None

    mode = obj.mode
    if mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    try:
        coords = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", coords)
        zs = coords.reshape(-1, 3)[:, 2]
        zmin = float(zs.min())
        zmax = float(zs.max())
        # «разбежка»: допуск на неровное дно (1% высоты, не меньше 0.02 мм)
        tol = max(0.05, 0.02 * (zmax - zmin))

        bm = bmesh.new()
        bm.from_mesh(me)
        bm.faces.ensure_lookup_table()

        def _low(f):
            return all(v.co.z <= zmin + tol for v in f.verts)

        caps = [f for f in bm.faces if f.normal.z < -0.5 and _low(f)]
        if not caps:
            # дно могли «поправить»/вывернуть — берём низ по любой нормали
            caps = [f for f in bm.faces if _low(f) and f.normal.z < 0.5]
        if not caps:
            caps = [f for f in bm.faces if _low(f)]
        if not caps:
            bm.free()
            return None
        result = bmesh.ops.extrude_face_region(bm, geom=caps)
        new_verts = [g for g in result.get("geom", [])
                     if isinstance(g, bmesh.types.BMVert)]
        bmesh.ops.translate(bm, vec=Vector((0.0, 0.0, -float(depth))),
                            verts=new_verts)
        bmesh.ops.delete(bm, geom=caps, context='FACES')
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(me)
        bm.free()
        me.update()
    finally:
        if mode != 'OBJECT':
            bpy.ops.object.mode_set(mode=mode)

    # вершины новой спинки: всё, что на глубине ниже прежнего дна
    coords = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", coords)
    z = coords.reshape(-1, 3)[:, 2]
    idx = np.nonzero(z < zmin - 1e-4)[0]

    old_group = obj.vertex_groups.get(SKIRT_GROUP)
    if old_group is not None:
        obj.vertex_groups.remove(old_group)
    group = obj.vertex_groups.new(name=SKIRT_GROUP)
    if len(idx):
        group.add([int(i) for i in idx], 1.0, 'REPLACE')

    obj[SKIRT_EXT] = float(depth)
    return len(idx), zmin


def _skirt_band_verts(obj, depth):
    """Вершины в полосе юбки: от низа модели до низа + depth."""
    me = obj.data
    n = len(me.vertices)
    if n == 0:
        return np.zeros(0, np.int64), 0.0
    coords = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", coords)
    z = coords.reshape(-1, 3)[:, 2]
    zmin = float(z.min())
    return np.nonzero(z < zmin + float(depth))[0], zmin


def _mesh_stats(mesh, axis=None):
    """Максимальный наклон, площадь крутых граней, неманифолдные рёбра.

    *axis* — нормаль лицевой стороны в мировых координатах (None => Z).
    """
    if axis is None:
        axis = Vector((0.0, 0.0, 1.0))
    axis = axis.normalized()
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bm.faces.ensure_lookup_table()
    betas = []
    areas = []
    for f in bm.faces:
        areas.append(f.calc_area())
        cos = abs(f.normal.dot(axis))
        betas.append(math.degrees(math.acos(min(1.0, cos))))
    nonmanifold = sum(1 for e in bm.edges if len(e.link_faces) != 2)
    bm.free()
    areas = np.asarray(areas)
    betas = np.asarray(betas)
    return {
        'triangles': len(areas),
        'total_area': float(areas.sum()),
        'max_beta': float(betas.max()) if len(betas) else 0.0,
        'steep_area': float(areas[betas > 89.5].sum()),
        'nonmanifold': nonmanifold,
    }


def heightfield_draft(obj, wall_angle_deg=91.5, resolution=0.10,
                      keep_original=True, margin_deg=0.7, smooth_iters=20,
                      smooth_radius=0.8, smooth_strength=0.5):
    """Пересобрать рельеф как heightfield с ограниченным наклоном.

    Возвращает (object, stats). Ориентация объекта значения не имеет:
    плоскость спины находится автоматически, после обработки модель
    возвращается в исходную ориентацию.
    """
    if obj.type != 'MESH':
        raise RuntimeError("Объект не является мешем")
    me = obj.data
    if len(me.vertices) == 0 or len(me.polygons) == 0:
        raise RuntimeError("Меш пустой")

    draft_deg = max(0.1, wall_angle_deg - 90.0 + margin_deg)
    res = max(0.01, float(resolution))

    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    coords = [v.co for v in bm.verts]
    lo = Vector((min(c.x for c in coords), min(c.y for c in coords),
                 min(c.z for c in coords)))
    hi = Vector((max(c.x for c in coords), max(c.y for c in coords),
                 max(c.z for c in coords)))
    diag = (hi - lo).length
    total_area = sum(f.calc_area() for f in bm.faces)
    scale = diag / REFERENCE_DIAG

    found = _find_back_plane(bm, total_area, scale)
    if found is None:
        bm.free()
        raise RuntimeError(
            "Не найден большой плоский участок (спинка). Нужна модель с "
            "более-менее плоской спиной (допускается волна до ~0.15)."
        )
    rotation = found[0]
    for v in bm.verts:
        v.co = rotation @ v.co
    bm.normal_update()

    coords = [v.co for v in bm.verts]
    zmin = min(c.z for c in coords)
    zmax = max(c.z for c in coords)
    x0g = min(c.x for c in coords)
    x1g = max(c.x for c in coords)
    y0g = min(c.y for c in coords)
    y1g = max(c.y for c in coords)

    field, xs, ys, nx, ny = _sample_heightfield(bm, res, zmin, zmax, x0g, x1g, y0g, y1g)
    bm.free()

    u = _limit_slope(field, res, draft_deg)
    verts, faces, active = _build_field_mesh(field, u, xs, ys, nx, ny, zmin)

    mesh = bpy.data.meshes.new("heightfield")
    mesh.from_pydata(verts.tolist(), [], faces)
    mesh.validate()
    mesh.update()

    if smooth_iters > 0 and smooth_radius > 0:
        _smooth_border(mesh, active, field > 0, xs, ys, zmin,
                       smooth_iters, smooth_radius * res / 0.12,
                       smooth_strength)

    # ось переда в исходной ориентации (нормаль спины, развёрнутая на перед)
    front_axis = rotation.transposed() @ Vector((0.0, 0.0, 1.0))
    stats = _mesh_stats(mesh, front_axis)

    # обратно в исходную ориентацию
    back = rotation.transposed()
    for v in mesh.vertices:
        v.co = back @ v.co
    mesh.update()

    stats.update({'resolution': res, 'draft_deg': draft_deg})

    if keep_original:
        new_obj = bpy.data.objects.new(obj.name + "_HF", mesh)
        new_obj.matrix_world = obj.matrix_world.copy()
        collection = obj.users_collection[0] if obj.users_collection else \
            bpy.context.scene.collection
        collection.objects.link(new_obj)
        return new_obj, stats

    old = obj.data
    obj.data = mesh
    if old.users == 0:
        bpy.data.meshes.remove(old)
    return obj, stats


# ===========================================================================
#  2. Анализ для скульпта
# ===========================================================================

COL_OK = (0.55, 0.60, 0.55, 1.0)
COL_RED = (0.90, 0.02, 0.02, 1.0)
COL_ORANGE = (1.00, 0.55, 0.00, 1.0)      # V: не проходит по углу
COL_DARK_ORANGE = (0.80, 0.28, 0.00, 1.0)  # сверху перекрыто
COL_MAGENTA = (0.85, 0.00, 0.75, 1.0)      # фреза не пролезает
COL_SKIRT = (0.22, 0.30, 0.42, 1.0)
ANALYSIS_ATTR = "draft_analysis"

# для сравнения цветов из массива (float32) без ошибок округления
_PALETTE = np.array([COL_OK, COL_DARK_ORANGE, COL_ORANGE, COL_RED,
                     COL_MAGENTA, COL_SKIRT], np.float32)

# 8 горизонтальных направлений для проверки ширины щели
_DIRS8 = ((1.0, 0.0), (0.7071, 0.7071), (0.0, 1.0), (-0.7071, 0.7071),
          (-1.0, 0.0), (-0.7071, -0.7071), (0.0, -1.0), (0.7071, -0.7071))
_DIRS4 = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0))

# (значение, иконка, название) — кнопки выбора фрезы
CUTTERS = (
    ('BALL', 'SPHERE', 'draft.cutter_ball'),
    ('FLAT', 'MESH_CYLINDER', 'draft.cutter_flat'),
    ('TAPER', 'CONE', 'draft.cutter_taper'),
)

_analysis_state = {}
_analysis_visible = False
_zoom_cursor = 0
def _scene_settings():
    scene = getattr(bpy.context, "scene", None)
    if scene is None or not hasattr(scene, "draft_fix"):
        return None
    return scene.draft_fix


def _view_is_vertex():
    """Виден ли сейчас Attribute-цвет в 3D-окне."""
    screen = getattr(bpy.context, "screen", None)
    if not screen:
        return True
    for area in screen.areas:
        if area.type != 'VIEW_3D':
            continue
        for space in area.spaces:
            if space.type == 'VIEW_3D' and space.shading.color_type != 'VERTEX':
                return False
    return True


def _stop_analysis_tick():
    if bpy.app.timers.is_registered(_analysis_tick):
        bpy.app.timers.unregister(_analysis_tick)


def _set_view_color(mode):
    screen = getattr(bpy.context, "screen", None)
    if not screen:
        return
    for area in screen.areas:
        if area.type != 'VIEW_3D':
            continue
        for space in area.spaces:
            if space.type == 'VIEW_3D':
                try:
                    space.shading.color_type = mode
                except Exception:
                    pass


def _clear_other_analysis(active_obj):
    """Убрать раскраску у всех мешей, кроме активного."""
    for obj in bpy.data.objects:
        if obj.type != 'MESH' or obj is active_obj or obj.data is active_obj.data:
            continue
        attr = obj.data.color_attributes.get(ANALYSIS_ATTR)
        if attr is not None:
            try:
                obj.data.color_attributes.remove(attr)
            except Exception:
                pass


def _slot_width(center, bvh, radius, dirs=_DIRS8):
    """Ширина щели: расстояния до стенок в противоположных направлениях."""
    reach = 2.0 * radius
    o = center + Vector((0.0, 0.0, max(1e-3, radius * 0.35)))
    dist = []
    for dx, dy in dirs:
        hit = bvh.ray_cast(o, Vector((dx, dy, 0.0)), reach)
        dist.append(hit[3] if hit[0] is not None else 1.0e9)
    half = len(dirs) // 2
    return min(dist[i] + dist[i + half] for i in range(half))


def _obb_world(ob):
    bb = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    xs = [p.x for p in bb]
    ys = [p.y for p in bb]
    zs = [p.z for p in bb]
    return min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)


def _backing_mask(ob, dg, res, offset):
    """Силуэт меша лучами сверху; True — над клеткой есть геометрия."""
    x0, x1, y0, y1, z0, z1 = _obb_world(ob)
    margin = offset + 4.0 * res
    gx0 = x0 - margin
    gy0 = y0 - margin
    w = int(math.ceil((x1 - x0 + 2 * margin) / res)) + 1
    h = int(math.ceil((y1 - y0 + 2 * margin) / res)) + 1
    bvh = BVHTree.FromObject(ob, dg)
    inv = ob.matrix_world.inverted()
    down = Vector((0.0, 0.0, -1.0))
    d_local = (inv.to_3x3() @ down).normalized()
    top = z1 + 10.0
    mask = np.zeros((h, w), bool)
    for iy in range(h):
        y = gy0 + (iy + 0.5) * res
        for ix in range(w):
            x = gx0 + (ix + 0.5) * res
            o = inv @ Vector((x, y, top))
            if bvh.ray_cast(o, d_local, 2000.0)[0] is not None:
                mask[iy, ix] = True
    return mask, gx0, gy0, z0


def _dt1d(f):
    n = len(f)
    d = np.empty(n, np.float64)
    v = np.zeros(n, np.int32)
    z = np.empty(n + 1, np.float64)
    k = 0
    v[0] = 0
    z[0] = -1e20
    z[1] = 1e20
    for q in range(1, n):
        fq = f[q]
        while True:
            p = v[k]
            s = ((fq + q * q) - (f[p] + p * p)) / (2.0 * q - 2.0 * p)
            if s <= z[k] and k > 0:
                k -= 1
                continue
            break
        k += 1
        v[k] = q
        z[k] = s
        z[k + 1] = 1e20
    k = 0
    for q in range(n):
        while z[k + 1] < q:
            k += 1
        d[q] = (q - v[k]) ** 2 + f[v[k]]
    return d


def _dt2d(mask):
    f = np.where(mask, 0.0, 1e9)
    h, w = f.shape
    for i in range(h):
        f[i] = _dt1d(f[i])
    for j in range(w):
        f[:, j] = _dt1d(f[:, j])
    return f


def _backing_loops(inside):
    """Обход границы маски по клеткам (crack following)."""
    h, w = inside.shape
    edges = set()
    for i in range(h):
        for j in range(w):
            if not inside[i, j]:
                continue
            if i == 0 or not inside[i - 1, j]:
                edges.add(((i, j), (i, j + 1)))
            if i == h - 1 or not inside[i + 1, j]:
                edges.add(((i + 1, j), (i + 1, j + 1)))
            if j == 0 or not inside[i, j - 1]:
                edges.add(((i, j), (i + 1, j)))
            if j == w - 1 or not inside[i, j + 1]:
                edges.add(((i, j + 1), (i + 1, j + 1)))
    adj = {}
    for a, b in edges:
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    dirs = ((0, 1), (1, 0), (0, -1), (-1, 0))
    used = set()
    loops = []
    for a, b in edges:
        if (a, b) in used:
            continue
        loop = [a, b]
        used.add((a, b))
        used.add((b, a))
        prev, cur = a, b
        while True:
            dy = cur[0] - prev[0]
            dx = cur[1] - prev[1]
            if dy == 0 and dx == 1:
                d = 0
            elif dy == 1 and dx == 0:
                d = 1
            elif dy == 0 and dx == -1:
                d = 2
            else:
                d = 3
            nxt = None
            for od in ((d + 1) % 4, d, (d + 3) % 4, (d + 2) % 4):
                c = (cur[0] + dirs[od][0], cur[1] + dirs[od][1])
                if c in adj.get(cur, ()) and (cur, c) not in used:
                    nxt = c
                    break
            if nxt is None:
                break
            used.add((cur, nxt))
            used.add((nxt, cur))
            loop.append(nxt)
            prev, cur = cur, nxt
            if cur == a:
                break
        if len(loop) > 4:
            if loop[-1] == loop[0]:
                loop = loop[:-1]
            loops.append(loop)
    return loops


def _resample_loop(pts, n):
    pts = np.asarray(pts, dtype=np.float64)
    pts = np.vstack([pts, pts[0]])
    d = np.sqrt(((pts[1:] - pts[:-1]) ** 2).sum(axis=1))
    cum = np.concatenate([[0.0], np.cumsum(d)])
    total = cum[-1]
    if total <= 0.0:
        return pts[:-1]
    t = np.linspace(0.0, total, n, endpoint=False)
    out = np.empty((n, 2), np.float64)
    for k, ti in enumerate(t):
        i = np.searchsorted(cum, ti, side="right") - 1
        i = min(max(i, 0), len(d) - 1)
        seg = d[i] if d[i] > 1e-9 else 1.0
        f = (ti - cum[i]) / seg
        out[k] = pts[i] + (pts[i + 1] - pts[i]) * f
    # убрать случайные дубликаты (в т.ч. замыкающую точку)
    if len(out) > 1:
        d = np.linalg.norm(np.diff(out, axis=0, append=out[:1]), axis=1)
        out = out[d > 1e-6]
    return out


def _smooth_loop(pts, passes=2):
    out = pts.copy()
    for _ in range(passes):
        out = (np.roll(out, 1, axis=0) + out * 2.0 +
               np.roll(out, -1, axis=0)) / 4.0
    return out


def _short_color(center, normal, bvh, radius, kind, v_angle, min_nz, zmin,
                 skirt_z, min_radius, dirs=_DIRS8, check_draft=True,
                 check_tool=True, taper_angle=4.88):
    """Цвет грани: красный (уклон), оранжевый (фреза по углу), маджента
    (не пролезет), юбка. Остальное — норма."""
    nz = normal.z
    if center.z < skirt_z - 1e-4:
        return COL_SKIRT
    if nz < -0.5 and center.z < zmin + 1e-3:
        return COL_OK
    if check_draft and nz < min_nz:
        return COL_RED
    if radius <= 0.0 or not check_tool:
        return COL_OK
    if kind == 'V':
        half = math.radians(max(1.0, v_angle) * 0.5)
        nh = math.hypot(normal.x, normal.y)
        phi = math.atan2(abs(nz), nh) if nh > 1e-6 else math.pi * 0.5
        if phi < half - 1e-4:
            return COL_ORANGE
    elif kind == 'TAPER':
        # конус не пройдёт стенку круче своего уклона
        if nz < math.sin(math.radians(max(0.1, taper_angle))) - 1e-4:
            return COL_ORANGE
    if nz > 0.85 and min_radius > 0.0:
        if _slot_width(center, bvh, min_radius, dirs) < 2.0 * min_radius - 1e-9:
            return COL_MAGENTA
    return COL_OK


def _read_geometry(me):
    n = len(me.polygons)
    centers = np.empty(n * 3, np.float32)
    me.polygons.foreach_get("center", centers)
    normals = np.empty(n * 3, np.float32)
    me.polygons.foreach_get("normal", normals)
    loop_totals = np.empty(n, np.int32)
    me.polygons.foreach_get("loop_total", loop_totals)
    loop_verts = np.empty(len(me.loops), np.int32)
    me.loops.foreach_get("vertex_index", loop_verts)
    verts = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", verts)
    return {
        'centers': centers.reshape(n, 3),
        'normals': normals.reshape(n, 3),
        'loop_totals': loop_totals,
        'loop_verts': loop_verts,
        'verts': verts.reshape(-1, 3),
    }


def _analysis_full(obj, radius, min_nz, context, kind='BALL', v_angle=60.0,
                   min_radius=0.25, check_draft=True, check_tool=True,
                   taper_angle=4.88):
    """Полный расчёт: (красные, оранжевые, тёмно-оранжевые, всего, маджента)."""
    me = obj.data
    n = len(me.polygons)
    if n > ANALYSIS_MAX_FACES:
        raise RuntimeError(
            "Слишком тяжёлая модель: %d граней (лимит %d). Упростите до ~1 млн."
            % (n, ANALYSIS_MAX_FACES))
    geo = _read_geometry(me)
    zmin = float(geo['verts'][:, 2].min())
    ext = float(obj.get(SKIRT_EXT, 0.0) or 0.0)
    skirt_z = (zmin + ext) if ext > 0.0 else zmin

    bvh = BVHTree.FromObject(obj, context.evaluated_depsgraph_get())
    colors = np.empty((n, 4), np.float32)
    colors[:] = COL_OK
    red = 0
    angle = 0
    phys = 0
    tight = 0
    wm = getattr(bpy.context, "window_manager", None)
    try:
        if wm is not None:
            wm.progress_begin(0, n)
    except Exception:
        wm = None
    try:
        for i in range(n):
            color = _short_color(Vector(geo['centers'][i]),
                                 Vector(geo['normals'][i]), bvh, radius, kind,
                                 v_angle, min_nz, zmin, skirt_z, min_radius,
                                 _DIRS8, check_draft, check_tool, taper_angle)
            colors[i] = color
            if color is COL_RED:
                red += 1
            elif color is COL_ORANGE:
                angle += 1
            elif color is COL_DARK_ORANGE:
                phys += 1
            elif color is COL_MAGENTA:
                tight += 1
            if wm is not None and i % 50000 == 0:
                try:
                    wm.progress_update(i)
                except Exception:
                    wm = None
    finally:
        if wm is not None:
            try:
                wm.progress_end()
            except Exception:
                pass

    attr = me.color_attributes.get(ANALYSIS_ATTR)
    if attr is None or attr.domain != 'CORNER':
        if attr is not None:
            try:
                me.color_attributes.remove(attr)
            except Exception:
                pass
        # CORNER: у каждой грани свой плоский цвет — границы меток резкие
        attr = me.color_attributes.new(name=ANALYSIS_ATTR, type='BYTE_COLOR',
                                       domain='CORNER')
    loop_colors = np.repeat(colors, geo['loop_totals'], axis=0)
    attr.data.foreach_set("color", loop_colors.ravel())
    try:
        me.color_attributes.active_color = attr
    except Exception:
        pass
    me.update()
    _set_view_color('VERTEX')

    global _analysis_visible, _zoom_cursor
    _analysis_visible = True
    _zoom_cursor = 0

    # все грани каждой вершины (CSR): нужно, чтобы перекрашивать все
    # соседние грани, а не только одну
    counts = np.bincount(geo['loop_verts'], minlength=len(geo['verts']))
    vert_offsets = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    face_of_loop = np.repeat(np.arange(n, dtype=np.int64), geo['loop_totals'])
    vert_faces = face_of_loop[np.argsort(geo['loop_verts'], kind='stable')]

    _analysis_state.clear()
    _analysis_state.update({
        'obj': obj.name,
        'verts': geo['verts'],
        'v_offsets': vert_offsets,
        'v_faces': vert_faces,
        'face_colors': colors,
        'attr': attr,
        'radius': radius,
        'kind': kind,
        'min_nz': min_nz,
        'min_radius': min_radius,
        'check_draft': bool(check_draft),
        'check_tool': bool(check_tool),
        'taper_angle': float(taper_angle),
        'taper_nz': math.sin(math.radians(max(0.1, taper_angle))),
        'zmin': zmin,
        'skirt_z': skirt_z,
        # кэш буфера и отметки изменений для дешёвого тика
        'scratch': np.empty(len(geo['verts']) * 3, np.float32),
        'diff': np.empty(len(geo['verts']) * 3, bool),
        'changed': np.zeros(len(geo['verts']), bool),
        'n_verts': len(geo['verts']),
        'loop_total': geo['loop_totals'],
        'loop_verts': geo['loop_verts'],
    })
    return red, angle, phys, n, tight


def _mesh_face_normals(me):
    n = len(me.polygons)
    nor = np.empty(n * 3, np.float32)
    me.polygons.foreach_get("normal", nor)
    return nor.reshape(-1, 3)


def _mesh_face_areas(me):
    n = len(me.polygons)
    area = np.empty(n, np.float32)
    me.polygons.foreach_get("area", area)
    return area


def _laplacian_smooth(me, indices, factor, clamp=0.3):
    """Сглаживание Лапласа с ограничением шага.

    Шаг вершины не больше `clamp` от её самого короткого ребра — иначе на
    плотной сетке тонкие грани вытягиваются в иглы и выворачиваются
    (в Solid они чёрные). Возвращает число сдвинутых вершин.
    """
    nv = len(me.vertices)
    if not nv or not len(indices):
        return 0
    co = np.empty(nv * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)

    ne = len(me.edges)
    if not ne:
        return 0
    ev = np.empty(ne * 2, np.int32)
    me.edges.foreach_get("vertices", ev)
    ev = ev.reshape(-1, 2)

    deg = np.zeros(nv, np.float32)
    acc = np.zeros((nv, 3), np.float64)
    np.add.at(deg, ev[:, 0], 1.0)
    np.add.at(deg, ev[:, 1], 1.0)
    np.add.at(acc, ev[:, 0], co[ev[:, 1]])
    np.add.at(acc, ev[:, 1], co[ev[:, 0]])

    idx = np.asarray(indices, np.int64)
    idx = idx[(idx >= 0) & (idx < nv)]
    if not len(idx):
        return 0
    d = deg[idx]
    avg = np.zeros((len(idx), 3), np.float64)
    nz = d > 0
    avg[nz] = acc[idx[nz]] / d[nz][:, None]
    avg[~nz] = co[idx[~nz]]

    delta = (avg - co[idx]) * factor
    # ограничение шага по короткому ребру
    elen = np.linalg.norm(co[ev[:, 0]] - co[ev[:, 1]], axis=1)
    short = np.full(nv, np.inf, np.float32)
    np.minimum.at(short, ev[:, 0], elen)
    np.minimum.at(short, ev[:, 1], elen)
    lim = short[idx] * clamp
    dl = np.linalg.norm(delta, axis=1)
    scale = np.minimum(1.0, lim / np.maximum(dl, 1e-9))
    co[idx] += (delta * scale[:, None]).astype(np.float32)
    me.vertices.foreach_set("co", co.ravel())
    me.update()
    return int(len(idx))


AUTO_MAX_FACES = 2_500_000      # выше — живой пересчёт не включаем
PHYS_LIVE_MAX = 40000           # сколько помеченных граней пересчитывать на мазке
MARK_RECHECK_MAX = 1500         # ... но не больше этого за один тик (лучи дорогие)
ANALYSIS_MAX_FACES = 3_000_000  # выше — полный анализ слишком долгий


def _near_marked(me, marked_idx, moved_coords, pad):
    """Индексы помеченных граней в кубе вокруг изменённых вершин."""
    lo = moved_coords.min(axis=0) - pad
    hi = moved_coords.max(axis=0) + pad
    polys = me.polygons
    out = []
    for i in marked_idx.tolist():
        c = polys[i].center
        if lo[0] <= c.x <= hi[0] and lo[1] <= c.y <= hi[1] and \
                lo[2] <= c.z <= hi[2]:
            out.append(i)
    return out


SHORT_LIVE_MAX = 5000           # мелкий мазок — считаем всё, крупный — только цвет по нормали


def _tick_bvh(obj, max_age=0.5):
    """BVH по текущей геометрии, но не чаще раза в max_age секунд."""
    st = _analysis_state
    now = time.time()
    bvh = st.get('bvh')
    if bvh is not None and now - st.get('bvh_t', 0.0) < max_age:
        return bvh
    try:
        bvh = BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())
    except Exception:
        return None
    st['bvh'] = bvh
    st['bvh_t'] = now
    return bvh


def _analysis_tick():
    """Таймер: перекрасить только грани, задетые кистью.

    Красный/оранжевый — векторно по нормалям; маджента — лучами по BVH
    (BVH кэшируется на полсекунды, чтобы не строить его каждый тик).
    Возвращает паузу; None останавливает таймер.
    """
    t0 = time.perf_counter()
    st = _analysis_state
    settings = _scene_settings()
    if not st or settings is None:
        return None
    if not settings.analysis_auto or not _analysis_visible:
        return None
    wait = max(0.2, settings.analysis_update_ms / 1000.0)
    obj = bpy.data.objects.get(st['obj'])
    if not obj or obj.type != 'MESH':
        _analysis_state.clear()
        return None
    if obj.mode != 'SCULPT':
        return wait
    me = obj.data
    n_polys = len(me.polygons)
    if len(me.vertices) != st['n_verts'] or n_polys != len(st['face_colors']):
        _analysis_state.clear()
        return None
    if n_polys > AUTO_MAX_FACES:
        _analysis_state.clear()
        return None
    if n_polys > 1_500_000:
        wait = max(wait, 0.6)
    if not _view_is_vertex():
        return wait

    verts = st['scratch']
    me.vertices.foreach_get("co", verts)
    np.not_equal(verts, st['verts'].ravel(), out=st['diff'])
    changed = st['changed']
    np.any(st['diff'].reshape(-1, 3), axis=1, out=changed)
    moved = np.nonzero(changed)[0]
    if not len(moved):
        return wait

    offs = st['v_offsets']
    vfaces = st['v_faces']
    counts = offs[moved + 1] - offs[moved]
    total = int(counts.sum())
    if not total:
        st['verts'][:] = verts.reshape(-1, 3)
        return wait
    starts = np.repeat(offs[moved], counts)
    base = np.repeat(np.cumsum(counts) - counts, counts)
    faces = vfaces[starts + (np.arange(total) - base)].astype(np.int64)
    faces = np.unique(faces)
    faces = faces[(faces >= 0) & (faces < n_polys)]

    if len(faces) * 4 < n_polys:
        centers = np.empty((len(faces), 3), np.float32)
        normals = np.empty((len(faces), 3), np.float32)
        polys = me.polygons
        for k, f in enumerate(faces.tolist()):
            poly = polys[f]
            centers[k] = poly.center
            normals[k] = poly.normal
    else:
        fcenters = np.empty(n_polys * 3, np.float32)
        fnormals = np.empty(n_polys * 3, np.float32)
        me.polygons.foreach_get("center", fcenters)
        me.polygons.foreach_get("normal", fnormals)
        centers = fcenters.reshape(-1, 3)[faces]
        normals = fnormals.reshape(-1, 3)[faces]

    face_colors = st['face_colors']
    was_magenta = np.all(face_colors[faces] == _PALETTE[4], axis=1)
    changed_color = False

    # старые маджента-метки рядом с кистью (без BVH — только bbox)
    mag = np.nonzero(np.all(face_colors == _PALETTE[4], axis=1))[0]
    near = []
    if len(mag):
        mv = verts.reshape(-1, 3)[moved]
        ext = float(np.linalg.norm(mv.max(axis=0) - mv.min(axis=0)))
        near = _near_marked(me, mag, mv, max(ext * 0.12, 1e-4))
        near = near[:MARK_RECHECK_MAX]

    bvh = None
    if len(faces) <= SHORT_LIVE_MAX or near:
        bvh = _tick_bvh(obj)

    if bvh is not None and len(faces) <= SHORT_LIVE_MAX:
        for k in range(len(faces)):
            f = int(faces[k])
            c = _short_color(Vector(centers[k]), Vector(normals[k]), bvh,
                             st['radius'], st['kind'],
                             st['min_nz'], st['zmin'], st['skirt_z'],
                             st['min_radius'], _DIRS4,
                             st['check_draft'], st['check_tool'],
                             st['taper_angle'])
            if not np.array_equal(face_colors[f], c):
                face_colors[f] = c
                changed_color = True
    else:
        nz = normals[:, 2]
        skirt = centers[:, 2] < st['skirt_z'] - 1e-4
        down = nz < -0.5
        red = (nz < st['min_nz']) & ~skirt & ~down
        if not st['check_draft']:
            red = np.zeros(len(faces), bool)
        orange = np.zeros(len(faces), bool)
        if st['check_tool'] and st['kind'] == 'TAPER':
            orange = (nz < st['taper_nz']) & ~skirt & ~down & ~red
        face_colors[faces] = COL_OK
        if len(skirt):
            face_colors[faces[skirt]] = COL_SKIRT
        if len(red):
            face_colors[faces[red]] = COL_RED
        if len(orange):
            face_colors[faces[orange]] = COL_ORANGE
        keep = was_magenta & ~red & ~orange & ~skirt
        if not st['check_tool']:
            keep = np.zeros(len(faces), bool)
        if len(keep):
            face_colors[faces[keep]] = COL_MAGENTA
        changed_color = True

    if near and bvh is not None:
        polys = me.polygons
        for i in near:
            poly = polys[i]
            c = _short_color(Vector(poly.center), Vector(poly.normal), bvh,
                             st['radius'], st['kind'],
                             st['min_nz'], st['zmin'], st['skirt_z'],
                             st['min_radius'], _DIRS8,
                             st['check_draft'], st['check_tool'],
                             st['taper_angle'])
            if not np.array_equal(face_colors[i], c):
                face_colors[i] = c
                changed_color = True

    if changed_color:
        loop_colors = np.repeat(face_colors, st['loop_total'], axis=0)
        st['attr'].data.foreach_set("color", loop_colors.ravel())
        me.update()

    st['verts'][:] = verts.reshape(-1, 3)
    cost = time.perf_counter() - t0
    if cost > 0.4:
        wait = min(4.0, max(wait, cost * 1.6))
    return wait


@bpy.app.handlers.persistent
def _on_file_load(_dummy=None):
    """Новый файл: сбросить состояние, остановить таймер, свернуть блоки."""
    global _analysis_visible
    _analysis_visible = False
    _analysis_state.clear()
    _stop_analysis_tick()
    try:
        s = bpy.context.scene.draft_fix
        for nm in ("show_hf", "show_analysis", "show_skirt", "show_backing",
                   "show_labels", "show_hf_opts", "show_an_checks",
                   "show_skirt_opts", "show_plate", "show_labels_opts"):
            setattr(s, nm, False)
        # старое значение-заглушка: освобождаем поле под подсказку
        if getattr(s, "backing_label_text", "") == "Extruder":
            s.backing_label_text = ""
        if abs(float(getattr(s, "backing_bottom_inset", 0.0)) - 4.0) < 1e-6:
            s.backing_bottom_inset = 8.0
        _ensure_palette(s)
    except Exception:
        pass


# ===========================================================================
#  3. Настройки
# ===========================================================================

def _checks_toggled(self, context):
    """Галочки «Уклоны»/«Проход фрезы»: перекрасить сразу, если анализ виден."""
    obj = context.active_object
    if obj and obj.type == 'MESH' and _analysis_visible and _analysis_state:
        try:
            _recolor_analysis(obj, self, context)
        except Exception:
            pass


def _auto_toggled(self, context):
    """Флажок «Автообновление»: сразу включить или остановить таймер."""
    if not self.analysis_auto:
        _stop_analysis_tick()
        return
    obj = context.active_object
    if not obj or obj.type != 'MESH':
        return
    if len(obj.data.polygons) > AUTO_MAX_FACES:
        return
    if _analysis_state and _analysis_visible and \
            not bpy.app.timers.is_registered(_analysis_tick):
        bpy.app.timers.register(_analysis_tick, first_interval=0.3)


_PALETTE_PRESETS = (
    (0.85, 0.08, 0.08, 1.0),
    (0.08, 0.62, 0.14, 1.0),
    (0.08, 0.25, 0.85, 1.0),
    (0.90, 0.72, 0.05, 1.0),
)

_SWATCHES = None
_SWATCH_CACHE = {}


class DRAFT_PaletteColor(bpy.types.PropertyGroup):
    color: FloatVectorProperty(
        name="Цвет",
        subtype='COLOR',
        size=4,
        min=0.0, max=1.0,
        default=(0.85, 0.1, 0.1, 1.0),
    )


def _palette_key(color):
    return tuple(round(float(c), 3) for c in color[:4])


def _build_swatches(settings):
    """Сгенерировать иконки-квадратики для цветов палитры (вне draw)."""
    if _SWATCHES is None:
        return
    for it in settings.palette:
        key = _palette_key(it.color)
        if key in _SWATCH_CACHE:
            continue
        try:
            img = bpy.data.images.new("brekka_swatch", 16, 16, alpha=True)
            img.pixels = list(it.color[:4]) * (16 * 16)
            path = os.path.join(tempfile.gettempdir(),
                                "brekka_sw_%d.png" % len(_SWATCH_CACHE))
            img.filepath_raw = path
            img.file_format = 'PNG'
            img.save()
            bpy.data.images.remove(img)
            prev = _SWATCHES.load(str(len(_SWATCH_CACHE)), path, 'IMAGE')
            _SWATCH_CACHE[key] = prev.icon_id
        except Exception:
            pass


def _ensure_palette(settings):
    if len(settings.palette) == 0:
        for c in _PALETTE_PRESETS:
            it = settings.palette.add()
            it.color = c
    _build_swatches(settings)


class DraftFixSettings(bpy.types.PropertyGroup):
    wall_angle: FloatProperty(
        name="Угол стены",
        description="Угол между лицевой плоскостью и стенкой (90 = вертикально)",
        default=91.5, min=90.1, max=95.0, step=1, precision=2,
    )
    hf_resolution: FloatProperty(
        name="Шаг сетки",
        description="Разрешение пересборки в единицах модели",
        default=0.12, min=0.04, max=0.40, precision=3,
    )
    hf_smooth_iters: IntProperty(
        name="Сглаживание кромки",
        description="Проходов сглаживания у нижней кромки (0 = выключено)",
        default=20, min=0, max=40,
    )
    hf_keep_original: BoolProperty(
        name="Оставить оригинал",
        description="Создать новый объект, исходный не трогать",
        default=True,
    )
    hf_base_extend: FloatProperty(
        name="Удлинить дно",
        description="Опустить дно на N вниз: жертвенная юбка для скульпта",
        default=0.5, min=0.0, max=10.0, precision=3,
    )
    d_ball: FloatProperty(
        name="Ø шара, мм", description="Диаметр шаровой фрезы",
        default=1.0, min=0.1, max=20.0, step=1, precision=2,
    )
    d_flat: FloatProperty(
        name="Ø плоской, мм", description="Диаметр плоской фрезы",
        default=1.0, min=0.1, max=20.0, step=1, precision=2,
    )
    d_v: FloatProperty(
        name="Ø V, мм", description="Диаметр V-образной фрезы",
        default=1.0, min=0.1, max=20.0, step=1, precision=2,
    )
    d_taper: FloatProperty(
        name="Ø конусной, мм",
        description="Диаметр сферического носика конусной фрезы (R = Ø/2)",
        default=0.5, min=0.1, max=20.0, step=1, precision=2,
    )
    taper_angle: FloatProperty(
        name="Угол конуса, °",
        description="Угол наклона боковой кромки конусной фрезы (A на картинке)",
        default=4.88, min=0.5, max=45.0, step=1, precision=2,
    )
    backing_offset: FloatProperty(
        name="Отступ плиты",
        description="На сколько подложка выступает за силуэт модели, мм",
        default=14.0, min=0.0, max=40.0, step=1, precision=2,
    )
    backing_thickness: FloatProperty(
        name="Верх",
        description="Толщина верхней части подложки",
        default=3.0, min=0.2, max=10.0, step=1, precision=2,
    )
    backing_bottom_th: FloatProperty(
        name="Низ",
        description="Толщина нижней (узкой) части подложки",
        default=4.0, min=0.2, max=10.0, step=1, precision=2,
    )
    backing_bottom_inset: FloatProperty(
        name="Уступ",
        description="На сколько нижняя часть уже верхней, мм",
        default=8.0, min=0.0, max=50.0, step=1, precision=2,
    )
    backing_rim: FloatProperty(
        name="Кромка",
        description="Аккуратная кромка сверху и снизу (inset)",
        default=0.5, min=0.0, max=5.0, step=1, precision=2,
    )
    backing_label: BoolProperty(
        name="Extruder",
        description="Объёмная надпись Extruder на подложке",
        default=True,
    )
    backing_label_text: StringProperty(
        name="Название",
        description="Название модели для надписи (пусто — название не делается)",
        default="",
    )
    side_extruder: EnumProperty(
        name="Сторона Extruder",
        items=(('N', "С", "Север, сверху"), ('S', "Ю", "Юг, снизу"),
               ('E', "В", "Восток, справа"), ('W', "З", "Запад, слева")),
        default='N',
    )
    side_name: EnumProperty(
        name="Сторона названия",
        items=(('N', "С", "Север, сверху"), ('S', "Ю", "Юг, снизу"),
               ('E', "В", "Восток, справа"), ('W', "З", "Запад, слева")),
        default='S',
    )
    backing_label_size: FloatProperty(
        name="Высота букв, мм",
        description="Размер объёмной надписи",
        default=14.0, min=0.5, max=50.0, step=1, precision=2,
    )
    backing_label_extrude: FloatProperty(
        name="Выступ",
        description="Насколько надпись выступает над подложкой",
        default=0.5, min=0.1, max=10.0, step=1, precision=2,
    )
    def _set_gap46(self, context):
        if self.gap46:
            self.gap35 = False

    def _set_gap35(self, context):
        if self.gap35:
            self.gap46 = False

    gap46: BoolProperty(
        name="Щель 4.6", description="Опалубка 4.6 мм", default=True,
        update=_set_gap46)
    gap35: BoolProperty(
        name="Щель 3.5", description="Опалубка 3.5 мм", default=False,
        update=_set_gap35)
    label_margin: FloatProperty(
        name="Отступ букв",
        description="Зазор от силуэта модели до буквы и от буквы до стенки, мм",
        default=0.4, min=0.0, max=2.0, step=1, precision=2,
    )
    dim_text_size: FloatProperty(
        name="Размер, мм",
        description="Высота текста подписей размеров",
        default=5.0, min=0.5, max=50.0, step=1, precision=2,
    )
    engrave_text: StringProperty(
        name="Текст",
        description="Что выгравировать между двумя контурами (например YLK 1/3)",
        default="YLK 1/3",
    )
    outline_gap: FloatProperty(
        name="Зазор контура, мм",
        description="0 = ровно по силуэту модели",
        default=0.0, min=0.0, max=5.0, step=1, precision=2,
    )
    outline_points: IntProperty(
        name="Точек",
        description="Сколько точек в контуре",
        default=400, min=20, max=5000,
    )
    platform_offset: FloatProperty(
        name="Отступ",
        description="На сколько контур площадки выступает за силуэт модели",
        default=14.0, min=0.0, max=60.0, step=1, precision=2,
    )
    platform_inset: FloatProperty(
        name="Уступ, мм",
        description="Насколько нижняя ступень уже верхней (для контура «Низ»)",
        default=4.0, min=0.0, max=50.0, step=1, precision=2,
    )
    platform_step: EnumProperty(
        name="Ступень",
        description="Контур по верхней (широкой) или нижней (узкой) ступени",
        items=(('TOP', "Верх", "Верхняя, широкая ступень"),
               ('BOT', "Низ", "Нижняя, узкая ступень")),
        default='TOP',
    )

    def _get_diameter(self):
        return getattr(self, "d_" + self.cutter_type.lower())

    def _set_diameter(self, value):
        setattr(self, "d_" + self.cutter_type.lower(), value)

    analysis_diameter: FloatProperty(
        name="Диаметр фрезы, мм",
        description="Диаметр активной фрезы (у каждого типа свой)",
        get=_get_diameter, set=_set_diameter,
        min=0.1, max=20.0, step=1, precision=2,
    )
    cutter_type: EnumProperty(
        name="Фреза",
        description="Тип фрезы для анализа: шар, плоская или конусная",
        items=(
            ('BALL', "Шар", "Шаровая фреза"),
            ('FLAT', "Плоская", "Плоская фреза с острой кромкой"),
            ('V', "V-образная", "V-образная фреза (угол задаётся ниже)"),
            ('TAPER', "Конусная", "Конусная сферическая: R0.25, уклон 4.88°"),
        ),
        default='BALL',
    )
    analysis_update_ms: IntProperty(
        name="Пауза, мс",
        description=("Пауза после мазка. Больше — легче скульпту, но подсветка "
                     "следует за кистью медленнее"),
        default=400, min=200, max=2000, step=50,
    )
    remesh_target: IntProperty(
        name="Цель",
        description="Целевое число вершин после воксельного ремеша",
        default=5, min=1, max=20,
    )
    simplify_target: FloatProperty(
        name="До",
        description="До какого числа вершин упростить модификатором Decimate",
        default=1.0, min=0.1, max=10.0, precision=1,
    )
    check_draft: BoolProperty(
        name="Уклоны",
        description="Красным подсветит грани, которым не хватает уклона: "
                    "они круче угла стены (91.5°)",
        default=True, update=_checks_toggled,
    )
    check_tool: BoolProperty(
        name="Проход фрезы",
        description="Оранжевым/маджентой — места, куда не пройдёт активная фреза",
        default=True, update=_checks_toggled,
    )
    analysis_auto: BoolProperty(
        name="Автообновление",
        description="Пересчитывать подсветку после каждого мазка кистью",
        default=True,
        update=_auto_toggled,
    )

    # --- свёрнутые блоки панели (по умолчанию всё закрыто) ---
    show_hf: BoolProperty(name="Пересборка", default=False)
    show_analysis: BoolProperty(name="Анализ", default=False)
    show_skirt: BoolProperty(name="Юбка", default=False)
    show_backing: BoolProperty(name="Подложка", default=False)
    show_labels: BoolProperty(name="Надписи", default=False)
    # --- шестерёнки настроек внутри блоков ---
    show_hf_opts: BoolProperty(name="Параметры", default=False)
    show_an_checks: BoolProperty(name="Проверки", default=False)
    show_skirt_opts: BoolProperty(name="Параметры", default=False)
    show_plate: BoolProperty(name="Параметры плиты", default=False)
    show_labels_opts: BoolProperty(name="Параметры", default=False)

    # --- палитра цветов объектов (Solid / Object color) ---
    palette: CollectionProperty(type=DRAFT_PaletteColor)


def _settings(context):
    return context.scene.draft_fix


def _min_nz(settings):
    """Минимальная z-нормаль, при которой грань ещё не красная."""
    return math.sin(math.radians(max(0.1, settings.wall_angle - 90.0)))


def _mesh_target(op, context):
    """Активный меш или None (с сообщением об ошибке)."""
    obj = context.active_object
    if not obj or obj.type != "MESH":
        op.report({'ERROR'}, "Выделите меш-модель")
        return None
    return obj


# ===========================================================================
#  4. Операторы
# ===========================================================================

def _report_analysis(op, name, stats):
    op.report({'INFO'},
              "%s: %d треугольников | макс. наклон %.2f° (угол у лица %.2f°) | "
              "круче 89.5°: %.2f | неманифолдных рёбер %d" %
              (name, stats['triangles'], stats['max_beta'], 180.0 - stats['max_beta'],
               stats['steep_area'], stats['nonmanifold']))


# ---- рефакторинг: голый вызов для одного объекта ---------------------------

class DRAFT_OT_heightfield(Operator):
    bl_idname = "draft.heightfield"
    bl_label = "Пересобрать (heightfield)"
    bl_description = "Пересобрать активную модель: убрать поднутрения и крутые стенки"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = _settings(context)
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        try:
            new_obj, stats = heightfield_draft(
                obj, settings.wall_angle, settings.hf_resolution,
                keep_original=settings.hf_keep_original,
                smooth_iters=settings.hf_smooth_iters)
        except RuntimeError as ex:
            self.report({'ERROR'}, str(ex))
            return {'CANCELLED'}
        _report_analysis(self, new_obj.name, stats)
        self.report({'INFO'}, "Детали мельче ~%.2f могут сгладиться. Оригинал %s." %
                    (stats['resolution'] * 2.0,
                     "сохранён" if settings.hf_keep_original else "заменён"))
        self.report({'INFO'}, "Дальше: блок «Юбка» → «Наростить».")
        if settings.hf_keep_original:
            for o in context.scene.objects:
                o.select_set(False)
            new_obj.select_set(True)
            context.view_layer.objects.active = new_obj
        return {'FINISHED'}


# ---- анализ --------------------------------------------------------------

class DRAFT_OT_analyze(Operator):
    bl_idname = "draft.analyze"
    bl_label = "Показать/обновить анализ"
    bl_description = ("Раскрасить активную модель.\n"
                      "Красный — не хватает уклона / поднутрение.\n"
                      "Оранжевый — фреза не пройдёт по углу.\n"
                      "Маджента — щель уже фрезы.\n"
                      "Синий — юбка, её срезать.\n"
                      "Плоская спина не входит в анализ.")
    bl_options = {'REGISTER'}

    def execute(self, context):
        settings = _settings(context)
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        if len(obj.data.polygons) == 0:
            self.report({'ERROR'}, "В модели нет полигонов")
            return {'CANCELLED'}
        try:
            hidden = obj.hide_get() or obj.hide_viewport
        except Exception:
            hidden = obj.hide_viewport
        if hidden:
            self.report({'ERROR'}, "Объект скрыт — включите видимость")
            return {'CANCELLED'}

        kind = settings.cutter_type
        n_polys = len(obj.data.polygons)
        if n_polys > ANALYSIS_MAX_FACES:
            self.report({'ERROR'},
                        "Слишком тяжёлая модель: %d граней (лимит %d). "
                        "Упростите до ~1 млн: блок «Ремеш» → «Упростить»."
                        % (n_polys, ANALYSIS_MAX_FACES))
            return {'CANCELLED'}
        _clear_other_analysis(obj)
        started = time.time()
        try:
            red, angle, phys, total, tight = _recolor_analysis(obj, settings, context)
        except Exception as ex:
            self.report({'ERROR'}, "Анализ не удался: %s" % ex)
            return {'CANCELLED'}
        total = len(obj.data.polygons)
        heavy = total > AUTO_MAX_FACES
        names = {'BALL': "шар", 'FLAT': "плоская", 'TAPER': "конус %.2f°" % float(settings.taper_angle)}
        self.report({'INFO'},
                    "Анализ (%s Ø%.2f) за %.1f с: красных %d (круче %.1f°), "
                    "оранжевых %d (конус по углу), маджента %d (не пролезет) "
                    "из %d. Автообновление %s." %
                    (names.get(kind, kind), float(settings.analysis_diameter),
                     time.time() - started, red, settings.wall_angle,
                     angle, tight, total,
                     "вкл" if settings.analysis_auto and not heavy else "выкл"))
        if heavy:
            self.report({'INFO'},
                        "Автообновление не включено: %d граней (лимит %d). "
                        "Упростите модель до ~1 млн." % (total, AUTO_MAX_FACES))
        elif settings.analysis_auto and \
                not bpy.app.timers.is_registered(_analysis_tick):
            bpy.app.timers.register(_analysis_tick, first_interval=0.3)
        return {'FINISHED'}


class DRAFT_OT_analyze_hide(Operator):
    bl_idname = "draft.analyze_hide"
    bl_label = "Скрыть анализ"
    bl_description = "Вернуть обычный цвет материала и остановить фоновый пересчёт"
    bl_options = {'REGISTER'}

    def execute(self, context):
        global _analysis_visible
        _analysis_visible = False
        _stop_analysis_tick()
        _set_view_color('MATERIAL')
        return {'FINISHED'}


class DRAFT_OT_zoom_red(Operator):
    bl_idname = "draft.zoom_red"
    bl_label = "Найти красное"
    bl_description = ("Приблизить вьюпорт к следующему красному/маджента пятну, "
                      "чтобы его поправить")
    bl_options = {'REGISTER'}

    def execute(self, context):
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        st = _analysis_state
        if not st or st.get('obj') != obj.name or \
                not len(st.get('face_colors', ())):
            self.report({'ERROR'}, "Сначала нажми «Анализ»")
            return {'CANCELLED'}
        fc = st['face_colors']
        red = np.all(fc == _PALETTE[3], axis=1)
        mag = np.all(fc == _PALETTE[4], axis=1)
        mask = red if red.any() else mag
        if not mask.any():
            self.report({'INFO'}, "Красных и маджента граней нет")
            return {'FINISHED'}
        idx = np.nonzero(mask)[0]
        me = obj.data
        mw = obj.matrix_world
        polys = me.polygons
        world = np.array([tuple(mw @ polys[int(i)].center) for i in idx],
                         dtype=np.float64)
        diag = float(obj.dimensions.length) or 1.0
        cell = max(diag / 40.0, 1e-4)
        groups = {}
        for k, w in enumerate(world.tolist()):
            key = (int(w[0] // cell), int(w[1] // cell), int(w[2] // cell))
            groups.setdefault(key, []).append(k)
        clusters = sorted(groups.values(), key=len, reverse=True)

        global _zoom_cursor
        sel = _zoom_cursor % len(clusters)
        _zoom_cursor = sel + 1
        members = world[clusters[sel]]
        center = members.mean(axis=0)
        radius = float(np.linalg.norm(members - center, axis=1).max()) \
            if len(members) > 1 else cell

        space = None
        sd = getattr(context, "space_data", None)
        if sd is not None and getattr(sd, "type", None) == 'VIEW_3D':
            space = sd
        if space is None:
            screen = getattr(context, "screen", None)
            if screen:
                for area in screen.areas:
                    if area.type == 'VIEW_3D':
                        space = area.spaces.active
                        break
        if space is not None and getattr(space, "region_3d", None) is not None:
            r3d = space.region_3d
            r3d.view_location = Vector(center)
            r3d.view_distance = max(radius * 3.0, cell * 4.0)
        self.report({'INFO'}, "Пятно %d/%d: граней %d" %
                    (sel + 1, len(clusters), len(clusters[sel])))
        return {'FINISHED'}


class _CutterButton(Operator):
    """Общий предок трёх кнопок-фрез: ставит тип и перекрашивает, если надо."""
    bl_options = {'REGISTER'}
    cutter = 'BALL'

    def execute(self, context):
        s = _settings(context)
        s.cutter_type = self.cutter
        obj = context.active_object
        if obj and obj.type == 'MESH' and _analysis_state and _analysis_visible:
            try:
                _recolor_analysis(obj, s, context)
            except Exception:
                pass
        return {'FINISHED'}


class DRAFT_OT_cutter_ball(_CutterButton):
    bl_idname = "draft.cutter_ball"
    bl_label = "Шар"
    bl_description = "Шаровая фреза: радиус скругления как у шара"
    cutter = 'BALL'


class DRAFT_OT_cutter_flat(_CutterButton):
    bl_idname = "draft.cutter_flat"
    bl_label = "Плоская"
    bl_description = "Плоская фреза с острой кромкой"
    cutter = 'FLAT'


class DRAFT_OT_cutter_v(_CutterButton):
    bl_idname = "draft.cutter_v"
    bl_label = "V-образная"
    bl_description = "V-образная (коническая) фреза, угол задаётся ниже"
    cutter = 'V'


class DRAFT_OT_cutter_taper(_CutterButton):
    bl_idname = "draft.cutter_taper"
    bl_label = "Конусная"
    bl_description = ("Конусная сферическая Ø0.5 (R0.25, уклон 4.88°) — "
                      "проход считается оранжевым")
    cutter = 'TAPER'

    def execute(self, context):
        s = _settings(context)
        s.cutter_type = self.cutter
        obj = context.active_object
        if obj and obj.type == 'MESH' and _analysis_state and _analysis_visible:
            try:
                _recolor_analysis(obj, s, context)
            except Exception:
                pass
        return {'FINISHED'}


def _recolor_analysis(obj, s, context):
    """Пересчитать раскраску активной модели под текущие настройки."""
    d_ball = float(s.d_ball)
    d_flat = float(s.d_flat)
    d_taper = float(s.d_taper)
    min_radius = min(d_ball, d_flat, d_taper) * 0.5
    res = _analysis_full(obj, float(s.analysis_diameter) * 0.5, _min_nz(s),
                         context, s.cutter_type, min_radius,
                         bool(s.check_draft), bool(s.check_tool),
                         float(s.taper_angle))
    # любой путь анализа (кнопка, фреза, юбка, сглаживание) поднимает таймер
    if s.analysis_auto and _analysis_visible and \
            not bpy.app.timers.is_registered(_analysis_tick):
        bpy.app.timers.register(_analysis_tick, first_interval=0.3)
    return res


def _make_text_mesh(text, size, extrude, font, spacing=1.0):
    cu = bpy.data.curves.new("_bk_t", 'FONT')
    cu.body = text
    cu.size = size
    cu.extrude = extrude * 0.5
    cu.align_x = 'CENTER'
    cu.align_y = 'CENTER'
    cu.space_character = spacing
    if font is not None:
        cu.font = font
    ob = bpy.data.objects.new("_bk_t", cu)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.curves.remove(cu)
    return me


def _contour_at(pts, cum, length, total):
    length = length % total
    i = int(np.searchsorted(cum, length, side='right') - 1)
    i = max(0, min(i, len(pts) - 1))
    seg = max(cum[i + 1] - cum[i] if i + 1 < len(cum) else total - cum[i], 1e-9)
    k = (length - cum[i]) / seg
    a = pts[i]
    b = pts[(i + 1) % len(pts)]
    pos = a + (b - a) * k
    tan = b - a
    ln = float(np.hypot(tan[0], tan[1])) or 1.0
    tan = tan / ln
    return pos, tan


def _align_loop(p, ref):
    d = np.linalg.norm(p - ref[0], axis=1)
    k = int(np.argmin(d))
    p = np.roll(p, -k, axis=0)

    def _ar(a):
        return 0.5 * float(np.sum(a[:, 0] * np.roll(a[:, 1], -1) -
                                np.roll(a[:, 0], -1) * a[:, 1]))

    if _ar(p) * _ar(ref) < 0:
        p = p[::-1].copy()
        d = np.linalg.norm(p - ref[0], axis=1)
        k = int(np.argmin(d))
        p = np.roll(p, -k, axis=0)
    return p


_FONT_CAP_CACHE = {}

_LABEL_SIDE_DIR = {
    'N': (0.0, 1.0),
    'S': (0.0, -1.0),
    'E': (1.0, 0.0),
    'W': (-1.0, 0.0),
}


def _text_mesh_bbox(text, size, font):
    """Габариты текстовой сетки без выдавливания: align LEFT, по базовой линии."""
    cu = bpy.data.curves.new("_lbb", 'FONT')
    cu.body = text
    cu.size = float(size)
    cu.align_x = 'LEFT'
    cu.align_y = 'BOTTOM_BASELINE'
    if font is not None:
        cu.font = font
    ob = bpy.data.objects.new("_lbb", cu)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.curves.remove(cu)
    bb = None
    if len(me.vertices):
        xs = [v.co.x for v in me.vertices]
        ys = [v.co.y for v in me.vertices]
        bb = (min(xs), max(xs), min(ys), max(ys))
    bpy.data.meshes.remove(me)
    return bb


def _font_cap_ratio(font):
    """Высота заглавной буквы в долях от размера шрифта (em)."""
    key = font.name if font is not None else "_default"
    if key in _FONT_CAP_CACHE:
        return _FONT_CAP_CACHE[key]
    ratio = 0.55
    bb = _text_mesh_bbox("H", 100.0, font)
    if bb is not None and (bb[3] - bb[2]) > 1e-6:
        ratio = (bb[3] - bb[2]) / 100.0
    _FONT_CAP_CACHE[key] = ratio
    return ratio


def _glyph_mesh(ch, size, extrude, font):
    """Меш одной буквы. Начало координат — перо на базовой линии."""
    cu = bpy.data.curves.new("_lg", 'FONT')
    cu.body = ch
    cu.size = float(size)
    cu.extrude = float(extrude) * 0.5
    cu.align_x = 'LEFT'
    cu.align_y = 'BOTTOM_BASELINE'
    if font is not None:
        cu.font = font
    ob = bpy.data.objects.new("_lg", cu)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.curves.remove(cu)
    if len(me.vertices):
        # склеить крышки и боковины в один замкнутый объём: иначе нормали
        # «гуляют» и буква выглядит вывернутой
        bm = bmesh.new()
        bm.from_mesh(me)
        xs = [v.co.x for v in bm.verts]
        ys = [v.co.y for v in bm.verts]
        box = max(max(xs) - min(xs), max(ys) - min(ys))
        if box > 1e-6:
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts),
                                     dist=box * 1e-5)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(me)
        bm.free()
        me.update()
    return me


def _label_layout(text, size, font):
    """Раскладка строки: настоящие метрики и кернинг шрифта из Blender.

    Возвращает ([(символ, перо, ширина ячейки)], центр видимой части,
    глубина нижних выносов). Перья считаются по разнице габаритов префиксов,
    поэтому пары вроде «ГА»/«AV» садятся так же, как в обычном тексте.
    """
    chars = list(text)
    pens = []
    bbs = []
    prev_pen = 0.0
    prev_w = size * 0.3
    for i, ch in enumerate(chars):
        bb = _text_mesh_bbox(ch, size, font)
        bbs.append(bb)
        if bb is None:
            pen = prev_pen + prev_w
        else:
            pbb = _text_mesh_bbox("".join(chars[:i + 1]), size, font)
            pen = (pbb[1] - bb[1]) if pbb is not None else (prev_pen + prev_w)
            if i > 0 and pen < prev_pen + 1e-4:
                pen = prev_pen + max(1e-4, prev_w)
        pens.append(pen)
        prev_w = (bb[1] - bb[0]) if bb is not None else size * 0.3
        prev_pen = pen

    full = _text_mesh_bbox(text, size, font)
    cells = []
    for i, ch in enumerate(chars):
        if i + 1 < len(chars):
            adv = max(1e-4, pens[i + 1] - pens[i])
        elif full is not None:
            adv = max(1e-4, full[1] - pens[i])
        else:
            adv = max(1e-4, (bbs[i][1] - bbs[i][0]) if bbs[i] else size * 0.3)
        cells.append((ch, pens[i], adv))
    if full is not None:
        center = 0.5 * (full[0] + full[1])
        desc = max(0.0, -full[2])
    else:
        center = 0.0
        desc = 0.0
    return cells, center, desc


def _loop_area2(pts):
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _ellipse_pts(cx, cy, a, b, n=720):
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([cx + a * np.cos(t), cy + b * np.sin(t)], axis=1)


def _label_sdf(mask, dist, res, gap):
    """Знаковое расстояние до силуэта для трассы букв.

    Узкие щели (между лапами, ногами) морфологически закрываются: буква
    высотой почти в щель не должна проваливаться в паз. Внутри — минус.
    """
    r_close = min(4.2, max(1.2, float(gap) * 0.9))
    dil = mask | (dist <= r_close)
    closed = np.sqrt(_dt2d(~dil)) * res > r_close
    if not closed.any():
        closed = mask.copy()
    d_out2 = np.sqrt(_dt2d(closed)) * res
    d_in2 = np.sqrt(_dt2d(~closed)) * res
    return np.where(closed, -d_in2, d_out2)


def _raster_tri(a, b, c, cell, out):
    """Залить треугольник в сетку (для проверки пересечения букв)."""
    x0 = min(a[0], b[0], c[0])
    x1 = max(a[0], b[0], c[0])
    y0 = min(a[1], b[1], c[1])
    y1 = max(a[1], b[1], c[1])
    ix0 = int(math.floor(x0 / cell))
    ix1 = int(math.floor(x1 / cell))
    iy0 = int(math.floor(y0 / cell))
    iy1 = int(math.floor(y1 / cell))
    if (ix1 - ix0 + 1) * (iy1 - iy0 + 1) > 4000:
        return
    for iy in range(iy0, iy1 + 1):
        py = (iy + 0.5) * cell
        for ix in range(ix0, ix1 + 1):
            px = (ix + 0.5) * cell
            d1 = (a[0] - px) * (b[1] - py) - (b[0] - px) * (a[1] - py)
            d2 = (b[0] - px) * (c[1] - py) - (c[0] - px) * (b[1] - py)
            d3 = (c[0] - px) * (a[1] - py) - (a[0] - px) * (c[1] - py)
            if (d1 >= -1e-9 and d2 >= -1e-9 and d3 >= -1e-9) or \
                    (d1 <= 1e-9 and d2 <= 1e-9 and d3 <= 1e-9):
                out.add((ix, iy))


def _fix_island_normals(bm):
    """Развернуть острова с отрицательным объёмом: нормали строго наружу."""
    seen = set()
    for f in bm.faces:
        if f.index in seen:
            continue
        stack = [f]
        seen.add(f.index)
        comp = []
        while stack:
            g = stack.pop()
            comp.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h.index not in seen:
                        seen.add(h.index)
                        stack.append(h)
        vol = 0.0
        for g in comp:
            vs = [v.co for v in g.verts]
            for k in range(1, len(vs) - 1):
                vol += vs[0].dot(vs[k].cross(vs[k + 1])) / 6.0
        if vol < 0.0:
            bmesh.ops.reverse_faces(bm, faces=comp)


def _label_mesh_on_loop(pts, text, h, extrude, font, margin, ring_r, side,
                        mirror, gap=None, dist_fn=None):
    """Жёсткие буквы вдоль реального контура силуэта.

    Каждая буква — отдельная сетка, которая только поворачивается по
    касательной и переносится; сетка не гнётся. Шаг вдоль контура — по
    кернингу шрифта, по дуге контура. Верх буквы смотрит на силуэт
    (как у надписи на дне молда), база — наружу, к стенке.
    """
    text = (text or "").strip()
    if not text or pts is None or len(pts) < 8:
        return None
    pts = np.asarray(pts, np.float64)
    # контур всегда против часовой: тогда касательная и «верх» буквы
    # согласованы на всех моделях и текст не переворачивается
    if _loop_area2(pts) < 0.0:
        pts = pts[::-1].copy()
    seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 1e-6:
        return None

    def _normal(t):
        return np.array([t[1], -t[0]])

    def _extreme():
        if side == 'N':
            return int(np.argmax(pts[:, 1]))
        if side == 'S':
            return int(np.argmin(pts[:, 1]))
        if side == 'E':
            return int(np.argmax(pts[:, 0]))
        return int(np.argmin(pts[:, 0]))

    # якорь стороны: точка контура на оси габаритов (а не случайный «носок»,
    # который оказался самым нижним) — надпись стоит по центру стороны
    ccx = 0.5 * (float(pts[:, 0].min()) + float(pts[:, 0].max()))
    ccy = 0.5 * (float(pts[:, 1].min()) + float(pts[:, 1].max()))

    def _anchor():
        if side in ('N', 'S'):
            along = (pts[:, 1] - ccy) * (1.0 if side == 'N' else -1.0)
            off = np.abs(pts[:, 0] - ccx)
        else:
            along = (pts[:, 0] - ccx) * (1.0 if side == 'E' else -1.0)
            off = np.abs(pts[:, 1] - ccy)
        mask_side = along > 0.0
        if mask_side.any():
            cand = np.where(mask_side)[0]
            return int(cand[int(np.argmin(off[cand]))])
        return _extreme()

    idx = _anchor()
    _, t0 = _contour_at(pts, cum, cum[idx], total)
    if float(np.dot(_normal(t0), np.array(_LABEL_SIDE_DIR.get(
            side, (0.0, 1.0))))) < 0.0:
        pts = pts[::-1].copy()
        seg = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        total = float(cum[-1])
        idx = _anchor()

    s0 = float(cum[idx])
    size = h / max(0.05, _font_cap_ratio(font))
    cells, center, desc = _label_layout(text, size, font)
    # буквы верхом к силуэту: верх буквы на отступе margin, база — наружу.
    # Контур идёт по середине щели ring_r, отсчёт вдоль «верха» (внутрь).
    y_shift = float(ring_r) - float(margin) - float(h)

    verts = []
    faces = []
    occupied = set()
    cell = 0.1  # мм: растр для проверки, что буквы не пересекаются
    for ch, pen, adv in cells:
        if not ch.strip():
            continue
        me = _glyph_mesh(ch, size, extrude, font)
        if not len(me.vertices):
            bpy.data.meshes.remove(me)
            continue
        s_base = pen + adv * 0.5 - center
        gv = []
        used = set()
        gv_best = None
        for _attempt in range(24):
            if mirror:
                pos, tan = _contour_at(pts, cum,
                                       s0 - s_base - _attempt * 0.15, total)
            else:
                pos, tan = _contour_at(pts, cum,
                                       s0 + s_base + _attempt * 0.15, total)
            nrm = _normal(tan)
            up = -nrm
            xdir = np.array([up[1], -up[0]])
            gv0 = []
            for v in me.vertices:
                lx = v.co.x - adv * 0.5
                if mirror:
                    lx = -lx
                ly = y_shift + v.co.y
                gv0.append((float(pos[0] + xdir[0] * lx + up[0] * ly),
                            float(pos[1] + xdir[1] * lx + up[1] * ly),
                            float(v.co.z)))
            gv = list(gv0)
            if dist_fn is not None and gap:
                # буква целиком лежит в щели: 0.4 от модели и 0.4 от стенки.
                # Если на изгибе не влезает — чуть уменьшаем вокруг базы.
                lim_lo = float(margin)
                lim_hi = float(gap) - float(margin)
                base_p = [pos[0] + up[0] * y_shift,
                          pos[1] + up[1] * y_shift]
                k = 1.0
                for _ in range(12):
                    dmin = min(dist_fn(p[0], p[1]) for p in gv)
                    dmax = max(dist_fn(p[0], p[1]) for p in gv)
                    if dmin >= lim_lo - 1e-3 and dmax <= lim_hi + 1e-3:
                        break
                    span = dmax - dmin
                    room = lim_hi - lim_lo
                    if span > room + 1e-3:
                        k = min(k, max(0.62, k * room / span))
                        gv = [(base_p[0] + k * (q[0] - base_p[0]),
                               base_p[1] + k * (q[1] - base_p[1]), q[2])
                              for q in gv0]
                        continue
                    if dmin < lim_lo - 1e-3:
                        mv = min(lim_lo - dmin, lim_hi - dmax)
                    else:
                        mv = -min(dmax - lim_hi, dmin - lim_lo)
                    if abs(mv) < 1e-3:
                        break
                    gv0 = [(p[0] + nrm[0] * mv, p[1] + nrm[1] * mv, p[2])
                           for p in gv0]
                    gv = list(gv0)
                    base_p[0] += nrm[0] * mv
                    base_p[1] += nrm[1] * mv
            used = set()
            for f in me.polygons:
                idx = list(f.vertices)
                for k2 in range(1, len(idx) - 1):
                    _raster_tri(gv[idx[0]], gv[idx[k2]], gv[idx[k2 + 1]],
                                cell, used)
            if not (used & occupied):
                gv_best = gv
                occupied |= used
                break
        if gv_best is None:
            gv_best = gv
            occupied |= used
        base = len(verts)
        verts.extend(gv_best)
        for f in me.polygons:
            faces.append([base + i for i in f.vertices])
        bpy.data.meshes.remove(me)
    if not verts:
        return None

    me_l = bpy.data.meshes.new("Label")
    me_l.from_pydata(verts, [], faces)
    me_l.update()
    bm = bmesh.new()
    bm.from_mesh(me_l)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    _fix_island_normals(bm)
    bm.to_mesh(me_l)
    bm.free()
    me_l.update()
    return me_l


def _mirror_mesh(me):
    from mathutils import Matrix
    me.transform(Matrix.Scale(-1.0, 4, (1.0, 0.0, 0.0)))
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(me)
    bm.free()


def _curve_text_mesh(me, side, cx, cy, a, b, r_mean):
    for v in me.vertices:
        x, y, z = v.co
        if side == 'N':
            t = math.pi * 0.5 - x / r_mean
            rr = 1.0 + y / b
        elif side == 'S':
            t = -math.pi * 0.5 - x / r_mean
            rr = 1.0 - y / b
        elif side == 'E':
            t = x / r_mean
            rr = 1.0 + y / a
        else:
            t = math.pi - x / r_mean
            rr = 1.0 - y / a
        v.co = (cx + a * rr * math.cos(t), cy + b * rr * math.sin(t), z)


def _prism_vf(pts, z_top, z_bot):
    n = len(pts)
    verts = [(p[0], p[1], z_top) for p in pts]
    verts += [(p[0], p[1], z_bot) for p in pts]
    faces = [list(range(n)), list(range(2 * n - 1, n - 1, -1))]
    for i in range(n):
        j = (i + 1) % n
        faces.append([i, j, n + j, n + i])
    return verts, faces


def _pts_area(pts):
    s = 0.0
    n = len(pts)
    for i in range(n):
        p = pts[i]
        q = pts[(i + 1) % n]
        s += p[0] * q[1] - q[0] * p[1]
    return abs(s) * 0.5


class DRAFT_MT_remove_color(Menu):
    bl_idname = "DRAFT_MT_remove_color"
    bl_label = "Удалить цвет"

    def draw(self, context):
        layout = self.layout
        s = _settings(context)
        if not len(s.palette):
            layout.label(text="Палитра пуста")
            return
        for i, it in enumerate(s.palette):
            icon = _SWATCH_CACHE.get(_palette_key(it.color))
            if icon:
                op = layout.operator("draft.remove_color",
                                     text="Удалить цвет %d" % (i + 1),
                                     icon_value=icon)
            else:
                op = layout.operator("draft.remove_color",
                                     text="Удалить цвет %d" % (i + 1),
                                     icon='COLOR')
            op.index = i


class DRAFT_OT_remove_color(Operator):
    bl_idname = "draft.remove_color"
    bl_label = "Удалить цвет"
    bl_description = "Удалить цвет из палитры"
    bl_options = {'REGISTER', 'UNDO'}

    index: IntProperty(default=-1)

    def execute(self, context):
        s = _settings(context)
        n = len(s.palette)
        if n == 0:
            return {'CANCELLED'}
        i = self.index if 0 <= self.index < n else n - 1
        s.palette.remove(i)
        return {'FINISHED'}


class DRAFT_OT_toggle(Operator):
    bl_idname = "draft.toggle"
    bl_label = "Настройки блока"
    bl_description = "Показать/скрыть настройки блока"
    bl_options = {'REGISTER'}

    prop: StringProperty()

    _PAIRS = {
        "show_hf_opts": "show_hf",
        "show_an_checks": "show_analysis",
        "show_skirt_opts": "show_skirt",
        "show_plate": "show_backing",
        "show_labels_opts": "show_labels",
    }

    def execute(self, context):
        s = _settings(context)
        name = self.prop
        if not name or not hasattr(s, name):
            return {'CANCELLED'}
        val = not bool(getattr(s, name))
        setattr(s, name, val)
        if val:
            block = self._PAIRS.get(name)
            if block:
                setattr(s, block, True)
        return {'FINISHED'}


class DRAFT_OT_label_side(Operator):
    bl_idname = "draft.label_side"
    bl_label = "Сторона надписи"
    bl_options = {'REGISTER', 'UNDO'}
    side: bpy.props.StringProperty(default='N')
    target: bpy.props.StringProperty(default='extruder')

    def execute(self, context):
        s = _settings(context)
        if self.target == 'name':
            s.side_name = self.side
        else:
            s.side_extruder = self.side
        return {'FINISHED'}


class DRAFT_OT_backing(Operator):
    bl_idname = "draft.backing"
    bl_label = "Создать подложку"
    bl_description = ("Двухуровневая подложка: верх 3 мм (шире), низ 4 мм (уже), "
                      "плюс зеркальная надпись по контуру")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        s = _settings(context)
        off = float(s.backing_offset)
        top_th = float(s.backing_thickness)
        bot_th = float(s.backing_bottom_th)
        inset = float(s.backing_bottom_inset)
        dg = context.evaluated_depsgraph_get()
        x0, x1, y0, y1, z0, z1 = _obb_world(obj)
        maxdim = max(x1 - x0, y1 - y0)
        res = min(0.5, max(0.2, maxdim / 700.0))
        mask, gx0, gy0, z0 = _backing_mask(obj, dg, res, off)
        if not mask.any():
            self.report({'ERROR'}, "Силуэт пуст")
            return {'CANCELLED'}
        dist = np.sqrt(_dt2d(mask)) * res
        loops = _backing_loops(dist <= off)
        if not loops:
            self.report({'ERROR'}, "Не удалось построить контур")
            return {'CANCELLED'}
        def _loop_at(level):
            lv = max(0.2, float(level))
            ls = _backing_loops(dist <= lv)
            if not ls:
                return None
            ls.sort(key=len, reverse=True)
            p = np.array([[gx0 + gx * res, gy0 + gy * res]
                          for (gy, gx) in ls[0]], np.float64)
            p = _resample_loop(p, 400)
            return _smooth_loop(p, 2)

        area_top = _pts_area(np.array([[gx0 + gx * res, gy0 + gy * res]
                                       for (gy, gx) in loops[0]], np.float64))
        r_mean = math.sqrt(max(area_top, 1e-6) / math.pi)
        rim = min(float(s.backing_rim), 0.3 * r_mean)
        ins = min(inset, 0.55 * r_mean)
        pts_top = _loop_at(off)
        pts_rim = _loop_at(off - rim)
        pts_step = _loop_at(off - ins)
        pts_step_rim = _loop_at(off - ins - rim)
        if pts_top is not None and pts_rim is not None:
            pts_rim = _align_loop(pts_rim, pts_top)
        if pts_top is not None and pts_step is not None:
            pts_step = _align_loop(pts_step, pts_top)
        if pts_step is not None and pts_step_rim is not None:
            pts_step_rim = _align_loop(pts_step_rim, pts_step)
        if pts_top is None or pts_rim is None or pts_step is None \
                or pts_step_rim is None:
            self.report({'ERROR'}, "Не удалось построить кромку")
            return {'CANCELLED'}

        # чистая топология: ngon, inset-кромка, extrude вниз,
        # уступ внутрь, ещё extrude вниз, нижний ngon + inset
        z_mid = -top_th
        z_bot = -top_th - bot_th
        rings = [
            (pts_top, 0.0),          # A: верхний внешний
            (pts_rim, 0.0),          # B: верхний внутренний (кромка)
            (pts_top, z_mid),        # C: низ верхней плиты
            (pts_step, z_mid),       # D: верх нижней ступени
            (pts_step, z_bot),       # E: низ нижней ступени
            (pts_step_rim, z_bot),   # F: нижняя кромка
        ]
        verts = []
        starts = []
        for pts, zz in rings:
            starts.append(len(verts))
            for p in pts:
                verts.append((float(p[0]), float(p[1]), float(zz)))
        n = len(pts_top)

        def ring_quads(i0, i1):
            for k in range(n):
                k2 = (k + 1) % n
                faces.append([i0 + k, i0 + k2, i1 + k2, i1 + k])

        faces = []
        A, B, C, D, E, F = starts
        ring_quads(A, B)                          # верхняя кромка
        faces.append(list(range(B, B + n)))       # верхний ngon
        ring_quads(A, C)                          # стенка верхней плиты
        ring_quads(C, D)                          # ступенька
        ring_quads(D, E)                          # стенка нижней
        ring_quads(E, F)                          # нижняя кромка
        faces.append(list(range(F + n - 1, F - 1, -1)))  # нижний ngon

        me = bpy.data.meshes.new("Backing")
        me.from_pydata(verts, [], faces)
        me.update()
        bm = bmesh.new()
        bm.from_mesh(me)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bm.to_mesh(me)
        bm.free()
        me.update()

        plate_name = "Backing_%s" % obj.name
        old = bpy.data.objects.get(plate_name)
        if old is not None:
            bpy.data.objects.remove(old, do_unlink=True)
        plate = bpy.data.objects.new(plate_name, me)
        context.scene.collection.objects.link(plate)
        plate.location.z = z0 - 0.005
        try:
            plate["outline_pts"] = [float(v) for p in pts_top
                                    for v in (p[0], p[1])]
        except Exception:
            pass

        # надписи: каждая буква отдельно, жёстко, по касательной к силуэту.
        # Всегда зеркально и заглавными: на силиконе/отливке читается верно.
        texts = []
        if bool(s.backing_label):
            texts.append(("EXTRUDER", s.side_extruder))
        nm = (s.backing_label_text or "").strip().upper()
        if nm:
            texts.append((nm, s.side_name))
        if texts:
            for _o in list(bpy.data.objects):
                if _o.name.startswith("Label_") and \
                        _o.name.endswith("_" + obj.name):
                    bpy.data.objects.remove(_o, do_unlink=True)
            gap = 4.6 if bool(s.gap46) else 3.5
            margin = max(0.0, float(s.label_margin))
            h = max(0.6, gap - 2.0 * margin)
            extr = float(s.backing_label_extrude)
            font = _dim_font()
            ring_r = max(res * 0.5, min(gap * 0.5,
                                        max(res, float(off) * 0.5)))
            bx0, bx1, by0, by1, bz0, bz1 = _obb_world(obj)
            cx = (bx0 + bx1) * 0.5
            cy = (by0 + by1) * 0.5
            # контур для букв: силуэт после «закрытия» узких щелей, чтобы
            # буква не проваливалась в паз между лапами/ногами
            sdf = _label_sdf(mask, dist, res, gap)
            base_pts = None
            try:
                loops_l = _backing_loops(sdf <= ring_r)
            except Exception:
                loops_l = []
            if loops_l:
                loops_l.sort(key=len, reverse=True)
                pp = np.array([[gx0 + gx * res, gy0 + gy * res]
                               for (gy, gx) in loops_l[0]], np.float64)
                if len(pp) > 8:
                    pp = _resample_loop(pp, 720)
                    base_pts = _smooth_loop(pp, 3)
            if base_pts is None:
                base_pts = _ellipse_pts(cx, cy,
                                        (bx1 - bx0) * 0.5 + ring_r,
                                        (by1 - by0) * 0.5 + ring_r, 720)

            def _dist_at(x, y, _d=sdf, _x=gx0, _y=gy0, _r=res):
                fx = (x - _x) / _r
                fy = (y - _y) / _r
                ix = int(math.floor(fx))
                iy = int(math.floor(fy))
                tx = fx - ix
                ty = fy - iy
                h, w = _d.shape
                ix0 = 0 if ix < 0 else (w - 1 if ix >= w else ix)
                iy0 = 0 if iy < 0 else (h - 1 if iy >= h else iy)
                ix1 = min(ix0 + 1, w - 1)
                iy1 = min(iy0 + 1, h - 1)
                a = _d[iy0, ix0] * (1.0 - tx) + _d[iy0, ix1] * tx
                b = _d[iy1, ix0] * (1.0 - tx) + _d[iy1, ix1] * tx
                return float(a * (1.0 - ty) + b * ty)

            zl = bz0 - 0.005 + extr * 0.5
            for txt, side in texts:
                me_l = _label_mesh_on_loop(
                    base_pts, txt, h, extr, font, margin, ring_r, side,
                    True, gap=gap, dist_fn=_dist_at)
                if me_l is None:
                    continue
                name = "Label_%s_%s" % (txt.replace(" ", "_")[:16], obj.name)
                old_l = bpy.data.objects.get(name)
                if old_l is not None:
                    bpy.data.objects.remove(old_l, do_unlink=True)
                lo = bpy.data.objects.new(name, me_l)
                context.scene.collection.objects.link(lo)
                lo.location = (0.0, 0.0, zl)

        self.report({'INFO'},
                    "Подложка %s: верх %.1f, низ %.1f, уступ %.1f%s"
                    % (plate_name, top_th, bot_th, ins,
                       ", надпись" if s.backing_label else ""))
        return {'FINISHED'}


def _dim_font():
    """Montserrat Alternates из системных шрифтов (или Montserrat)."""
    import os
    names = (
        "MontserratAlternates-ExtraBold.ttf",
        "MontserratAlternates-Bold.ttf",
        "MontserratAlternates-Medium.ttf",
        "Montserrat-SemiBold.ttf",
        "Montserrat-Bold.ttf",
        "Montserrat-Regular.ttf",
    )
    roots = []
    la = os.environ.get("LOCALAPPDATA")
    if la:
        roots.append(os.path.join(la, "Microsoft", "Windows", "Fonts"))
    roots.append(os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
    for root in roots:
        for nm in names:
            p = os.path.join(root, nm)
            if not os.path.isfile(p):
                continue
            font = bpy.data.fonts.get(nm)
            if font is None:
                try:
                    font = bpy.data.fonts.load(p)
                except Exception:
                    continue
            return font
    return None


class DRAFT_OT_dimensions(Operator):
    bl_idname = "draft.dimensions"
    bl_label = "Подписать размеры"
    bl_description = ("Создать текстовые подписи Ш/Г/В рядом с моделями "
                      "(значения Blender в метрах, подпись — мм)")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = _settings(context)
        objs = [o for o in context.selected_objects if o.type == 'MESH']
        if not objs and context.active_object and \
                context.active_object.type == 'MESH':
            objs = [context.active_object]
        if not objs:
            self.report({'ERROR'}, "Выделите меш-модели")
            return {'CANCELLED'}
        size = float(s.dim_text_size)

        orange = (1.0, 0.38, 0.0, 1.0)
        mat = bpy.data.materials.get("Brekka_SizeLabel")
        if mat is None:
            mat = bpy.data.materials.new("Brekka_SizeLabel")
            mat.use_nodes = True
        bsdf = mat.node_tree.nodes.get("Principled BSDF")
        if bsdf is not None:
            bsdf.inputs["Base Color"].default_value = orange
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = orange
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = 3.0

        font = _dim_font()
        made = 0
        for ob in objs:
            x0, x1, y0, y1, z0, z1 = _obb_world(ob)
            dx = int(math.ceil(round(x1 - x0, 4)))
            dy = int(math.ceil(round(y1 - y0, 4)))
            dz = int(math.ceil(round(z1 - z0, 4)))
            name = "Size_%s" % ob.name
            old = bpy.data.objects.get(name)
            if old is not None:
                bpy.data.objects.remove(old, do_unlink=True)
            cu = bpy.data.curves.new(name, 'FONT')
            cu.body = "Ш: %d мм\nВ: %d мм\nГ: %d мм" % (dx, dy, dz)
            cu.size = size
            if font is not None:
                cu.font = font
            cu.align_x = 'CENTER'
            cu.align_y = 'BOTTOM'
            cu.materials.append(mat)
            txt = bpy.data.objects.new(name, cu)
            txt.location = ((x0 + x1) * 0.5, y1 + size * 1.1 + 1.0, z0 + 0.02)
            context.scene.collection.objects.link(txt)
            txt.parent = ob
            txt.matrix_parent_inverse = ob.matrix_world.inverted()
            made += 1
        self.report({'INFO'}, "Подписано моделей: %d" % made)
        return {'FINISHED'}


def _boundary_loops_any(objs):
    loops = list(_boundary_loops_mesh([o for o in objs if o.type == 'MESH']))
    for o in objs:
        if o.type != 'CURVE':
            continue
        for sp in o.data.splines:
            if sp.type == 'POLY':
                pts = [o.matrix_world @ p.co.xyz for p in sp.points]
            else:
                pts = [o.matrix_world @ p.co for p in sp.bezier_points]
            if len(pts) > 3:
                loops.append(pts)
    return loops


def _boundary_loops_mesh(objs):
    """Замкнутые границы (рёбра с одной гранью) в мировых координатах."""
    loops = []
    for ob in objs:
        me = ob.data
        bm = bmesh.new()
        bm.from_mesh(me)
        bm.verts.ensure_lookup_table()
        edges = [e for e in bm.edges if len(e.link_faces) <= 1]
        if not edges:
            bm.free()
            continue
        adj = {}
        for e in edges:
            a, b = e.verts[0].index, e.verts[1].index
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        used = set()
        for e in edges:
            a, b = e.verts[0].index, e.verts[1].index
            if (a, b) in used:
                continue
            loop = [a, b]
            used.add((a, b))
            used.add((b, a))
            prev, cur = a, b
            while True:
                nxt = None
                for c in adj.get(cur, ()):
                    if c != prev and (cur, c) not in used:
                        nxt = c
                        break
                if nxt is None:
                    break
                used.add((cur, nxt))
                used.add((nxt, cur))
                loop.append(nxt)
                prev, cur = cur, nxt
                if cur == a:
                    break
            if len(loop) > 3:
                if loop[-1] == loop[0]:
                    loop = loop[:-1]
                pts = [ob.matrix_world @ bm.verts[i].co for i in loop]
                loops.append(pts)
        bm.free()
    return loops


def _circle_info(pts):
    n = len(pts)
    if not n:
        return 0.0, 0.0, 0.0, 1.0
    cx = sum(p.x for p in pts) / n
    cy = sum(p.y for p in pts) / n
    rs = [math.hypot(p.x - cx, p.y - cy) for p in pts]
    mean = sum(rs) / n
    if mean <= 1e-6:
        return cx, cy, 0.0, 1.0
    dev = (sum((r - mean) ** 2 for r in rs) / n) ** 0.5
    return cx, cy, mean, dev / mean


STROKE_FONT = {
    'A': [[(0, 0), (2, 6), (4, 0)], [(0.8, 2.2), (3.2, 2.2)]],
    'B': [[(0, 0), (0, 6), (2.6, 6), (3.6, 5), (2.6, 3.5), (0.6, 3.5)],
          [(2.6, 3.5), (4, 2.5), (3, 0), (0, 0)]],
    'C': [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1)]],
    'D': [[(0, 0), (0, 6), (2, 6), (4, 4), (4, 2), (2, 0), (0, 0)]],
    'E': [[(4, 6), (0, 6), (0, 0), (4, 0)], [(0, 3), (3, 3)]],
    'F': [[(4, 6), (0, 6), (0, 0)], [(0, 3), (3, 3)]],
    'G': [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1),
           (4, 3), (2.5, 3)]],
    'H': [[(0, 0), (0, 6)], [(4, 0), (4, 6)], [(0, 3), (4, 3)]],
    'I': [[(1, 0), (3, 0)], [(2, 0), (2, 6)], [(1, 6), (3, 6)]],
    'J': [[(4, 6), (4, 1), (3, 0), (1, 0), (0, 1)]],
    'K': [[(0, 0), (0, 6)], [(4, 6), (0, 2.5)], [(1.5, 3.6), (4, 0)]],
    'L': [[(0, 6), (0, 0), (4, 0)]],
    'M': [[(0, 0), (0, 6), (2, 3.5), (4, 6), (4, 0)]],
    'N': [[(0, 0), (0, 6), (4, 0), (4, 6)]],
    'O': [[(0, 1), (1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5),
           (0, 1)]],
    'P': [[(0, 0), (0, 6), (3, 6), (4, 5), (3, 3.5), (0, 3.5)]],
    'Q': [[(0, 1), (1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5),
           (0, 1)], [(2.5, 1.5), (4, 0)]],
    'R': [[(0, 0), (0, 6), (3, 6), (4, 5), (3, 3.5), (0, 3.5)],
          [(2, 3.5), (4, 0)]],
    'S': [[(4, 5.5), (3, 6), (1, 6), (0, 5), (0, 4), (1, 3), (3, 3), (4, 2),
           (4, 1), (3, 0), (1, 0), (0, 0.5)]],
    'T': [[(0, 6), (4, 6)], [(2, 6), (2, 0)]],
    'U': [[(0, 6), (0, 1), (1, 0), (3, 0), (4, 1), (4, 6)]],
    'V': [[(0, 6), (2, 0), (4, 6)]],
    'W': [[(0, 6), (1, 0), (2, 3), (3, 0), (4, 6)]],
    'X': [[(0, 6), (4, 0)], [(0, 0), (4, 6)]],
    'Y': [[(0, 6), (2, 3), (4, 6)], [(2, 3), (2, 0)]],
    'Z': [[(0, 6), (4, 6), (0, 0), (4, 0)]],
    '0': [[(0, 1), (1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5),
           (0, 1)]],
    '1': [[(1, 5), (2, 6), (2, 0)], [(1, 0), (3, 0)]],
    '2': [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (0, 0), (4, 0)]],
    '3': [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (3, 3), (2, 3)],
          [(3, 3), (4, 2), (4, 1), (3, 0), (1, 0), (0, 0.5)]],
    '4': [[(3, 0), (3, 6), (0, 2), (4, 2)]],
    '5': [[(4, 6), (0, 6), (0, 3.5), (3, 3.5), (4, 2.5), (4, 1), (3, 0),
           (1, 0), (0, 0.5)]],
    '6': [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1),
           (4, 2.5), (3, 3.5), (0, 3.5)]],
    '7': [[(0, 6), (4, 6), (1.5, 0)]],
    '8': [[(0, 1), (1, 0), (3, 0), (4, 1), (4, 2), (3, 3), (1, 3), (0, 2),
           (0, 1)],
          [(1, 3), (0, 4), (0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (3, 3)]],
    '9': [[(4, 3.5), (1, 3.5), (0, 4.5), (0, 5), (1, 6), (3, 6), (4, 5),
           (4, 1), (3, 0), (1, 0), (0, 0.5)]],
    '/': [[(0, 0), (4, 6)]],
    '-': [[(0.5, 3), (3.5, 3)]],
    '.': [[(1.8, 0), (2.2, 0), (2.2, 0.5), (1.8, 0.5), (1.8, 0)]],
    ' ': [],
    'А': [[(0, 0), (2, 6), (4, 0)], [(0.8, 2.2), (3.2, 2.2)]],
    'Б': [[(0, 0), (0, 6), (4, 6)], [(0, 3), (3, 3), (4, 2), (4, 1), (3, 0),
           (0, 0)]],
    'В': [[(0, 0), (0, 6), (3, 6), (4, 5), (3, 3.5), (0, 3.5)],
          [(3, 3.5), (4, 2.5), (3, 0), (0, 0)]],
    'Г': [[(0, 0), (0, 6), (4, 6)]],
    'Д': [[(0, 2), (1, 0), (3, 0), (4, 2)], [(1, 0), (1, 6), (3, 6), (3, 0)],
          [(0, 2), (4, 2)]],
    'Е': [[(4, 6), (0, 6), (0, 0), (4, 0)], [(0, 3), (3, 3)]],
    'Ё': [[(4, 6), (0, 6), (0, 0), (4, 0)], [(0, 3), (3, 3)],
          [(1, 6.8), (1, 7.2)], [(3, 6.8), (3, 7.2)]],
    'Ж': [[(2, 0), (2, 6)], [(0, 6), (2, 3)], [(0, 0), (2, 3)],
          [(4, 6), (2, 3)], [(4, 0), (2, 3)]],
    'З': [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 4), (3, 3), (2, 3)],
          [(3, 3), (4, 2), (4, 1), (3, 0), (1, 0), (0, 0.5)]],
    'И': [[(0, 0), (0, 6), (4, 0), (4, 6)]],
    'Й': [[(0, 0), (0, 6), (4, 0), (4, 6)], [(1.5, 6.8), (2, 7.3), (2.5, 6.8)]],
    'К': [[(0, 0), (0, 6)], [(4, 6), (0, 2.5)], [(1.5, 3.6), (4, 0)]],
    'Л': [[(0, 0), (1, 6), (3, 6), (4, 0)]],
    'М': [[(0, 0), (0, 6), (2, 3.5), (4, 6), (4, 0)]],
    'Н': [[(0, 0), (0, 6)], [(4, 0), (4, 6)], [(0, 3), (4, 3)]],
    'О': [[(0, 1), (1, 0), (3, 0), (4, 1), (4, 5), (3, 6), (1, 6), (0, 5),
           (0, 1)]],
    'П': [[(0, 0), (0, 6), (4, 6), (4, 0)]],
    'Р': [[(0, 0), (0, 6), (3, 6), (4, 5), (3, 3.5), (0, 3.5)]],
    'С': [[(4, 5), (3, 6), (1, 6), (0, 5), (0, 1), (1, 0), (3, 0), (4, 1)]],
    'Т': [[(0, 6), (4, 6)], [(2, 6), (2, 0)]],
    'У': [[(0, 6), (2, 3), (4, 6)], [(2, 3), (2, 0)]],
    'Ф': [[(2, 0), (2, 6)], [(1, 2), (3, 2), (3, 4), (1, 4), (1, 2)]],
    'Х': [[(0, 6), (4, 0)], [(0, 0), (4, 6)]],
    'Ц': [[(0, 6), (0, 0), (3, 0), (3, 6)], [(3, 0), (4, -1)]],
    'Ч': [[(0, 6), (0, 3), (3, 3)], [(3, 6), (3, 0)]],
    'Ш': [[(0, 6), (0, 0), (4, 0), (4, 6)], [(2, 0), (2, 6)]],
    'Щ': [[(0, 6), (0, 0), (4, 0), (4, 6)], [(2, 0), (2, 6)],
          [(4, 0), (5, -1)]],
    'Ъ': [[(0, 6), (0, 3), (3, 3), (4, 2.5), (4, 0.5), (3, 0), (0, 0)],
          [(1, 3), (1, 0)]],
    'Ы': [[(0, 6), (0, 0), (2, 0), (2, 6)], [(4, 6), (4, 0)]],
    'Ь': [[(0, 6), (0, 0), (3, 0), (4, 1), (3, 2.5), (0, 2.5)]],
    'Э': [[(0, 5), (1, 6), (3, 6), (4, 5), (4, 1), (3, 0), (1, 0), (0, 1)],
          [(1, 3), (3, 3)]],
    'Ю': [[(0, 6), (0, 0)],
          [(4, 1), (3, 0), (2, 1), (2, 5), (3, 6), (4, 5), (4, 1)],
          [(0, 3), (2, 3)]],
    'Я': [[(4, 0), (4, 6), (1, 6), (0, 5), (1, 3.5), (4, 3.5)],
          [(1, 3.5), (0, 0)]],
}


def _stroke_text(text, size=10.0):
    """Однолинейный штриховой шрифт: список открытых полилиний."""
    scale = size / 6.0
    adv = 5.0
    out = []
    pen = 0.0
    for ch in text.upper():
        if ch == ' ':
            pen += adv
            continue
        strokes = STROKE_FONT.get(ch)
        if not strokes:
            pen += adv
            continue
        for st in strokes:
            out.append([Vector(((x + pen) * scale, y * scale, 0.0))
                        for (x, y) in st])
        pen += adv
    xs = [p.x for s in out for p in s]
    if xs:
        cx = (min(xs) + max(xs)) * 0.5
        for s in out:
            for p in s:
                p.x -= cx
    return out


def _glyph_loops(text, font, size=10.0):
    """Контуры букв (рёбра с одной гранью) в локальных координатах."""
    cu = bpy.data.curves.new("_bk_text", 'FONT')
    cu.body = text
    cu.size = size
    cu.align_x = 'CENTER'
    cu.align_y = 'BOTTOM'
    if font is not None:
        cu.font = font
    ob = bpy.data.objects.new("_bk_text", cu)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    ev = ob.evaluated_get(dg)
    me = bpy.data.meshes.new_from_object(ev)
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.verts.ensure_lookup_table()
    edges = [e for e in bm.edges if e.is_boundary]
    loops = []
    if edges:
        adj = {}
        for e in edges:
            a, b = e.verts[0].index, e.verts[1].index
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        used = set()
        for e in edges:
            a, b = e.verts[0].index, e.verts[1].index
            if (a, b) in used:
                continue
            loop = [a, b]
            used.add((a, b))
            used.add((b, a))
            prev, cur = a, b
            while True:
                nxt = None
                for c in adj.get(cur, ()):
                    if c != prev and (cur, c) not in used:
                        nxt = c
                        break
                if nxt is None:
                    break
                used.add((cur, nxt))
                used.add((nxt, cur))
                loop.append(nxt)
                prev, cur = cur, nxt
                if cur == a:
                    break
            if len(loop) > 2:
                loops.append([bm.verts[i].co.copy() for i in loop])
    bm.free()
    bpy.data.objects.remove(ob, do_unlink=True)
    bpy.data.curves.remove(cu)
    bpy.data.meshes.remove(me)
    return loops


def _poly_area(pts):
    s = 0.0
    n = len(pts)
    for i in range(n):
        p = pts[i]
        q = pts[(i + 1) % n]
        s += p.x * q.y - q.x * p.y
    return abs(s) * 0.5


def _bbox_pts(pts):
    xs = [p.x for p in pts]
    ys = [p.y for p in pts]
    return min(xs), max(xs), min(ys), max(ys)


def _fill_ratio(pts):
    x0, x1, y0, y1 = _bbox_pts(pts)
    box = (x1 - x0) * (y1 - y0)
    return (_poly_area(pts) / box) if box > 1e-9 else 0.0


class DRAFT_OT_engrave(Operator):
    bl_idname = "draft.engrave"
    bl_label = "Создать надпись"
    bl_description = ("Текст по центру между двумя контурами (круг/эллипс или "
                      "квадрат). Однополосный штриховой шрифт: фреза идёт по "
                      "одной линии, гравировка быстрая")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = _settings(context)
        objs = [o for o in context.selected_objects
                if o.type in ('MESH', 'CURVE')]
        if not objs:
            self.report({'ERROR'},
                        "Выделите рамку (меш или кривая с двумя контурами)")
            return {'CANCELLED'}
        text = (s.engrave_text or "").strip()
        if not text:
            self.report({'ERROR'}, "Введите текст")
            return {'CANCELLED'}
        loops = _boundary_loops_any(objs)
        loops.sort(key=_poly_area, reverse=True)
        if len(loops) < 2:
            self.report({'ERROR'},
                        "Нужны два замкнутых контура (две линии; можно без граней)")
            return {'CANCELLED'}
        outer, inner = loops[0], loops[1]

        # однополосный штриховой шрифт (открытые линии, без заливки)
        glyphs = _stroke_text(text, 10.0)
        if not glyphs:
            self.report({'ERROR'}, "Не удалось получить штрихи шрифта")
            return {'CANCELLED'}
        xs = [p.x for g in glyphs for p in g]
        ys = [p.y for g in glyphs for p in g]
        tx0, tx1 = min(xs), max(xs)
        ty0, ty1 = min(ys), max(ys)
        tw, th = tx1 - tx0, ty1 - ty0
        tcx, tcy = (tx0 + tx1) * 0.5, (ty0 + ty1) * 0.5
        z = min(p.z for p in outer)

        ox0, ox1, oy0, oy1 = _bbox_pts(outer)
        ix0, ix1, iy0, iy1 = _bbox_pts(inner)
        cx = (ox0 + ox1) * 0.5
        cy = (oy0 + oy1) * 0.5
        a_out = (ox1 - ox0) * 0.5
        b_out = (oy1 - oy0) * 0.5
        a_in = (ix1 - ix0) * 0.5
        b_in = (iy1 - iy0) * 0.5

        fill_o = _fill_ratio(outer)
        fill_i = _fill_ratio(inner)
        square = fill_o > 0.92 and fill_i > 0.92
        roundish = (not square) and len(outer) >= 16 and len(inner) >= 16

        out = []
        if roundish:
            # эллипс/круг: текст по дуге, между контурами
            band = min(a_out - a_in, b_out - b_in)
            if band <= 0.2:
                self.report({'ERROR'}, "Слишком узкая полоса между контурами")
                return {'CANCELLED'}
            a_mid = (a_out + a_in) * 0.5
            b_mid = (b_out + b_in) * 0.5
            r_mean = (a_mid + b_mid) * 0.5
            scl = (band * 0.55 / th) if th > 0 else 1.0
            arc = r_mean * 2.0 * 0.9
            if tw * scl > arc:
                scl = arc / tw
            for g in glyphs:
                loop = []
                for p in g:
                    x = (p.x - tcx) * scl
                    y = (p.y - tcy) * scl
                    t = math.pi * 0.5 - x / r_mean
                    rr = 1.0 + (y / b_mid if b_mid > 1e-6 else 0.0)
                    loop.append(Vector((cx + a_mid * rr * math.cos(t),
                                        cy + b_mid * rr * math.sin(t), z)))
                out.append(loop)
        elif square:
            # квадрат/прямоугольник: прямая надпись в верхней полосе
            band = oy1 - iy1
            if band <= 0.2:
                band = abs(oy1 - iy1)
            if band <= 0.2:
                self.report({'ERROR'}, "Не нашёл полосу между линиями")
                return {'CANCELLED'}
            scl = (band * 0.55 / th) if th > 0 else 1.0
            maxw = (ox1 - ox0) * 0.8
            if tw * scl > maxw:
                scl = maxw / tw
            ccx = (ox0 + ox1) * 0.5
            ccy = (iy1 + oy1) * 0.5
            for g in glyphs:
                loop = []
                for p in g:
                    loop.append(Vector((ccx + (p.x - tcx) * scl,
                                        ccy + (p.y - tcy) * scl, z)))
                out.append(loop)
        else:
            # полигон (треугольник и т.п.): горизонтальный текст в полосе
            # у самого верхнего ребра (без наклона)
            best = None
            for i in range(len(outer)):
                p = outer[i]
                q = outer[(i + 1) % len(outer)]
                ln0 = (q - p).length
                if ln0 < 1e-6:
                    continue
                mid_y = (p.y + q.y) * 0.5
                cand = (mid_y, ln0, p, q)
                if best is None or mid_y > best[0] or \
                        (abs(mid_y - best[0]) < 1e-9 and ln0 > best[1]):
                    best = cand
            if best is None:
                self.report({'ERROR'}, "Не нашёл ребро рамки")
                return {'CANCELLED'}
            my, ln, p, q = best
            mx = (p.x + q.x) * 0.5
            y_in = None
            for i in range(len(inner)):
                a2 = inner[i]
                b2 = inner[(i + 1) % len(inner)]
                if (a2.x - mx) * (b2.x - mx) <= 0 and abs(b2.x - a2.x) > 1e-9:
                    t = (mx - a2.x) / (b2.x - a2.x)
                    yy = a2.y + (b2.y - a2.y) * t
                    y_in = yy if y_in is None else max(y_in, yy)
            if y_in is None:
                y_in = max(pt.y for pt in inner)
            band = my - y_in
            if band <= 0.2:
                band = oy1 - iy1
            if band <= 0.2:
                self.report({'ERROR'}, "Не нашёл полосу между линиями")
                return {'CANCELLED'}
            scl = (band * 0.55 / th) if th > 0 else 1.0
            maxw = ln * 0.8
            if tw * scl > maxw:
                scl = maxw / tw
            ccx = mx
            ccy = (my + y_in) * 0.5
            for g in glyphs:
                loop = []
                for pt in g:
                    x = (pt.x - tcx) * scl
                    y = (pt.y - tcy) * scl
                    loop.append(Vector((ccx + x, ccy + y, z)))
                out.append(loop)

        name = "Engrave_%s" % objs[0].name
        old = bpy.data.objects.get(name)
        if old is not None:
            bpy.data.objects.remove(old, do_unlink=True)
        cu = bpy.data.curves.new(name, 'CURVE')
        cu.dimensions = '3D'
        for loop in out:
            if len(loop) < 2:
                continue
            sp = cu.splines.new('POLY')
            sp.points.add(len(loop) - 1)
            for i, p in enumerate(loop):
                sp.points[i].co = (p.x, p.y, p.z, 1.0)
        ob = bpy.data.objects.new(name, cu)
        context.scene.collection.objects.link(ob)
        mode = "дуга" if roundish else "прямая"
        self.report({'INFO'}, "Надпись %s: линий %d (%s)"
                    % (name, len(out), mode))
        return {'FINISHED'}


def _offset_pts(pts, d):
    n = len(pts)
    if n < 3 or abs(d) < 1e-9:
        return pts
    area = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    sign = 1.0 if area > 0 else -1.0
    out = np.empty_like(pts)
    for i in range(n):
        x, y = pts[i]
        ax, ay = pts[(i - 1) % n]
        bx, by = pts[(i + 1) % n]
        tx, ty = bx - ax, by - ay
        ln = math.hypot(tx, ty) or 1.0
        tx, ty = tx / ln, ty / ln
        nx, ny = sign * ty, -sign * tx
        out[i] = (x + nx * d, y + ny * d)
    return out


def _offset_loop(pts, d):
    """Сместить замкнутый контур наружу на d (по нормалям)."""
    n = len(pts)
    if n < 3 or abs(d) < 1e-9:
        return pts
    area = 0.0
    for i in range(n):
        p = pts[i]
        q = pts[(i + 1) % n]
        area += p.x * q.y - q.x * p.y
    sign = 1.0 if area > 0 else -1.0
    out = []
    for i in range(n):
        p = pts[i]
        a = pts[(i - 1) % n]
        b = pts[(i + 1) % n]
        tx, ty = b.x - a.x, b.y - a.y
        ln = math.hypot(tx, ty) or 1.0
        tx, ty = tx / ln, ty / ln
        nx, ny = sign * ty, -sign * tx
        out.append(Vector((p.x + nx * d, p.y + ny * d, p.z)))
    return out


def _bottom_section_loops(obj):
    """Контур нижней части модели: сечение на 1% высоты над низом.
    Так берётся силуэт уже имеющейся «подложки»/базы модели."""
    me = obj.data
    if not len(me.vertices):
        return []
    bm = bmesh.new()
    bm.from_mesh(me)
    try:
        zs = [v.co.z for v in bm.verts]
        zmin, zmax = min(zs), max(zs)
        zcut = zmin + min(0.1, max(0.02, (zmax - zmin) * 0.02))
        geom = list(bm.verts) + list(bm.edges) + list(bm.faces)
        bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0.0, 0.0, zcut),
                               plane_no=(0.0, 0.0, 1.0),
                               clear_inner=False, clear_outer=False)
        edges = [e for e in bm.edges
                 if abs(e.verts[0].co.z - zcut) < 1e-4 and
                 abs(e.verts[1].co.z - zcut) < 1e-4]
        if not edges:
            return []
        adj = {}
        for e in edges:
            a, b = e.verts
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
        used = set()
        loops = []
        mw = obj.matrix_world
        for e in edges:
            a, b = e.verts
            k0 = frozenset((a, b))
            if k0 in used:
                continue
            loop = [a, b]
            used.add(k0)
            prev, cur = a, b
            while True:
                nxt = None
                for c in adj.get(cur, ()):
                    if c is prev:
                        continue
                    k2 = frozenset((cur, c))
                    if k2 in used:
                        continue
                    nxt = c
                    used.add(k2)
                    break
                if nxt is None:
                    break
                loop.append(nxt)
                prev, cur = cur, nxt
                if cur is a:
                    break
            if len(loop) > 3:
                if loop[-1] is loop[0]:
                    loop.pop()
                loops.append([mw @ v.co for v in loop])
        loops.sort(key=lambda pts: len(pts), reverse=True)
        return loops
    finally:
        bm.free()


class DRAFT_OT_outline(Operator):
    bl_idname = "draft.outline"
    bl_label = "Контур площадки"
    bl_description = ("Отдельная утилита: контур нижней площадки (плиты) по "
                      "силуэту модели. Не зависит от подложки")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        s = _settings(context)
        objs = [o for o in context.selected_objects if o.type == 'MESH'
                and not o.name.startswith("Backing_")]
        if not objs and context.active_object is not None and \
                context.active_object.type == 'MESH' and \
                not context.active_object.name.startswith("Backing_"):
            objs = [context.active_object]
        if not objs:
            self.report({'ERROR'}, "Выделите модель")
            return {'CANCELLED'}
        off = max(0.0, float(s.platform_offset))
        if s.platform_step == 'BOT':
            off = max(0.0, off - float(s.platform_inset))
        n_pts = max(20, int(s.outline_points))
        dg = context.evaluated_depsgraph_get()
        made = 0
        for ob in objs:
            x0, x1, y0, y1, z0, z1 = _obb_world(ob)
            maxdim = max(x1 - x0, y1 - y0)
            res = min(0.5, max(0.2, maxdim / 700.0))
            lv = max(res * 0.5, off)
            mask, gx0, gy0, mz0 = _backing_mask(ob, dg, res, lv)
            if not mask.any():
                continue
            dist = np.sqrt(_dt2d(mask)) * res
            loops = _backing_loops(dist <= lv)
            if not loops:
                continue
            loops.sort(key=len, reverse=True)
            pts = np.array([[gx0 + gx * res, gy0 + gy * res]
                            for (gy, gx) in loops[0]], np.float64)
            pts = _resample_loop(pts, n_pts)
            pts = _smooth_loop(pts, 2)
            name = "Outline_%s" % ob.name
            old = bpy.data.objects.get(name)
            if old is not None:
                bpy.data.objects.remove(old, do_unlink=True)
            cu = bpy.data.curves.new(name, 'CURVE')
            cu.dimensions = '3D'
            sp = cu.splines.new('POLY')
            sp.points.add(len(pts) - 1)
            zc = mz0 + 0.01
            for i in range(len(pts)):
                sp.points[i].co = (float(pts[i][0]), float(pts[i][1]),
                                   zc, 1.0)
            sp.use_cyclic_u = True
            cobj = bpy.data.objects.new(name, cu)
            context.scene.collection.objects.link(cobj)
            made += 1
        if not made:
            self.report({'ERROR'}, "Не удалось построить контур площадки")
            return {'CANCELLED'}
        self.report({'INFO'}, "Контуров площадки: %d" % made)
        return {'FINISHED'}


class DRAFT_OT_skirt_grow(Operator):
    bl_idname = "draft.skirt_grow"
    bl_label = "Наростить юбку"
    bl_description = "Опустить спинку модели вниз на заданную величину (жертвенная юбка)"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = _settings(context)
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        depth = float(settings.hf_base_extend)
        if depth <= 0:
            self.report({'ERROR'}, "Задайте «Удлинить дно» больше нуля")
            return {'CANCELLED'}
        try:
            result = _grow_skirt(obj, depth)
        except Exception as ex:
            self.report({'ERROR'}, "Юбка не наросла: %s" % ex)
            return {'CANCELLED'}
        if result is None:
            self.report({'WARNING'},
                        "Не нашёл плоскую спинку на самом низу — наращивать некуда")
            return {'CANCELLED'}
        n, z_back = result
        self.report({'INFO'},
                    "Юбка %.2f нарощена (спинка z=%.2f, %d вершин). "
                    "Срезать булеаном на %.2f выше нового низа." %
                    (depth, z_back, n, depth))
        return {'FINISHED'}


class DRAFT_OT_skirt_rebuild(Operator):
    bl_idname = "draft.skirt_rebuild"
    bl_label = "Пересчитать юбку"
    bl_description = ("Выделить все нижние точки в пределах юбки и покрасить их синим")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = _settings(context)
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        me = obj.data
        if len(me.vertices) == 0:
            self.report({'ERROR'}, "В модели нет вершин")
            return {'CANCELLED'}
        depth = float(settings.hf_base_extend)
        if depth <= 0:
            self.report({'ERROR'}, "Задайте «Удлинить дно» больше нуля")
            return {'CANCELLED'}

        selected, zmin = _skirt_band_verts(obj, depth)
        band = zmin + depth

        # выделяем нижние точки (видно в Edit Mode)
        mask = np.zeros(len(me.vertices), np.int32)
        mask[selected] = 1
        me.vertices.foreach_set("select", mask)
        me.update()
        obj[SKIRT_EXT] = depth

        # пересчитываем раскраску: низ станет синим
        try:
            _recolor_analysis(obj, settings, context)
        except Exception as ex:
            self.report({'ERROR'}, "Раскраска не удалась: %s" % ex)
            return {'CANCELLED'}

        self.report({'INFO'},
                    "Юбка %.2f: выделено %d вершин ниже z=%.2f — они синие." %
                    (depth, len(selected), band))
        return {'FINISHED'}


class DRAFT_OT_remesh_target(Operator):
    bl_idname = "draft.remesh_target"
    bl_label = "Ремешнуть до цели"
    bl_description = ("Воксельный ремеш (как в самом Blender) до примерно "
                      "заданного числа вершин. Воксель подбирается пробой на "
                      "копии, сама модель ремешится один раз — без потери "
                      "мелких углублений повторными проходами")
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = _settings(context)
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        target = int(settings.remesh_target) * 1_000_000
        mode = obj.mode
        if mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        me = obj.data
        area = 0.0
        for p in me.polygons:
            area += p.area
        if area <= 1e-9:
            self.report({'ERROR'}, "Пустая сетка")
            return {'CANCELLED'}
        # 1) грубая проба на копии: считаем воксель для нужного числа вершин
        probe_me = me.copy()
        probe = bpy.data.objects.new("_draft_probe", probe_me)
        context.scene.collection.objects.link(probe)
        s_probe = max(0.004, math.sqrt(area / 150000.0))
        sel_save = list(context.selected_objects)
        act_save = context.view_layer.objects.active
        size = s_probe
        try:
            bpy.ops.object.select_all(action='DESELECT')
            probe.select_set(True)
            context.view_layer.objects.active = probe
            probe_me.remesh_voxel_size = s_probe
            probe_me.remesh_voxel_adaptivity = 0.0
            bpy.ops.object.voxel_remesh()
            n_probe = len(probe.data.vertices)
            if n_probe > 0:
                size = s_probe * math.sqrt(float(n_probe) / target)
        except Exception:
            size = float(me.remesh_voxel_size) or 0.5
        finally:
            bpy.data.objects.remove(probe, do_unlink=True)
            if probe_me.users == 0:
                bpy.data.meshes.remove(probe_me)
            for o in sel_save:
                o.select_set(True)
            context.view_layer.objects.active = act_save
        size = min(max(size, 0.004), 2.0)
        # 2) сама модель: ровно один проход от исходной сетки
        src = me.copy()
        src.name = me.name + "_src"
        try:
            bpy.ops.object.select_all(action='DESELECT')
            obj.select_set(True)
            context.view_layer.objects.active = obj
            for _ in range(2):
                obj.data.remesh_voxel_size = size
                obj.data.remesh_voxel_adaptivity = 0.0
                bpy.ops.object.voxel_remesh()
                count = len(obj.data.vertices)
                if count <= 0:
                    break
                if abs(count - target) <= 0.20 * target:
                    break
                size = min(max(size * math.sqrt(count / target), 0.004),
                           2.0)
                old = obj.data
                obj.data = src.copy()
                if old.users == 0:
                    bpy.data.meshes.remove(old)
        except Exception as ex:
            self.report({'ERROR'}, "Ремеш не удался: %s" % ex)
            return {'CANCELLED'}
        finally:
            if src.users == 0:
                bpy.data.meshes.remove(src)
            if mode != 'OBJECT':
                bpy.ops.object.mode_set(mode=mode)
        after = len(obj.data.vertices)
        self.report({'INFO'},
                    "Ремеш до %d млн: получилось %d вершин (воксель %.3f)." %
                    (int(settings.remesh_target), after,
                     float(obj.data.remesh_voxel_size)))
        return {'FINISHED'}


class DRAFT_OT_simplify(Operator):
    bl_idname = "draft.simplify"
    bl_label = "Упростить"
    bl_description = "Упростить модель до заданного числа вершин модификатором Decimate"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        settings = _settings(context)
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        me = obj.data
        before = len(me.vertices)
        target = int(float(settings.simplify_target) * 1_000_000)
        if before <= target:
            self.report({'INFO'}, "Уже %d вершин — упрощать не нужно." % before)
            return {'FINISHED'}
        mode = obj.mode
        if mode != 'OBJECT':
            bpy.ops.object.mode_set(mode='OBJECT')
        mod = obj.modifiers.new("Draft Simplify", 'DECIMATE')
        mod.decimate_type = 'COLLAPSE'
        mod.ratio = max(0.01, target / before)
        mod.use_collapse_triangulate = True
        try:
            bpy.ops.object.modifier_apply(modifier=mod.name)
        except Exception as ex:
            obj.modifiers.remove(mod)
            self.report({'ERROR'}, "Упрощение не удалось: %s" % ex)
            return {'CANCELLED'}
        finally:
            if mode != 'OBJECT':
                bpy.ops.object.mode_set(mode=mode)
        after = len(obj.data.vertices)
        self.report({'INFO'},
                    "Упрощено: %d -> %d вершин. Анализ стоит перезапустить." %
                    (before, after))
        return {'FINISHED'}


class DRAFT_OT_smooth_red(Operator):
    bl_idname = "draft.smooth_red"
    bl_label = "Сгладить красные"
    bl_description = "Сгладить вершины красных граней (аналог прохода Smooth); при ухудшении откатывает"
    bl_options = {'REGISTER', 'UNDO'}

    def _smooth_all(self, obj, me, context):
        """Мягкий проход по всей модели, кроме дна: убирает «прыщи» после
        децимации, когда помеченных граней нет."""
        was_sculpt = obj.mode == 'SCULPT'
        saved = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", saved)
        co = saved.reshape(-1, 3)
        zmin = float(co[:, 2].min())
        idx = np.nonzero(co[:, 2] > zmin + 1e-3)[0]
        if not len(idx):
            self.report({'INFO'}, "Сглаживать нечего")
            return {'FINISHED'}
        nor0 = _mesh_face_normals(me)
        total_area = float(_mesh_face_areas(me).sum())
        if was_sculpt:
            bpy.ops.object.mode_set(mode='OBJECT')
        flips = None
        try:
            for attempt, factor in enumerate((0.5, 0.3, 0.15)):
                if attempt:
                    me.vertices.foreach_set("co", saved)
                    me.update()
                _laplacian_smooth(me, idx, factor, clamp=0.6)
                nor1 = _mesh_face_normals(me)
                area1 = _mesh_face_areas(me)
                flips = np.einsum('ij,ij->i', nor0, nor1) < 0.0
                if float(area1[flips].sum()) <= max(total_area * 1e-4, 1e-9):
                    break
            else:
                me.vertices.foreach_set("co", saved)
                me.update()
                self.report({'ERROR'},
                            "Сглаживание отменилось: грани выворачиваются")
                return {'CANCELLED'}
            bad = np.nonzero(flips)[0]
            if len(bad):
                bm = bmesh.new()
                try:
                    bm.from_mesh(me)
                    bm.faces.ensure_lookup_table()
                    nf = len(bm.faces)
                    bmesh.ops.reverse_faces(
                        bm, faces=[bm.faces[int(i)] for i in bad if i < nf])
                    bm.to_mesh(me)
                finally:
                    bm.free()
            me.update()
        finally:
            if was_sculpt and obj.mode != 'SCULPT':
                bpy.ops.object.mode_set(mode='SCULPT')
        self.report({'INFO'},
                    "Помеченных граней нет — мягко сгладил всю модель "
                    "(можно повторить или отменить Ctrl+Z)")
        return {'FINISHED'}

    def execute(self, context):
        settings = _settings(context)
        obj = _mesh_target(self, context)
        if obj is None:
            return {'CANCELLED'}
        me = obj.data
        attr = me.color_attributes.get(ANALYSIS_ATTR)
        if attr is None:
            self.report({'ERROR'}, "Сначала нажмите «Показать/обновить»")
            return {'CANCELLED'}

        n_polys = len(me.polygons)
        # атрибут может быть и в домене вершин (POINT), и старый угловой (CORNER)
        n_data = len(attr.data)
        cols = np.empty(n_data * 4, np.float32)
        attr.data.foreach_get("color", cols)
        cols = cols.reshape(-1, 4)
        is_red = (cols[:, 0] > 0.8) & (cols[:, 1] < 0.2) & (cols[:, 2] < 0.2)
        if not is_red.any():
            # помеченных нет (например, после децимации остались «прыщи») —
            # мягко проходим по всей модели, кроме дна
            return self._smooth_all(obj, me, context)

        if attr.domain == 'POINT':
            red_verts = np.nonzero(is_red)[0]
        else:
            loop_verts = np.empty(len(me.loops), np.int32)
            me.loops.foreach_get("vertex_index", loop_verts)
            red_verts = np.unique(loop_verts[is_red])

        # считаем красные ГРАНИ по кэшу анализа (та же единица, что и после)
        state = _analysis_state
        if state.get('obj') == obj.name and \
                len(state.get('face_colors', ())) == n_polys:
            fc = state['face_colors']
            red_before = int(np.sum((fc[:, 0] > 0.8) & (fc[:, 1] < 0.2) &
                                    (fc[:, 2] < 0.2)))
        else:
            red_before = len(red_verts)

        was_sculpt = obj.mode == 'SCULPT'
        saved = np.empty(len(me.vertices) * 3, np.float32)
        me.vertices.foreach_get("co", saved)
        if was_sculpt:
            bpy.ops.object.mode_set(mode='OBJECT')

        smoothed = 0
        try:
            bm = bmesh.new()
            bm.from_mesh(me)
            bm.verts.ensure_lookup_table()
            core = set()
            for i in red_verts:
                try:
                    core.add(bm.verts[int(i)])
                except Exception:
                    pass
            ring = set(core)
            frontier = set(core)
            for _ in range(2):
                nxt = set()
                for v in frontier:
                    for e in v.link_edges:
                        w = e.other_vert(v)
                        if w not in ring:
                            nxt.add(w)
                ring |= nxt
                frontier = nxt
            movable_idx = [v.index for v in (ring - frontier)]
            bm.free()
            bm = None

            # Сглаживание свободных вершин может вытянуть тонкие грани в
            # иглы и вывернуть их — в Solid они рисуются чёрными. Шаг
            # ограничиваем, а в конце пересчитываем нормали наружу.
            nor0 = _mesh_face_normals(me)
            total_area = float(_mesh_face_areas(me).sum())
            chosen = 0.0
            for attempt, factor in enumerate((0.5, 0.25, 0.12)):
                if attempt:
                    me.vertices.foreach_set("co", saved)
                    me.update()
                for _ in range(2):
                    _laplacian_smooth(me, movable_idx, factor, clamp=0.5)
                nor1 = _mesh_face_normals(me)
                area1 = _mesh_face_areas(me)
                flips = np.einsum('ij,ij->i', nor0, nor1) < 0.0
                flip_area = float(area1[flips].sum())
                allowed = max(total_area * 1e-4, 1e-9)
                if flip_area <= allowed:
                    chosen = factor
                    break
            if not chosen:
                me.vertices.foreach_set("co", saved)
                me.update()
                self.report({'ERROR'},
                            "Сглаживание отменено: грани выворачиваются")
                return {'CANCELLED'}
            # точечно разворачиваем только вывернутые грани: глобальный
            # пересчёт нормалей на открытой сетке может навредить
            bad = np.nonzero(flips)[0]
            if len(bad):
                bm2 = bmesh.new()
                try:
                    bm2.from_mesh(me)
                    bm2.faces.ensure_lookup_table()
                    nf = len(bm2.faces)
                    bmesh.ops.reverse_faces(
                        bm2, faces=[bm2.faces[int(i)] for i in bad if i < nf])
                    bm2.to_mesh(me)
                finally:
                    bm2.free()
            smoothed = len(movable_idx)
            me.update()
        finally:
            if was_sculpt and obj.mode != 'SCULPT':
                bpy.ops.object.mode_set(mode='SCULPT')

        try:
            red_after = _recolor_analysis(obj, settings, context)[0]
        except Exception:
            red_after = red_before

        reverted = red_after > red_before
        if reverted:
            me.vertices.foreach_set("co", saved)
            me.update()
            try:
                red_after = _recolor_analysis(obj, settings, context)[0]
            except Exception:
                red_after = red_before

        msg = "Сглажено %d вершин: красных было %d, стало %d." % (
            smoothed, red_before, red_after)
        if reverted:
            msg += " Стало хуже — откатил, попробуйте кистью вручную."
        self.report({'INFO'}, msg)
        return {'FINISHED'}


# ===========================================================================
#  5. Панель
# ===========================================================================

class DRAFT_PT_panel(Panel):
    bl_label = "Brekka 1.4.06"
    bl_idname = "DRAFT_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "Brekka"

    def draw(self, context):
        try:
            self._draw(context)
        except Exception as ex:
            self.layout.label(text="Draft: ошибка панели", icon='ERROR')
            self.layout.label(text=str(ex)[:120])
            import traceback
            traceback.print_exc()

    @staticmethod
    def _draw_cutters(box, s):
        """Три кнопки-иконки фрезы + ползунок диаметра в той же строке."""
        row = box.row(align=True)
        row.scale_y = 1.5
        for kind, icon, opname in CUTTERS:
            row.operator(opname, text="", icon=icon,
                         depress=(s.cutter_type == kind))
        row.prop(s, "analysis_diameter", text="Ø", slider=True)

    def _draw(self, context):
        s = _settings(context)
        layout = self.layout
        layout.use_property_split = False
        layout.use_property_decorate = False

        def block(prop, opt, title, icon):
            box = layout.box()
            split = box.split(factor=0.82)
            head = split.row(align=True)
            head.prop(s, prop, text="",
                      icon='TRIA_DOWN' if getattr(s, prop) else 'TRIA_RIGHT',
                      emboss=False)
            head.label(text=title, icon=icon)
            gear = split.row(align=True)
            gear.alignment = 'RIGHT'
            op = gear.operator("draft.toggle", text="", icon='PREFERENCES',
                               depress=getattr(s, opt))
            op.prop = opt
            return box

        def side_buttons(row, prop, target):
            for side, txt in (('N', "С"), ('S', "Ю"), ('E', "В"), ('W', "З")):
                op = row.operator("draft.label_side", text=txt,
                                  depress=(getattr(s, prop) == side))
                op.side = side
                op.target = target

        # --- 1. Пересборка (+ 3D-Print + ремеш) ---
        box = block("show_hf", "show_hf_opts", "1. Пересборка", 'MOD_REMESH')
        if s.show_hf:
            if s.show_hf_opts:
                col = box.column(align=True)
                col.prop(s, "wall_angle")
                col.prop(s, "hf_resolution")
                col.prop(s, "hf_smooth_iters")
                col.prop(s, "hf_keep_original")
            row = box.row()
            row.scale_y = 1.5
            row.operator("draft.heightfield", text="Пересобрать",
                         icon='COLOR_BLUE', depress=True)
            if 'print3d_hollow' in dir(bpy.ops.mesh):
                col = box.column(align=True)
                col.operator("mesh.print3d_hollow", text="Поднутрение",
                             icon='MOD_SOLIDIFY')
                col.operator("mesh.print3d_clean_non_manifold",
                             text="Сделать развёртываемой",
                             icon='MESH_DATA')
            else:
                box.label(text="Включите аддон 3D-Print", icon='INFO')
            row = box.row(align=True)
            row.prop(s, "remesh_target")
            row.operator("draft.remesh_target", text="Ремеш",
                         icon='MOD_REMESH')
            row = box.row(align=True)
            row.prop(s, "simplify_target")
            row.operator("draft.simplify", text="Упростить",
                         icon='MOD_DECIM')

        # --- 2. Анализ ---
        box = block("show_analysis", "show_an_checks", "2. Анализ", 'VIEWZOOM')
        if s.show_analysis:
            row = box.row()
            row.scale_y = 1.6
            row.operator("draft.analyze", text="Анализ", icon='COLOR_GREEN',
                         depress=True)
            self._draw_cutters(box, s)
            if s.show_an_checks:
                if s.cutter_type == 'TAPER':
                    box.prop(s, "taper_angle")
                box.prop(s, "check_draft")
                box.prop(s, "check_tool")
                box.prop(s, "analysis_auto")
                obj = context.active_object
                if obj and obj.type == 'MESH' and \
                        len(obj.data.polygons) > AUTO_MAX_FACES:
                    box.label(text="Авто выключено: тяжёлая сетка",
                              icon='INFO')
            row = box.row(align=True)
            row.operator("draft.analyze_hide", text="Скрыть", icon='HIDE_OFF')
            row.operator("draft.zoom_red", text="Найти", icon='VIEWZOOM')
            row.operator("draft.smooth_red", text="Сгладить",
                         icon='COLOR_RED')

        # --- 3. Юбка + контур площадки ---
        box = block("show_skirt", "show_skirt_opts", "3. Юбка", 'MOD_SOLIDIFY')
        if s.show_skirt:
            if s.show_skirt_opts:
                col = box.column(align=True)
                col.prop(s, "hf_base_extend")
                row = box.row(align=True)
                row.label(text="Ступень")
                row.prop(s, "platform_step", expand=True)
                col = box.column(align=True)
                col.prop(s, "platform_offset")
                if s.platform_step == 'BOT':
                    col.prop(s, "platform_inset")
                col.prop(s, "outline_points")
            row = box.row(align=True)
            row.operator("draft.skirt_grow", text="Наростить",
                         icon='MOD_SOLIDIFY')
            row.operator("draft.skirt_rebuild", text="Пересчитать",
                         icon='FILE_REFRESH')
            row = box.row()
            row.operator("draft.outline", text="Контур площадки",
                         icon='CURVE_DATA')

        # --- 4. Подложка ---
        box = block("show_backing", "show_plate", "4. Подложка",
                    'MESH_GRID')
        if s.show_backing:
            if s.show_plate:
                col = box.column(align=True)
                col.prop(s, "backing_offset")
                col.prop(s, "backing_thickness")
                col.prop(s, "backing_bottom_th")
                col.prop(s, "backing_bottom_inset")
                col.prop(s, "backing_rim")
                box.separator()
            split = box.split(factor=0.42)
            split.prop(s, "backing_label", text="Extruder")
            side_buttons(split.row(align=True), "side_extruder", 'extruder')
            split = box.split(factor=0.42)
            if bpy.app.version >= (5, 0, 0):
                split.prop(s, "backing_label_text", text="",
                           placeholder="введи слово")
            else:
                split.prop(s, "backing_label_text", text="")
            side_buttons(split.row(align=True), "side_name", 'name')
            row = box.row(align=True)
            row.label(text="Щель")
            row.prop(s, "gap46", text="4.6")
            row.prop(s, "gap35", text="3.5")
            if s.show_plate:
                box.prop(s, "label_margin")
                box.prop(s, "backing_label_extrude")
            row = box.row()
            row.scale_y = 1.3
            row.operator("draft.backing", text="Создать подложку",
                         icon='MOD_SOLIDIFY')

        # --- 5. Надписи ---
        box = block("show_labels", "show_labels_opts", "5. Прочее",
                    'TOOL_SETTINGS')
        if s.show_labels:
            if s.show_labels_opts:
                box.prop(s, "dim_text_size")
            row = box.row()
            row.operator("draft.dimensions", text="Подписать размеры",
                         icon='FONT_DATA')
            box.prop(s, "engrave_text")
            row = box.row()
            row.operator("draft.engrave", text="Гравировать",
                         icon='FONT_DATA')
            box.separator()
            box.label(text="Цвет объектов")
            row = box.row(align=True)
            for i, it in enumerate(s.palette):
                icon = _SWATCH_CACHE.get(_palette_key(it.color))
                if icon:
                    op = row.operator("draft.set_color", text="",
                                      icon_value=icon)
                else:
                    op = row.operator("draft.set_color", text="",
                                      icon='COLOR')
                op.index = i
            row.operator("draft.add_color", text="", icon='ADD')
            row.menu("DRAFT_MT_remove_color", text="", icon='REMOVE')


# ===========================================================================
#  6. Регистрация
# ===========================================================================

class DRAFT_OT_set_color(Operator):
    bl_idname = "draft.set_color"
    bl_label = "Цвет объекта"
    bl_description = "Покрасить выделенные объекты в цвет из палитры"
    bl_options = {'REGISTER', 'UNDO'}

    index: IntProperty(default=0)

    def execute(self, context):
        s = _settings(context)
        if not (0 <= self.index < len(s.palette)):
            return {'CANCELLED'}
        col = tuple(s.palette[self.index].color)
        objs = list(context.selected_objects)
        if not objs and context.active_object:
            objs = [context.active_object]
        done = 0
        for obj in objs:
            try:
                obj.color = col
                done += 1
            except Exception:
                pass
        try:
            for area in context.screen.areas:
                if area.type != 'VIEW_3D':
                    continue
                for space in area.spaces:
                    if space.type == 'VIEW_3D':
                        space.shading.color_type = 'OBJECT'
        except Exception:
            pass
        if done:
            self.report({'INFO'}, "Цвет назначен: %d" % done)
        else:
            self.report({'WARNING'}, "Выделите объекты")
        return {'FINISHED'}


class DRAFT_OT_add_color(Operator):
    bl_idname = "draft.add_color"
    bl_label = "Добавить цвет"
    bl_description = "Добавить новый цвет в палитру"
    bl_options = {'REGISTER', 'UNDO'}

    color: FloatVectorProperty(
        name="Цвет",
        subtype='COLOR',
        size=4,
        min=0.0, max=1.0,
        default=(0.2, 0.5, 0.9, 1.0),
    )

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=220)

    def draw(self, context):
        self.layout.prop(self, "color", text="")

    def execute(self, context):
        s = _settings(context)
        it = s.palette.add()
        it.color = self.color
        _build_swatches(s)
        return {'FINISHED'}


_classes = (
    DRAFT_PaletteColor,
    DraftFixSettings,
    DRAFT_OT_heightfield,
    DRAFT_OT_analyze,
    DRAFT_OT_analyze_hide,
    DRAFT_OT_zoom_red,
    DRAFT_OT_backing,
    DRAFT_OT_set_color,
    DRAFT_OT_add_color,
    DRAFT_OT_remove_color,
    DRAFT_MT_remove_color,
    DRAFT_OT_toggle,
    DRAFT_OT_label_side,
    DRAFT_OT_dimensions,
    DRAFT_OT_outline,
    DRAFT_OT_engrave,
    DRAFT_OT_cutter_ball,
    DRAFT_OT_cutter_flat,
    DRAFT_OT_cutter_v,
    DRAFT_OT_cutter_taper,
    DRAFT_OT_skirt_grow,
    DRAFT_OT_skirt_rebuild,
    DRAFT_OT_remesh_target,
    DRAFT_OT_simplify,
    DRAFT_OT_smooth_red,
    DRAFT_PT_panel,
)


def register():
    for cls in _classes:
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    for cls in _classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.draft_fix = bpy.props.PointerProperty(type=DraftFixSettings)
    global _SWATCHES
    try:
        _SWATCHES = bpy.utils.previews.new()
        _ensure_palette(bpy.context.scene.draft_fix)
    except Exception:
        pass
    if _on_file_load not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_on_file_load)



def unregister():
    global _SWATCHES
    if _SWATCHES is not None:
        try:
            bpy.utils.previews.remove(_SWATCHES)
        except Exception:
            pass
        _SWATCHES = None
        _SWATCH_CACHE.clear()
    _stop_analysis_tick()
    if _on_file_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_file_load)
    for cls in reversed(_classes):
        try:
            bpy.utils.unregister_class(cls)
        except Exception:
            pass
    if hasattr(bpy.types.Scene, "draft_fix"):
        del bpy.types.Scene.draft_fix
