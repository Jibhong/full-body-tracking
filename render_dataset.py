import argparse
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion, Vector


ROOT = Path(__file__).resolve().parent

RES_X = 120
RES_Y = 190
NUM_CAMERAS = 3
CENTER = Vector((0.0, 0.0, 0.9))  # pelvis height, aim base point


def sample_camera_specs():
    """Random rig for one sequence, front hemisphere only (no 360 wrap).

    Azimuth within +/-115 deg of +Y, distance 1.2-3.5 m, height
    0.15-2.1 m (so low cameras look up and high cameras look down).
    The most frontal camera keeps a near-centred aim; the others aim
    off-centre (head / pelvis / legs / sideways), so some views see
    only part of the body. Random roll on every camera.

    Returns (hfov_rad, [(position, target, roll), ...]).
    """
    hfov = math.radians(random.uniform(45.0, 75.0))

    azimuths = [random.uniform(-115.0, 115.0) for _ in range(NUM_CAMERAS)]
    for _ in range(100):  # enforce angular separation
        if all(abs(azimuths[i] - azimuths[j]) >= 30.0
               for i in range(NUM_CAMERAS) for j in range(i + 1, NUM_CAMERAS)):
            break
        azimuths = [random.uniform(-115.0, 115.0) for _ in range(NUM_CAMERAS)]

    frontal = min(range(NUM_CAMERAS), key=lambda i: abs(azimuths[i]))
    specs = []
    for i, az_deg in enumerate(azimuths):
        a = math.radians(az_deg)
        r = math.exp(random.uniform(math.log(1.2), math.log(3.5)))
        pos = Vector((r * math.sin(a), r * math.cos(a),
                      random.uniform(0.15, 2.1)))
        if i == frontal:
            off = Vector((random.uniform(-0.15, 0.15),
                          random.uniform(-0.15, 0.15),
                          random.uniform(-0.20, 0.20)))
        else:
            off = Vector((random.uniform(-0.40, 0.40),
                          random.uniform(-0.30, 0.30),
                          random.uniform(-0.55, 0.35)))
        specs.append((pos, CENTER + off, random.uniform(-0.45, 0.45)))

    return hfov, specs

POINTS = [
    9120, 9448, 9929, 6, 616,
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    5770, 5780, 8846,
    8463, 8474, 8635,
]

NUM_VERTS = 10475


def parse_args():
    argv = (
        sys.argv[sys.argv.index("--") + 1:]
        if "--" in sys.argv else []
    )

    p = argparse.ArgumentParser()

    p.add_argument("--anims", type=Path, default=ROOT / "amass")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--radius", type=float, default=0.6)
    p.add_argument("--hdri", type=Path, default=ROOT / "hdri")
    p.add_argument("--out", type=Path, default=ROOT / "data")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--repeats", type=int, default=1,
                   help="camera combinations per sequence (each repeat "
                        "re-samples the rig; joints are evaluated once)")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--direct", action="store_true",
                   help="no rendering: project 3D joints to 2D")
    p.add_argument("--noise", type=float, default=1.5,
                   help="2D jitter in pixels (--direct)")
    p.add_argument("--drop", type=float, default=0.03,
                   help="chance a joint is missed (--direct)")

    return p.parse_args(argv)


def clear_scene():
    # Remove default cube, cameras, lights, and all other objects.
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    # Remove unused datablocks.
    for data in (
        bpy.data.meshes,
        bpy.data.armatures,
        bpy.data.actions,
        bpy.data.materials,
        bpy.data.cameras,
        bpy.data.lights,
        bpy.data.worlds,
    ):
        for item in list(data):
            if item.users == 0:
                data.remove(item)


def setup_world(hdris):
    world = bpy.data.worlds.new("world")
    bpy.context.scene.world = world

    world.use_nodes = True
    nodes = world.node_tree.nodes
    bg = nodes["Background"]

    bg.inputs["Strength"].default_value = random.uniform(0.5, 1.2)

    if hdris:
        tex = nodes.new("ShaderNodeTexEnvironment")
        tex.image = bpy.data.images.load(
            str(random.choice(hdris)),
            check_existing=True
        )

        world.node_tree.links.new(
            tex.outputs["Color"],
            bg.inputs["Color"]
        )

    else:
        g = random.uniform(0.1, 0.8)
        bg.inputs["Color"].default_value = (g, g, g, 1)

        bpy.ops.mesh.primitive_plane_add(size=100)

        mat = bpy.data.materials.new("floor")
        c = random.uniform(0.05, 0.6)

        mat.diffuse_color = (c, c, c, 1)
        mat.use_nodes = True

        mat.node_tree.nodes["Principled BSDF"].inputs[
            "Base Color"
        ].default_value = (c, c, c, 1)

        bpy.context.object.data.materials.append(mat)

    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = random.uniform(1.0, 5.0)

    if hasattr(sun, "use_shadow"):
        sun.use_shadow = False

    obj = bpy.data.objects.new("sun", sun)

    obj.rotation_euler = (
        random.uniform(0.2, 1.1),
        0,
        random.uniform(-math.pi, math.pi)
    )

    bpy.context.scene.collection.objects.link(obj)


def add_cameras(specs, hfov):
    cams = []

    for i, (pos, target, roll) in enumerate(specs):
        data = bpy.data.cameras.new(f"cam{i}")
        data.angle = hfov

        cam = bpy.data.objects.new(f"cam{i}", data)
        cam.location = pos

        quat = (target - pos).to_track_quat("-Z", "Y")
        if roll:
            # Roll about the camera's own forward (-Z) axis.
            quat = quat @ Quaternion(Vector((0.0, 0.0, 1.0)), roll)
        cam.rotation_euler = quat.to_euler()

        bpy.context.scene.collection.objects.link(cam)
        cams.append(cam)

    bpy.context.view_layer.update()

    return cams


def setup_render():
    scene = bpy.context.scene
    r = scene.render

    available = {
        item.identifier
        for item in r.bl_rna.properties["engine"].enum_items
    }

    if "BLENDER_EEVEE_NEXT" in available:
        r.engine = "BLENDER_EEVEE_NEXT"
    elif "BLENDER_EEVEE" in available:
        r.engine = "BLENDER_EEVEE"
    else:
        raise RuntimeError(
            f"Eevee unavailable. Available engines: {available}"
        )

    print(f"Render engine: {r.engine}", flush=True)

    r.resolution_x = RES_X
    r.resolution_y = RES_Y
    r.resolution_percentage = 100

    # RGB color PNG.
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "8"

    # Color management.
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "Medium High Contrast"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0

    r.use_persistent_data = True
    r.threads_mode = "AUTO"

    if hasattr(scene, "eevee"):
        eevee = scene.eevee

        if hasattr(eevee, "taa_render_samples"):
            eevee.taa_render_samples = 16

        if hasattr(eevee, "use_raytracing"):
            eevee.use_raytracing = False


def load_animation(path):
    name = next(
        (
            n for n in dir(bpy.ops.object)
            if "smplx" in n and "add_animation" in n
        ),
        None
    )

    if name is None:
        raise SystemExit(
            "SMPL-X add-on is not enabled "
            "(no add_animation operator)"
        )

    getattr(bpy.ops.object, name)(
        filepath=str(path)
    )

    objects = bpy.context.scene.objects

    body = next(
        (
            o for o in objects
            if o.type == "MESH"
            and len(o.data.vertices) == NUM_VERTS
        ),
        None
    )

    arm = body.find_armature() if body else None

    return arm, body


def dress(body):
    body.data.materials.clear()

    skin = random.choice([
        (0.8, 0.55, 0.4),
        (0.55, 0.33, 0.2),
        (0.25, 0.13, 0.08),
    ])

    colors = [skin] + [
        tuple(random.uniform(0.02, 0.7) for _ in range(3))
        for _ in range(3)
    ]

    for i, c in enumerate(colors):
        mat = bpy.data.materials.new(f"part{i}")
        mat.use_nodes = True

        mat.node_tree.nodes["Principled BSDF"].inputs[
            "Base Color"
        ].default_value = (*c, 1)

        body.data.materials.append(mat)

    parts = {
        1: ("spine", "collar", "shoulder"),
        2: ("pelvis", "hip", "knee"),
        3: ("ankle", "foot"),
    }

    groups = [g.name for g in body.vertex_groups]
    verts = body.data.vertices

    for poly in body.data.polygons:
        weights = verts[poly.vertices[0]].groups

        bone = (
            groups[max(weights, key=lambda w: w.weight).group]
            if weights else ""
        )

        poly.material_index = next(
            (
                i for i, keys in parts.items()
                if any(k in bone for k in keys)
            ),
            0
        )


def project_points(joints, c2w, focal, noise, drop):
    """Fake 2D detections from 3D joints. Returns keypoints, scores, valid."""
    T, J = joints.shape[:2]
    keypoints = np.zeros((len(c2w), T, J, 2), np.float32)
    scores = np.zeros((len(c2w), T, J), np.float32)

    for v, pose in enumerate(c2w):
        # World -> Blender camera space (looks along -Z, +Y up)
        local = (joints - pose[:3, 3]) @ pose[:3, :3]
        depth = np.maximum(-local[..., 2], 1e-6)
        uv = np.stack([
            RES_X / 2 + focal * local[..., 0] / depth,
            RES_Y / 2 - focal * local[..., 1] / depth,
        ], axis=-1)

        seen = (
            (local[..., 2] < 0)
            & (uv[..., 0] >= 0) & (uv[..., 0] < RES_X)
            & (uv[..., 1] >= 0) & (uv[..., 1] < RES_Y)
        )

        error = np.random.normal(0, noise, uv.shape)
        outlier = np.random.random((T, J)) < 0.01
        error[outlier] *= 8
        conf = np.random.uniform(0.6, 0.95, (T, J))
        conf[outlier] *= 0.4
        conf[~seen | (np.random.random((T, J)) < drop)] = 0

        keypoints[v] = np.where(conf[..., None] > 0, uv + error, 0)
        scores[v] = conf

    return keypoints, scores, np.any(scores > 0, axis=-1)


def remove_cameras(cams):
    """Delete a repeat's camera objects and their datablocks."""
    for cam in cams:
        data = cam.data
        bpy.data.objects.remove(cam, do_unlink=True)
        if data.users == 0:
            bpy.data.cameras.remove(data)


def place_holder(scene, arm, holder, frame, offset, radius):
    """Set ``frame`` and apply the clamped pelvis-centering offset.

    Returns the updated offset (stateful across frames: the offset is
    only adjusted when the pelvis drifts beyond ``radius``).
    """
    scene.frame_set(frame)

    holder.location = (0, 0, 0)
    bpy.context.view_layer.update()

    pelvis = (arm.matrix_world @ arm.pose.bones["pelvis"].head).xy

    if offset is None:
        offset = -pelvis

    pos = pelvis + offset

    if pos.length > radius:
        offset -= pos * (1 - radius / pos.length)

    holder.location = (offset.x, offset.y, 0)
    bpy.context.view_layer.update()

    return offset


def render_sequence(path, hdris, args):
    # One output folder per camera combination. repeats == 1 keeps
    # the historical plain-stem name so existing datasets match.
    outs = (
        [args.out / path.stem]
        if args.repeats == 1
        else [args.out / f"{path.stem}_cam{r}" for r in range(args.repeats)]
    )

    # Skip only when every repeat is already generated (resumable).
    if all(o.exists() for o in outs):
        print(
            f"SKIP: {path.name} (all {len(outs)} output folders exist)",
            flush=True
        )
        return

    print(f"NEW DATASET: {path.name} x{len(outs)}", flush=True)

    # Remove default cube and any leftover objects.
    clear_scene()

    arm, body = load_animation(path)

    if body is None or arm is None:
        print(
            f"SKIP {path.name}: SMPL-X body not found",
            flush=True
        )
        return

    scene = bpy.context.scene

    if (
        not arm.animation_data
        or not arm.animation_data.action
    ):
        print(
            f"SKIP {path.name}: no animated SMPL-X body",
            flush=True
        )
        return

    bones = arm.pose.bones

    missing = [
        p for p in POINTS + ["pelvis"]
        if isinstance(p, str) and p not in bones
    ]

    if missing:
        print(
            f"SKIP {path.name}: missing bones {missing}",
            flush=True
        )
        return

    start, end = (
        int(v)
        for v in arm.animation_data.action.frame_range
    )

    frames = list(range(start, end + 1, args.step))

    if args.max_frames > 0:
        frames = frames[:args.max_frames]

    if not frames:
        print(
            f"SKIP {path.name}: no frames",
            flush=True
        )
        return

    print(
        f"\n{path.name}: {len(frames)} frames, "
        f"{NUM_CAMERAS} cameras",
        flush=True
    )

    if not args.direct:
        dress(body)

    holder = bpy.data.objects.new("holder", None)
    scene.collection.objects.link(holder)

    arm.parent = holder

    if not args.direct:
        setup_world(hdris)
        setup_render()

    # Pass 1: evaluate ground-truth joints once. Camera rigs do not
    # affect them, so every repeat reuses this same array.
    joints = np.zeros(
        (len(frames), 23, 3),
        np.float32
    )

    offset = None

    for t, frame in enumerate(frames):
        offset = place_holder(
            scene, arm, holder, frame, offset, args.radius
        )

        # Evaluate the deformed mesh.
        depsgraph = bpy.context.evaluated_depsgraph_get()
        mesh = body.evaluated_get(depsgraph)

        for j, point in enumerate(POINTS):
            if isinstance(point, str):
                joints[t, j] = (
                    arm.matrix_world @ bones[point].head
                )
            else:
                joints[t, j] = (
                    mesh.matrix_world
                    @ mesh.data.vertices[point].co
                )

        if (t + 1) % 10 == 0 or t == len(frames) - 1:
            print(
                f"  Joints: {t + 1}/{len(frames)} "
                f"({100 * (t + 1) / len(frames):.1f}%)",
                flush=True
            )

    # Pass 2: one output folder per camera combination.
    for rep, out in enumerate(outs):
        if out.exists():
            print(
                f"SKIP: {out.name} (output folder already exists)",
                flush=True
            )
            continue

        print(
            f"\n{path.name} cam {rep + 1}/{len(outs)} -> {out.name}",
            flush=True
        )

        out.mkdir(parents=True, exist_ok=True)
        for v in range(0 if args.direct else NUM_CAMERAS):
            (out / f"view{v}").mkdir(
                parents=True,
                exist_ok=True
            )

        hfov, specs = sample_camera_specs()
        cams = add_cameras(specs, hfov)
        focal = (RES_X / 2) / math.tan(hfov / 2)

        if args.direct:
            keypoints, scores, valid = project_points(
                joints,
                np.array([np.array(c.matrix_world) for c in cams]),
                focal, args.noise, args.drop,
            )
            np.savez_compressed(
                out / "points2d.npz",
                keypoints=keypoints, scores=scores, valid=valid,
            )
            print("  Saved points2d.npz", flush=True)
        else:
            # Re-place the holder from a fresh offset so each
            # repeat renders the same trajectory as pass 1.
            offset = None
            for t, frame in enumerate(frames):
                offset = place_holder(
                    scene, arm, holder, frame, offset, args.radius
                )

                for v, cam in enumerate(cams):
                    scene.camera = cam

                    output = out / f"view{v}" / f"{t:06d}.png"
                    scene.render.filepath = str(output)

                    bpy.ops.render.render(write_still=True)

                if (t + 1) % 10 == 0 or t == len(frames) - 1:
                    print(
                        f"  Render: {t + 1}/{len(frames)} "
                        f"({100 * (t + 1) / len(frames):.1f}%)",
                        flush=True
                    )

        np.save(out / "joints3d.npy", joints)
        print("  Saved joints3d.npy", flush=True)

        np.savez(
            out / "cameras.npz",
            K=np.array([
                [focal, 0, RES_X / 2],
                [0, focal, RES_Y / 2],
                [0, 0, 1]
            ]),
            cam_to_world=np.array([
                np.array(c.matrix_world)
                for c in cams
            ])
        )

        print("  Saved cameras.npz", flush=True)

        remove_cameras(cams)

    print(
        f"DONE {path.name}: {len(frames)} frames x {len(outs)} camera sets",
        flush=True
    )


def main():
    args = parse_args()

    if args.step < 1:
        raise SystemExit("--step must be at least 1")

    if args.max_frames < 0:
        raise SystemExit("--max-frames cannot be negative")

    if args.limit < 0:
        raise SystemExit("--limit cannot be negative")

    if args.repeats < 1:
        raise SystemExit("--repeats must be at least 1")

    args.out = args.out.resolve()

    random.seed(args.seed)
    np.random.seed(args.seed)

    files = sorted(
        args.anims.rglob("*_stageii.npz")
    )

    if not files:
        raise SystemExit(
            f"No *_stageii.npz files under {args.anims.resolve()}"
        )

    print(
        f"Found {len(files)} animation files",
        flush=True
    )

    if args.limit:
        files = random.sample(
            files,
            min(args.limit, len(files))
        )

    print(
        f"Selected {len(files)} animation files",
        flush=True
    )

    hdris = [
        p.resolve()
        for p in args.hdri.glob("*")
        if p.suffix.lower() in (".hdr", ".exr")
    ]

    if hdris:
        print(
            f"Found {len(hdris)} HDRI files",
            flush=True
        )
    else:
        print(
            "No HDRI found; using plain background",
            flush=True
        )

    for i, path in enumerate(files, 1):
        print(
            f"\n========== DATASET {i}/{len(files)} ==========",
            flush=True
        )

        try:
            render_sequence(
                path.resolve(),
                hdris,
                args
            )
        except Exception as e:
            print(
                f"ERROR processing {path.name}: {e}",
                flush=True
            )
            raise

    print(
        "\n========== ALL DATASETS FINISHED ==========",
        flush=True
    )


print("========== RENDER SCRIPT STARTED ==========", flush=True)
print("Blender:", bpy.app.version_string, flush=True)

print(
    "SMPL-X operators:",
    [
        n for n in dir(bpy.ops.object)
        if "smplx" in n
    ],
    flush=True
)

main()

print("========== RENDER SCRIPT FINISHED ==========", flush=True)
