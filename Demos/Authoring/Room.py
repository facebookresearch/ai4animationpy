# (c) Meta Platforms, Inc. and affiliates. Confidential and proprietary.

"""Primitive room and matching collision geometry for the Authoring demo."""

from ai4animation import AI4Animation, BoxCollider, MeshRenderer, Vector3

HALF_WIDTH = 5.0
HALF_DEPTH = 4.5
WALL_THICKNESS = 0.20

# Name, XZ center, size (width, height, depth), RGB tint.
BOXES = (
    (
        "Back Wall",
        (0.0, -HALF_DEPTH),
        (2.0 * HALF_WIDTH, 1.7, WALL_THICKNESS),
        (0.63, 0.68, 0.70),
    ),
    (
        "Front Wall",
        (0.0, HALF_DEPTH),
        (2.0 * HALF_WIDTH, 0.30, WALL_THICKNESS),
        (0.63, 0.68, 0.70),
    ),
    (
        "Left Wall",
        (-HALF_WIDTH, 0.0),
        (WALL_THICKNESS, 0.90, 2.0 * HALF_DEPTH),
        (0.63, 0.68, 0.70),
    ),
    (
        "Right Wall",
        (HALF_WIDTH, 0.0),
        (WALL_THICKNESS, 0.90, 2.0 * HALF_DEPTH),
        (0.63, 0.68, 0.70),
    ),
    ("Partition", (-0.8, -0.9), (4.8, 1.1, 0.35), (0.40, 0.56, 0.60)),
    ("Storage", (2.3, 0.9), (1.55, 1.1, 1.45), (0.54, 0.38, 0.25)),
    ("Bench", (-2.5, 2.2), (2.15, 0.56, 0.70), (0.70, 0.50, 0.33)),
)


def Create():
    primitive = AI4Animation.Standalone.Primitives
    color = AI4Animation.Color.GetColor
    room = AI4Animation.Scene.AddEntity("Authoring Room")
    floor = primitive.CreatePlane(
        "Floor",
        2.0 * HALF_WIDTH,
        2.0 * HALF_DEPTH,
        position=Vector3.Create(0.0, 0.005, 0.0),
        parent=room,
    )
    floor.GetComponent(MeshRenderer).Model.color = color(0.77, 0.72, 0.64)
    colliders = []
    for name, (x, z), size, tint in BOXES:
        width, height, depth = size
        entity = primitive.CreateCube(
            name,
            width,
            height,
            depth,
            position=Vector3.Create(x, 0.5 * height, z),
            parent=room,
        )
        entity.GetComponent(MeshRenderer).Model.color = color(*tint)
        colliders.append(entity.AddComponent(BoxCollider(size)))
    return colliders
