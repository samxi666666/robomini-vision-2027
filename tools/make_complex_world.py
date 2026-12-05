#!/usr/bin/env python3
"""Make an independent visual-training world from the original ROBOMINI SDF.

Added models are static VISUALS ONLY. They can occlude camera images but have no
collision geometry and cannot be used as competition acceptance evidence. All
original plugins, includes, models and joints are preserved. Only scene ambient
and directional-light diffuse intensity change among original elements.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import xml.etree.ElementTree as ET


PREFIX = "training_visual_"


def _numbers(values):
    return " ".join(f"{float(v):.6f}" for v in values)


def _child(parent, tag, text):
    element = ET.SubElement(parent, tag)
    element.text = str(text)
    return element


def _add_visual(world, name, kind, position, dimensions, color, rotation=(0, 0, 0), emissive=0., group=None):
    if group is None:
        model = ET.SubElement(world, "model", {"name": PREFIX+name})
        _child(model, "static", "true")
        _child(model, "pose", _numbers((*position, *rotation)))
        link = ET.SubElement(model, "link", {"name": "visual_link"})
        visual = ET.SubElement(link, "visual", {"name": "training_visual"})
    else:
        model = group
        link = model.find("link")
        visual = ET.SubElement(link, "visual", {"name": PREFIX+name})
        _child(visual, "pose", _numbers((*position, *rotation)))
    _child(visual, "cast_shadows", "false")
    shape = ET.SubElement(ET.SubElement(visual, "geometry"), kind)
    if kind == "box":
        _child(shape, "size", _numbers(dimensions))
    elif kind == "sphere":
        _child(shape, "radius", f"{dimensions[0]:.6f}")
    elif kind == "cylinder":
        _child(shape, "radius", f"{dimensions[0]:.6f}")
        _child(shape, "length", f"{dimensions[1]:.6f}")
    else:
        raise ValueError("unsupported training primitive")
    material = ET.SubElement(visual, "material")
    _child(material, "ambient", _numbers((*color, 1.)))
    _child(material, "diffuse", _numbers((*color, 1.)))
    _child(material, "specular", "0.05 0.05 0.05 1")
    _child(material, "emissive", _numbers((*(v*emissive for v in color), 1.)))
    model.tail = "\n"
    return dict(name=PREFIX+name, kind=kind, position_m=list(position),
                dimensions_m=list(dimensions), rotation_rpy_rad=list(rotation),
                color_rgb=list(color), collision=False)


def _dense_visuals(world, rng, sign, back_y, foreground_y, team_color, level, layout):
    """100+ static visuals in one additional link, including intentional decoys."""
    nightmare = level == "nightmare"
    group = ET.SubElement(world, "model", {"name": PREFIX+"dense_batch"})
    _child(group, "static", "true")
    ET.SubElement(group, "link", {"name": "visual_link"})
    group.tail = "\n"

    def add(name, kind, position, dimensions, color, rotation=(0, 0, 0), emissive=0.):
        item = _add_visual(world, name, kind, position, dimensions, color, rotation, emissive, group)
        layout.append(item)
        return item

    # High-contrast checker wall, plus oblique stripe overlays. Everything remains
    # behind the original target plane; original target discs still occlude it.
    cols, rows = (8, 5) if nightmare else (6, 4)
    palette = [tuple(rng.uniform(.015, .12) for _ in range(3)),
               tuple(rng.uniform(.72, 1.) for _ in range(3))]
    for row in range(rows):
        for col in range(cols):
            add(f"wall_{row}_{col}", "box",
                (-.98+(col+.5)*1.96/cols, back_y+sign*.013, .08+(row+.5)*1.74/rows),
                (1.96/cols*.98, .006, 1.74/rows*.98), palette[(row+col)%2])
    for i in range(26 if nightmare else 20):
        color = team_color if i % 3 else tuple(rng.uniform(.15, 1.) for _ in range(3))
        add(f"dense_bar_{i:02d}", "box", (rng.uniform(-1., 1.), back_y+sign*.055, rng.uniform(.12, 1.78)),
            (rng.uniform(.08, .48), .010, rng.uniform(.008, .030)), color,
            (0., rng.uniform(-math.pi, math.pi), 0.), emissive=rng.uniform(.3, 1.))
    for i in range(16 if nightmare else 10):
        kind = ("box", "sphere", "cylinder")[i % 3]
        dimensions = ((rng.uniform(.06, .22), .035, rng.uniform(.04, .20)) if kind == "box" else
                      (rng.uniform(.035, .09),) if kind == "sphere" else (rng.uniform(.045, .11), .014))
        add(f"dense_clutter_{i:02d}", kind,
            (rng.uniform(-1., 1.), back_y+sign*.075, rng.uniform(.15, 1.76)), dimensions,
            tuple(rng.uniform(.08, .95) for _ in range(3)),
            (math.pi/2, 0., 0.) if kind == "cylinder" else (0., rng.uniform(-1.2, 1.2), 0.))
    decoys = []
    for i in range(7 if nightmare else 4):
        x, z = rng.uniform(-.92, .92), rng.uniform(.22, 1.68)
        y = back_y+sign*.10
        scale, angle = rng.uniform(.8, 1.3), rng.uniform(-math.pi, math.pi)
        names = [add(f"decoy_{i:02d}_plate", "cylinder", (x, y, z), (.0975*scale, .018),
                     (.025, .025, .03), (math.pi/2, 0., 0.))["name"]]
        for j in range(4):
            theta = angle+j*math.pi/2
            names.append(add(f"decoy_{i:02d}_lamp_{j}", "box",
                             (x+.0475*scale*math.cos(theta), y+sign*.014, z+.0475*scale*math.sin(theta)),
                             (.041*scale, .010, .020*scale), team_color,
                             (0., -theta, 0.), emissive=1.)["name"])
        decoys.append(dict(name=f"decoy_{i:02d}", center_world_m=[x, y, z],
                           scale=scale, visual_names=names, actual_rune_target=False,
                           intended_training_label="background_decoy"))
    # 8/10 rods in total, including the original two in the dense-level base.
    # A central X corridor remains clear; silhouettes cannot cover every target.
    for i in range(8 if nightmare else 6):
        x = rng.choice((-1., 1.))*rng.uniform(.255, .68)
        gray = rng.uniform(.025, .75)
        add(f"dense_occluder_{i:02d}", "box", (x, foreground_y, rng.uniform(.65, 1.18)),
            (rng.uniform(.010, .024), .020, rng.uniform(.35, .90)), (gray, gray, gray))
    for i in range(12 if nightmare else 6):
        add(f"glare_patch_{i:02d}", "box",
            (rng.uniform(-1., 1.), back_y+sign*.12, rng.uniform(.10, 1.78)),
            (rng.uniform(.035, .18), .006, rng.uniform(.025, .11)),
            tuple(rng.uniform(.75, 1.) for _ in range(3)), emissive=1.)
    training_lights = []
    for i in range(5 if nightmare else 3):
        position = (rng.choice((-1., 1.))*rng.uniform(.55, .95), back_y+sign*.25, rng.uniform(.7, 1.7))
        color = (1., rng.uniform(.6, .9), rng.uniform(.45, .8)) if i % 2 else (rng.uniform(.45, .8), .8, 1.)
        light = ET.SubElement(world, "light", {"name": PREFIX+f"spot_{i:02d}", "type": "point"})
        _child(light, "pose", _numbers((*position, 0., 0., 0.)))
        _child(light, "cast_shadows", "false")
        _child(light, "diffuse", _numbers((*color, 1.)))
        _child(light, "specular", "0.35 0.35 0.35 1")
        attenuation = ET.SubElement(light, "attenuation")
        for tag, value in (("range", 4.), ("constant", .2), ("linear", .18), ("quadratic", .08)):
            _child(attenuation, tag, value)
        training_lights.append(dict(name=light.get("name"), position_m=list(position), diffuse_rgb=list(color)))
    return decoys, training_lights


def _protected(world):
    """Snapshot existing rule/physics/robot subtrees without changing whitespace."""
    return [(node.tag, node.get("name"), ET.tostring(node, encoding="utf-8"))
            for node in world if node.tag in ("plugin", "include", "model", "joint", "physics")]


def make_complex_world(source, output, seed=7, side="blue", level="moderate"):
    """Write an SDF plus adjacent .manifest.json; return paths and metadata.

    ``output`` may be an .sdf path or a directory. A directory receives
    training_world_<seed>.sdf. Existing source symlinks/hardlinks are protected.
    The random layout uses only a local seeded Random instance.
    """
    source = Path(source).expanduser().resolve(strict=True)
    output = Path(output).expanduser()
    if output.suffix.lower() != ".sdf":
        output = output/f"training_world_{int(seed)}.sdf"
    output = output.resolve()
    manifest_path = output.with_suffix(".manifest.json")
    if output == source or (output.exists() and output.samefile(source)):
        raise ValueError("output must differ from the original source world")
    if manifest_path == source or (manifest_path.exists() and manifest_path.samefile(source)):
        raise ValueError("manifest must not overwrite the source world")
    if side not in ("blue", "red") or level not in ("moderate", "hard", "extreme", "nightmare"):
        raise ValueError("side must be blue/red; invalid training complexity level")
    original = source.read_bytes()
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root = ET.fromstring(original, parser=parser)
    worlds = root.findall("world")
    if len(worlds) != 1 or worlds[0].get("name") != "robomini":
        raise ValueError("expected one original world named robomini")
    world = worlds[0]
    if any(node.get("name", "").startswith(PREFIX) for node in world.findall("model")):
        raise ValueError("source already contains generated training models; use the original SDF")
    protected_before = _protected(world)
    rng = random.Random(int(seed))
    sign = -1. if side == "blue" else 1.
    back_y = -sign*.45
    foreground_y = sign*.35
    team_color = (0.0, .25, 1.0) if side == "blue" else (1.0, .08, .05)
    dense = level in ("extreme", "nightmare")
    layout = []
    world.append(ET.Comment(" TRAINING ONLY: static visual distractors, no collision or referee changes "))
    layout.append(_add_visual(world, "backdrop", "box", (0., back_y, .95),
                              (2.20, .015, 1.90) if dense else (1.65, .015, 1.50),
                              tuple(rng.uniform(.12, .52) for _ in range(3))))
    # Scatter isolated bars. Minimum center separation exceeds the maximum bar
    # length so the generator does not deliberately construct cross-shaped lamps.
    centers = []
    for i in range(6 if level == "moderate" else 10):
        for _ in range(1000):
            x, z = rng.uniform(-.67, .67), rng.uniform(.34, 1.56)
            if all((x-px)**2+(z-pz)**2 > .21**2 for px, pz in centers):
                break
        else:
            raise RuntimeError("could not place separated background bars")
        centers.append((x, z))
        angle = rng.uniform(-1.45, 1.45)
        color = tuple(min(1., v*rng.uniform(.8, 1.1)) for v in team_color)
        layout.append(_add_visual(world, f"bar_{i:02d}", "box", (x, back_y+sign*.025, z),
                                  (rng.uniform(.065, .17), .012, rng.uniform(.009, .018)), color,
                                  (0., angle, 0.), emissive=rng.uniform(.25, .7)))
    for i in range(3 if level == "moderate" else 5):
        kind = rng.choice(("box", "sphere", "cylinder"))
        position = (rng.uniform(-.68, .68), back_y+sign*.055, rng.uniform(.35, 1.50))
        color = tuple(rng.uniform(.08, .85) for _ in range(3))
        if kind == "box":
            dimensions = (rng.uniform(.06, .16), .025, rng.uniform(.06, .17))
        elif kind == "sphere":
            dimensions = (rng.uniform(.035, .075),)
        else:
            dimensions = (rng.uniform(.025, .055), rng.uniform(.08, .20))
        layout.append(_add_visual(world, f"clutter_{i:02d}", kind, position, dimensions, color))
    rod_xs = []
    for i in range(1 if level == "moderate" else 2):
        for _ in range(100):
            x = rng.choice((-1., 1.))*rng.uniform(.26, .44) if dense else rng.uniform(-.44, .44)
            if all(abs(x-old) > .18 for old in rod_xs):
                break
        rod_xs.append(x)
        gray = rng.uniform(.12, .55)
        layout.append(_add_visual(world, f"occluder_{i:02d}", "box",
                                  (x, foreground_y, rng.uniform(.72, 1.10)),
                                  (rng.uniform(.012, .025), .018, rng.uniform(.32, .56)),
                                  (gray, gray, gray)))
    decoys, training_lights = ([], [])
    if dense:
        decoys, training_lights = _dense_visuals(world, rng, sign, back_y, foreground_y, team_color, level, layout)
    # Change only visual illumination among original world nodes.
    scene = world.find("scene")
    if scene is None:
        scene = ET.SubElement(world, "scene")
    ambient = scene.find("ambient")
    if ambient is None:
        ambient = ET.SubElement(scene, "ambient")
    low, high = ((.32, .62) if level == "moderate" else (.20, .72) if level == "hard" else
                 (.14, .40) if level == "extreme" else (.10, .30))
    base = rng.uniform(low, high)
    ambient_rgb = tuple(min(.80, max(.08 if dense else .18, base*rng.uniform(.94, 1.06))) for _ in range(3))
    ambient.text = _numbers((*ambient_rgb, 1.))
    light_changes = []
    for light in world.findall("light"):
        if light.get("name") not in ("sun", "fill"):
            continue
        diffuse = light.find("diffuse")
        if diffuse is None or not diffuse.text:
            continue
        values = [float(v) for v in diffuse.text.split()]
        scale = rng.uniform(.60, 1.18) if level == "moderate" else rng.uniform(.38, 1.35)
        changed = [min(1., max(.05, v*scale)) for v in values[:3]]+[1.]
        diffuse.text = _numbers(changed)
        light_changes.append(dict(name=light.get("name"), original=values, diffuse_rgba=changed))
    # Guard against accidental edits to original rule/robot/physics subtrees.
    protected_after = _protected(world)[:len(protected_before)]
    if protected_after != protected_before:
        raise RuntimeError("protected original world elements changed")
    result_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    added_models = [m for m in world.findall("model") if m.get("name", "").startswith(PREFIX)]
    visual_count = sum(len(list(m.iter("visual"))) for m in added_models)
    manifest = dict(generator="make_complex_world.py", schema_version=2,
                    seed=int(seed), side=side, level=level, modified_for_training=True,
                    competition_acceptance_world=False, source_world=str(source),
                    source_world_sha256=hashlib.sha256(original).hexdigest(),
                    generated_world_sha256=hashlib.sha256(result_bytes).hexdigest(),
                    world_name="robomini", original_rules_preserved=True,
                    added_model_count=len(added_models), actual_added_visual_count=visual_count,
                    added_visual_count=visual_count, static_visuals_only=True, dynamic_obstacles=False,
                    decoy_plate_objects=decoys, added_light_count=len(training_lights),
                    training_lights=training_lights,
                    foreground_clear_x_m=[-.20, .20] if dense else None,
                    ambient_rgb=list(ambient_rgb), lights=light_changes, objects=layout,
                    note="Static visual complexity only; no dynamic obstacles. "
                         "Decoy four-lamp plates are intentional background negatives, not real rune targets. "
                         "Visual occlusion is for image training; added geometry has no collisions. "
                         "Use the unmodified original world for competition acceptance.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(result_bytes)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    if source.read_bytes() != original:
        raise RuntimeError("source world changed externally during generation")
    return dict(world_path=output, manifest_path=manifest_path, manifest=manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="unmodified original world SDF")
    parser.add_argument("--output", required=True, type=Path, help="output .sdf file or directory")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--side", choices=("blue", "red"), default="blue")
    parser.add_argument("--level", choices=("moderate", "hard", "extreme", "nightmare"), default="moderate")
    args = parser.parse_args(argv)
    try:
        result = make_complex_world(args.source, args.output, args.seed, args.side, args.level)
    except (OSError, ValueError, ET.ParseError, RuntimeError) as error:
        parser.exit(2, str(error)+"\n")
    print(result["world_path"])
    print(result["manifest_path"])


if __name__ == "__main__":
    main()
