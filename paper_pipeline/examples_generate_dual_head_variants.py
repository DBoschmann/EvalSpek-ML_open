from pathlib import Path
from xml.sax.saxutils import escape


ROOT = Path(__file__).resolve().parents[2] / "obsidian" / "examples"
H = 80
W = 80
UNIT = 80
GRID_X = W // 4
GRID_Y = H // 2
VIEW_W = 1600
VIEW_H = 1320
FRAME = {"x": 40, "y": 40, "w": 1520, "h": 1240}
SAFE_MARGIN = 10


COLORS = {
    "page": "#fbfcfd",
    "frame": "#ffffff",
    "frame_stroke": "#d9e2ec",
    "title": "#102a43",
    "subtitle": "#52606d",
    "arrow": "#334e68",
    "input_fill": "#e8f1ff",
    "input_stroke": "#3b82c4",
    "transform_fill": "#fff4cc",
    "transform_stroke": "#c69214",
    "free_container_fill": "#fff7ed",
    "free_container_stroke": "#f0a35a",
    "comp_container_fill": "#eefbf1",
    "comp_container_stroke": "#71c48d",
    "recon_container_fill": "#faf5ff",
    "recon_container_stroke": "#b68ce8",
    "free_fill": "#f3e8ff",
    "free_stroke": "#8b5fd6",
    "guided_fill": "#f6e7a8",
    "guided_stroke": "#b68a14",
    "model_fill": "#f6f7f9",
    "model_stroke": "#52606d",
    "output_fill": "#e8f7e8",
    "output_stroke": "#2f855a",
    "annotation_fill": "#fff7ed",
    "annotation_stroke": "#d97706",
    "loss": "#7b8794",
}


NODE_SPECS = {
    "input": ("Input PGAA spectrum", "full observed spectrum", "input"),
    "pre": ("Peak-routing preprocessor", "smooth background / line split", "transform"),
    "bg": ("Background-weighted", "free residual emphasis", "transform"),
    "free_enc": ("Background encoder", "free branch", "model"),
    "zf": ("Free latent z_free", "reconstruction code", "free"),
    "pk": ("Peak-weighted", "abundance-relevant lines", "transform"),
    "tr": ("Transformer encoder", "composition branch", "model"),
    "zc": ("Composition latent z_comp", "prediction code", "guided"),
    "head": ("Abundance head", "composition prediction", "model"),
    "yhat": ("y_hat", "predicted abundances", "output"),
    "cat": ("Concatenate", "z_free + z_comp", "free"),
    "dec": ("MLP decoder", "spectrum reconstruction", "free"),
    "xhat": ("x_hat", "reconstructed spectrum", "output"),
    "warm": ("Warmstart init", "", "annotation"),
}


STYLE_FOR_KIND = {
    "input": ("input_fill", "input_stroke"),
    "transform": ("transform_fill", "transform_stroke"),
    "model": ("model_fill", "model_stroke"),
    "free": ("free_fill", "free_stroke"),
    "guided": ("guided_fill", "guided_stroke"),
    "output": ("output_fill", "output_stroke"),
    "annotation": ("annotation_fill", "annotation_stroke"),
}


def rect(x, y, w, h, rx=14):
    return {"x": x, "y": y, "w": w, "h": h, "rx": rx}


def ensure_min_axis_gap(start, size, other_start, min_gap):
    min_start = other_start + size + min_gap
    return max(start, min_start)


def box_center(box):
    return (box["x"] + box["w"] / 2, box["y"] + box["h"] / 2)


def anchor(box, side, offset=0):
    cx, cy = box_center(box)
    if side == "left":
        return (box["x"], cy + offset)
    if side == "right":
        return (box["x"] + box["w"], cy + offset)
    if side == "top":
        return (cx + offset, box["y"])
    if side == "bottom":
        return (cx + offset, box["y"] + box["h"])
    raise ValueError(side)


def render_text(x, y, line1, line2, title=False):
    family = "Georgia, 'Times New Roman', serif"
    size1 = 17 if title else 15
    weight1 = 700 if title else 600
    size2 = 13
    fill1 = COLORS["title"]
    fill2 = COLORS["subtitle"]
    parts = [
        f'<text x="{x}" y="{y - 8}" text-anchor="middle" dominant-baseline="middle" '
        f'style="font:{weight1} {size1}px {family}; fill:{fill1};">{escape(line1)}</text>'
    ]
    if line2:
        parts.append(
            f'<text x="{x}" y="{y + 16}" text-anchor="middle" dominant-baseline="middle" '
            f'style="font:400 {size2}px {family}; fill:{fill2};">{escape(line2)}</text>'
        )
    return "\n".join(parts)


def node_svg(name, box):
    line1, line2, kind = NODE_SPECS[name]
    fill_key, stroke_key = STYLE_FOR_KIND[kind]
    cx, cy = box_center(box)
    return "\n".join(
        [
            f'<rect x="{box["x"]}" y="{box["y"]}" width="{box["w"]}" height="{box["h"]}" rx="{box["rx"]}" ry="{box["rx"]}" '
            f'fill="{COLORS[fill_key]}" stroke="{COLORS[stroke_key]}" stroke-width="2"/>',
            render_text(cx, cy, line1, line2),
        ]
    )


def container_svg(label, box, fill, stroke):
    family = "Georgia, 'Times New Roman', serif"
    return "\n".join(
        [
            f'<rect x="{box["x"]}" y="{box["y"]}" width="{box["w"]}" height="{box["h"]}" rx="22" ry="22" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="2"/>',
            f'<text x="{box["x"] + 28}" y="{box["y"] + 32}" '
            f'style="font:700 17px {family}; fill:{COLORS["title"]};">{escape(label)}</text>',
        ]
    )


def path_svg(points, dashed=False):
    joined = " ".join(
        f'{"M" if i == 0 else "L"} {int(x)} {int(y)}' for i, (x, y) in enumerate(points)
    )
    stroke = COLORS["loss"] if dashed else COLORS["arrow"]
    dash = ' stroke-dasharray="7 6"' if dashed else ""
    marker = ' marker-end="url(#arrow)"' if not dashed else ""
    return {
        "points": [(int(x), int(y)) for x, y in points],
        "dashed": dashed,
        "svg": (
            f'<path d="{joined}" fill="none" stroke="{stroke}" stroke-width="2.4" '
            f'stroke-linecap="round" stroke-linejoin="round"{dash}{marker}/>'
        ),
    }


def label_svg(x, y, text):
    family = "Georgia, 'Times New Roman', serif"
    return {
        "x": x,
        "y": y,
        "text": text,
        "svg": (
            f'<text x="{x}" y="{y}" text-anchor="middle" '
            f'style="font:400 13px {family}; fill:{COLORS["subtitle"]};">{escape(text)}</text>'
        ),
    }


def vertical_chain(nodes, names):
    paths = []
    for a, b in zip(names, names[1:]):
        start = anchor(nodes[a], "bottom")
        end = anchor(nodes[b], "top")
        paths.append(path_svg([start, end]))
    return paths


def horizontal_chain(nodes, names):
    paths = []
    for a, b in zip(names, names[1:]):
        start = anchor(nodes[a], "right")
        end = anchor(nodes[b], "left")
        paths.append(path_svg([start, end]))
    return paths


def extend_point(point, side, distance):
    x, y = point
    if side == "left":
        return (x - distance, y)
    if side == "right":
        return (x + distance, y)
    if side == "top":
        return (x, y - distance)
    if side == "bottom":
        return (x, y + distance)
    raise ValueError(side)


def orthogonalize(points, prefer="horizontal"):
    out = [points[0]]
    current_preference = prefer
    for next_point in points[1:]:
        current = out[-1]
        if current[0] != next_point[0] and current[1] != next_point[1]:
            if current_preference == "horizontal":
                out.append((next_point[0], current[1]))
                current_preference = "vertical"
            else:
                out.append((current[0], next_point[1]))
                current_preference = "horizontal"
        out.append(next_point)
    compact = [out[0]]
    for point in out[1:]:
        if point != compact[-1]:
            compact.append(point)
    return compact


def clean_polyline(points):
    if not points:
        return points
    out = [points[0]]
    for point in points[1:]:
        if point != out[-1]:
            out.append(point)
    changed = True
    while changed and len(out) >= 3:
        changed = False
        compact = [out[0]]
        for i in range(1, len(out) - 1):
            a = compact[-1]
            b = out[i]
            c = out[i + 1]
            if (a[0] == b[0] == c[0]) or (a[1] == b[1] == c[1]):
                changed = True
                continue
            compact.append(b)
        compact.append(out[-1])
        out = compact
    return out


def path_between_points(start, end, source_side, target_side, *waypoints, dashed=False):
    if not waypoints:
        gap = 28
        if source_side in {"top", "bottom"} and target_side in {"top", "bottom"}:
            start_stub = extend_point(start, source_side, gap)
            end_stub = extend_point(end, target_side, gap)
            if source_side == "bottom" and target_side == "top":
                lane_y = max(start_stub[1], end_stub[1]) + gap
            elif source_side == "top" and target_side == "bottom":
                lane_y = min(start_stub[1], end_stub[1]) - gap
            elif source_side == "top" and target_side == "top":
                lane_y = min(start_stub[1], end_stub[1]) - gap
            else:
                lane_y = max(start_stub[1], end_stub[1]) + gap
            return path_svg(
                clean_polyline([start, start_stub, (start_stub[0], lane_y), (end_stub[0], lane_y), end_stub, end]),
                dashed=dashed,
            )
        if source_side in {"left", "right"} and target_side in {"left", "right"}:
            start_stub = extend_point(start, source_side, gap)
            end_stub = extend_point(end, target_side, gap)
            if source_side == "right" and target_side == "left":
                lane_x = max(start_stub[0], end_stub[0]) + gap
            elif source_side == "left" and target_side == "right":
                lane_x = min(start_stub[0], end_stub[0]) - gap
            elif source_side == "left" and target_side == "left":
                lane_x = min(start_stub[0], end_stub[0]) - gap
            else:
                lane_x = max(start_stub[0], end_stub[0]) + gap
            return path_svg(
                clean_polyline([start, start_stub, (lane_x, start_stub[1]), (lane_x, end_stub[1]), end_stub, end]),
                dashed=dashed,
            )
    raw_points = [start]
    first_after_start = waypoints[0] if waypoints else end
    if source_side in {"left", "right"}:
        if first_after_start[1] != start[1]:
            raw_points.append(extend_point(start, source_side, 28))
    else:
        if first_after_start[0] != start[0]:
            raw_points.append(extend_point(start, source_side, 28))
    raw_points.extend(list(waypoints))
    last_before_end = waypoints[-1] if waypoints else start
    if target_side in {"left", "right"}:
        if last_before_end[1] != end[1]:
            raw_points.append(extend_point(end, target_side, 28))
    else:
        if last_before_end[0] != end[0]:
            raw_points.append(extend_point(end, target_side, 28))
    raw_points.append(end)
    prefer = "horizontal" if source_side in {"left", "right"} else "vertical"
    return path_svg(clean_polyline(orthogonalize(raw_points, prefer=prefer)), dashed=dashed)


def path_between(nodes, source, target, source_side, target_side, *waypoints, dashed=False):
    return path_between_points(
        anchor(nodes[source], source_side),
        anchor(nodes[target], target_side),
        source_side,
        target_side,
        *waypoints,
        dashed=dashed,
    )


def output_lane(nodes, source, target):
    return path_between(nodes, source, target, "right", "left")


def warmstart_lane(nodes):
    start = anchor(nodes["warm"], "bottom")
    end = anchor(nodes["tr"], "right")
    outer_x = start[0]
    lane_y = end[1]
    return path_between_points(start, end, "bottom", "right", (outer_x, lane_y))


def pre_to_free_lane(spec):
    nodes = spec["nodes"]
    container = spec["containers"]["Free branch"][2]
    start = anchor(nodes["pre"], "bottom", -60)
    end = (container["x"] + (container["w"] // 2), container["y"])
    container_top = container["y"] - 20
    entry_x = end[0]
    lane_y = container["y"] - 20
    return path_between_points(start, end, "bottom", "top", (start[0], container_top), (entry_x, container_top), (entry_x, lane_y), (end[0], lane_y))


def recon_left_lane(nodes):
    start = anchor(nodes["zf"], "bottom")
    end = anchor(nodes["cat"], "left")
    return path_between_points(start, end, "bottom", "left", (start[0], end[1]),)


def recon_right_lane(nodes):
    start = anchor(nodes["zc"], "left")
    end = anchor(nodes["cat"], "right")
    lane_x = nodes["head"]["x"] - 20
    return path_between_points(start, end, "left", "right", (lane_x, start[1]), (lane_x, end[1]))


def pre_to_comp_lane(spec):
    nodes = spec["nodes"]
    container = spec["containers"]["Composition branch"][2]
    start = anchor(nodes["pre"], "bottom", 60)
    end = (container["x"] + (container["w"] // 2), container["y"])
    container_top = container["y"] - 20
    entry_x = end[0]
    lane_y = container["y"] - 20
    return path_between_points(start, end, "bottom", "top", (start[0], container_top), (entry_x, container_top), (entry_x, lane_y), (end[0], lane_y))


def validate_box(box, label):
    min_x = SAFE_MARGIN
    min_y = SAFE_MARGIN
    max_x = VIEW_W - SAFE_MARGIN
    max_y = VIEW_H - SAFE_MARGIN
    if box["x"] < min_x or box["y"] < min_y or box["x"] + box["w"] > max_x or box["y"] + box["h"] > max_y:
        raise ValueError(f"{label} is outside the safe frame: {box}")


def validate_container_box(box, label):
    min_x = FRAME["x"] + SAFE_MARGIN
    min_y = FRAME["y"] + SAFE_MARGIN
    max_x = FRAME["x"] + FRAME["w"] - SAFE_MARGIN
    max_y = FRAME["y"] + FRAME["h"] - SAFE_MARGIN
    if box["x"] < min_x or box["y"] < min_y or box["x"] + box["w"] > max_x or box["y"] + box["h"] > max_y:
        raise ValueError(f"{label} is outside the main frame: {box}")


def validate_contains(container, child, container_label, child_label):
    if child["x"] < container["x"] or child["y"] < container["y"]:
        raise ValueError(f"{child_label} escapes {container_label}")


def validate_node_grid(box, label):
    if box["x"] % GRID_X != 0 or box["y"] % GRID_Y != 0:
        raise ValueError(f"{label} is off the allowed 1/2H x 1/4W grid: {box}")
    if box["h"] % H != 0 or box["w"] % W != 0:
        raise ValueError(f"{label} is off the H/W size grid: {box}")


def validate_container_grid(box, label):
    if box["x"] % GRID_X != 0 or box["y"] % GRID_Y != 0:
        raise ValueError(f"{label} container is off the allowed 1/2H x 1/4W grid: {box}")
    if box["h"] % GRID_Y != 0 or box["w"] % GRID_X != 0:
        raise ValueError(f"{label} container is off the 1/2H x 1/4W grid sizing: {box}")


def validate_high_level_padding(container, children, label):
    left = min(child["x"] for child in children) - container["x"]
    right = (container["x"] + container["w"]) - max(child["x"] + child["w"] for child in children)
    top = min(child["y"] for child in children) - container["y"]
    bottom = (container["y"] + container["h"]) - max(child["y"] + child["h"] for child in children)
    if left < H // 2 or right < H // 2 or bottom < H // 2 or top < H:
        raise ValueError(
            f"{label} violates required padding left={left} right={right} top={top} bottom={bottom}"
        )


def interval_overlap(a0, a1, b0, b1):
    return max(0, min(a1, b1) - max(a0, b0))


def validate_container_spacing(containers):
    labels = list(containers.keys())
    for i, label_a in enumerate(labels):
        a = containers[label_a]
        for label_b in labels[i + 1:]:
            b = containers[label_b]
            x_overlap = interval_overlap(a["x"], a["x"] + a["w"], b["x"], b["x"] + b["w"])
            y_overlap = interval_overlap(a["y"], a["y"] + a["h"], b["y"], b["y"] + b["h"])
            if x_overlap > 0:
                vertical_gap = max(b["y"] - (a["y"] + a["h"]), a["y"] - (b["y"] + b["h"]))
                if vertical_gap < H:
                    raise ValueError(f"{label_a} and {label_b} are too close vertically: {vertical_gap}")
            if y_overlap > 0:
                horizontal_gap = max(b["x"] - (a["x"] + a["w"]), a["x"] - (b["x"] + b["w"]))
                if horizontal_gap < H:
                    raise ValueError(f"{label_a} and {label_b} are too close horizontally: {horizontal_gap}")


def rects_overlap(a, b):
    return min(a["x"] + a["w"], b["x"] + b["w"]) > max(a["x"], b["x"]) and min(a["y"] + a["h"], b["y"] + b["h"]) > max(a["y"], b["y"])


def expand_rect(box, pad):
    return {"x": box["x"] - pad, "y": box["y"] - pad, "w": box["w"] + 2 * pad, "h": box["h"] + 2 * pad}


def segment_intersects_rect(a, b, rect):
    x1, y1 = a
    x2, y2 = b
    if x1 == x2:
        if not (rect["x"] <= x1 <= rect["x"] + rect["w"]):
            return False
        lo, hi = sorted((y1, y2))
        return min(hi, rect["y"] + rect["h"]) > max(lo, rect["y"])
    if y1 == y2:
        if not (rect["y"] <= y1 <= rect["y"] + rect["h"]):
            return False
        lo, hi = sorted((x1, x2))
        return min(hi, rect["x"] + rect["w"]) > max(lo, rect["x"])
    raise ValueError("Expected orthogonal segment")


def caption_rect(label, box):
    width = max(140, int(len(label) * 9.5))
    return {"x": box["x"] + 18, "y": box["y"] + 10, "w": width, "h": 30}


def label_rect(label):
    width = max(70, int(len(label["text"]) * 7.5))
    return {"x": int(label["x"] - width / 2), "y": int(label["y"] - 14), "w": width, "h": 20}


def validate_caption_clearance(spec, paths, labels):
    obstacles = []
    for container_label, (_, _, box) in spec["containers"].items():
        obstacles.append((f"{container_label} caption", expand_rect(caption_rect(container_label, box), 6)))
    for label in labels:
        obstacles.append((f'label "{label["text"]}"', expand_rect(label_rect(label), 6)))

    for index, path in enumerate(paths):
        points = path["points"]
        for a, b in zip(points, points[1:]):
            for obstacle_label, obstacle in obstacles:
                if segment_intersects_rect(a, b, obstacle):
                    raise ValueError(f"Path {index} intersects {obstacle_label}")


def validate_no_lower_overlaps(nodes):
    labels = list(nodes.keys())
    for i, a_label in enumerate(labels):
        a = nodes[a_label]
        for b_label in labels[i + 1:]:
            b = nodes[b_label]
            if rects_overlap(a, b):
                raise ValueError(f"Lower-level boxes overlap: {a_label} and {b_label}")


def validate_lower_spacing(nodes):
    labels = list(nodes.keys())
    min_gap = H // 2
    for i, a_label in enumerate(labels):
        a = nodes[a_label]
        for b_label in labels[i + 1:]:
            b = nodes[b_label]
            x_overlap = interval_overlap(a["x"], a["x"] + a["w"], b["x"], b["x"] + b["w"])
            y_overlap = interval_overlap(a["y"], a["y"] + a["h"], b["y"], b["y"] + b["h"])
            if x_overlap > 0:
                vertical_gap = max(b["y"] - (a["y"] + a["h"]), a["y"] - (b["y"] + b["h"]))
                if 0 <= vertical_gap < min_gap:
                    raise ValueError(f"Lower-level boxes are too close vertically: {a_label} and {b_label} gap={vertical_gap}")
            if y_overlap > 0:
                horizontal_gap = max(b["x"] - (a["x"] + a["w"]), a["x"] - (b["x"] + b["w"]))
                if 0 <= horizontal_gap < min_gap:
                    raise ValueError(f"Lower-level boxes are too close horizontally: {a_label} and {b_label} gap={horizontal_gap}")


def validate_node_container_relations(nodes, containers):
    ownership = {
        "bg": "Free branch",
        "free_enc": "Free branch",
        "zf": "Free branch",
        "pk": "Composition branch",
        "tr": "Composition branch",
        "zc": "Composition branch",
        "head": "Composition branch",
        "cat": "Reconstruction branch",
        "dec": "Reconstruction branch",
        "xhat": "Reconstruction branch",
    }
    for node_name, box in nodes.items():
        owner = ownership.get(node_name)
        for container_name, container in containers.items():
            overlaps = rects_overlap(box, container)
            if owner == container_name:
                if not overlaps:
                    raise ValueError(f"{node_name} must sit fully inside {container_name}")
            else:
                if overlaps:
                    raise ValueError(f"{node_name} illegally overlaps {container_name}")


def validate_spec(spec):
    paths, labels = build_paths(spec)
    for label, (_, _, box) in spec["containers"].items():
        validate_container_box(box, label)
        validate_container_grid(box, label)
    for name, box in spec["nodes"].items():
        validate_box(box, name)
        validate_node_grid(box, name)
    containers = {label: box for label, (_, _, box) in spec["containers"].items()}
    validate_container_spacing(containers)
    validate_no_lower_overlaps(spec["nodes"])
    validate_lower_spacing(spec["nodes"])
    validate_node_container_relations(spec["nodes"], containers)
    for node_name in ["bg", "free_enc", "zf"]:
        validate_contains(containers["Free branch"], spec["nodes"][node_name], "Free branch", node_name)
    for node_name in ["pk", "tr", "zc", "head"]:
        validate_contains(containers["Composition branch"], spec["nodes"][node_name], "Composition branch", node_name)
    for node_name in ["cat", "dec", "xhat"]:
        validate_contains(containers["Reconstruction branch"], spec["nodes"][node_name], "Reconstruction branch", node_name)
    validate_high_level_padding(
        containers["Free branch"],
        [spec["nodes"][node_name] for node_name in ["bg", "free_enc", "zf"]],
        "Free branch",
    )
    validate_high_level_padding(
        containers["Composition branch"],
        [spec["nodes"][node_name] for node_name in ["pk", "tr", "zc", "head"]],
        "Composition branch",
    )
    validate_high_level_padding(
        containers["Reconstruction branch"],
        [spec["nodes"][node_name] for node_name in ["cat", "dec", "xhat"]],
        "Reconstruction branch",
    )
    validate_caption_clearance(spec, paths, labels)


def variant_spec():
    def side_by_side(
        name,
        title,
        subtitle,
        *,
        input_x,
        pre_x,
        free_x,
        comp_x,
        recon_x,
        top_y=160,
        free_h=440,
        comp_h=570,
        recon_y=800,
        comp_step=130,
        input_units=2,
    ):
        top_y = max(top_y, 280)
        recon_y = max(recon_y, top_y + 640)
        input_w = input_units * UNIT
        free_box_x = free_x - 160
        comp_box_x = comp_x - 80
        recon_box_x = recon_x - 80
        free_node_x = free_box_x + 40
        comp_node_x = comp_box_x + 40
        top_center = (free_box_x + 2 * UNIT + comp_box_x + 2 * UNIT) // 2
        input_y = top_y - 240
        pre_y = top_y - 120
        input_x = top_center - (input_w // 2)
        pre_x = top_center - ((3 * UNIT) // 2)
        free_node_y = top_y + 80
        comp_node_y = top_y + 80
        head_y = comp_node_y + 360
        return {
            "name": name,
            "title": title,
            "subtitle": subtitle,
            "nodes": {
                "input": rect(input_x, input_y, input_w, UNIT),
                "pre": rect(pre_x, pre_y, 3 * UNIT, UNIT),
                "bg": rect(free_node_x, free_node_y, 3 * UNIT, UNIT),
                "free_enc": rect(free_node_x, free_node_y + 120, 3 * UNIT, UNIT),
                "zf": rect(free_node_x, free_node_y + 240, 3 * UNIT, UNIT),
                "pk": rect(comp_node_x, comp_node_y, 3 * UNIT, UNIT),
                "tr": rect(comp_node_x, comp_node_y + 120, 3 * UNIT, UNIT),
                "zc": rect(comp_node_x, comp_node_y + 240, 3 * UNIT, UNIT),
                "head": rect(comp_node_x, head_y, 3 * UNIT, UNIT),
                "yhat": rect(comp_box_x + 360, head_y, 2 * UNIT, UNIT),
                "cat": rect(recon_box_x + 40, recon_y + 80, 2 * UNIT, UNIT),
                "dec": rect(recon_box_x + 40, recon_y + 200, 2 * UNIT, UNIT),
                "xhat": rect(recon_box_x + 240, recon_y + 200, 2 * UNIT, UNIT),
                "warm": rect(comp_box_x + 320, top_y - 120, 2 * UNIT, UNIT, 12),
            },
            "containers": {
                "Free branch": ("free_container_fill", "free_container_stroke", rect(free_box_x, top_y, 4 * UNIT, 440, 22)),
                "Composition branch": ("comp_container_fill", "comp_container_stroke", rect(comp_box_x, top_y, 4 * UNIT, 560, 22)),
                "Reconstruction branch": ("recon_container_fill", "recon_container_stroke", rect(recon_box_x, recon_y, 6 * UNIT, 320, 22)),
            },
            "routes": "split_top",
        }

    def top_down(
        name,
        title,
        subtitle,
        *,
        center_x,
        free_x,
        comp_x,
        recon_x,
        input_y=70,
        pre_y=180,
        branch_y=300,
        comp_h=520,
        recon_y=720,
    ):
        return {
            "name": name,
            "title": title,
            "subtitle": subtitle,
            "nodes": {
                "input": rect(center_x - 80, input_y, 2 * UNIT, UNIT),
                "pre": rect(center_x - 120, pre_y, 4 * UNIT, UNIT),
                "bg": rect(free_x + 40, branch_y + 90, 3 * UNIT, UNIT),
                "free_enc": rect(free_x + 40, branch_y + 200, 3 * UNIT, UNIT),
                "zf": rect(free_x + 40, branch_y + 310, 3 * UNIT, UNIT),
                "pk": rect(comp_x + 40, branch_y + 90, 3 * UNIT, UNIT),
                "tr": rect(comp_x + 40, branch_y + 200, 3 * UNIT, UNIT),
                "zc": rect(comp_x + 40, branch_y + 310, 3 * UNIT, UNIT),
                "head": rect(comp_x + 40, branch_y + 420, 3 * UNIT, UNIT),
                "yhat": rect(comp_x + 380, branch_y + 420, 2 * UNIT, UNIT),
                "cat": rect(recon_x + 80, recon_y + 90, 2 * UNIT, UNIT),
                "dec": rect(recon_x + 80, recon_y + 190, 2 * UNIT, UNIT),
                "xhat": rect(recon_x + 280, recon_y + 190, 2 * UNIT, UNIT),
                "warm": rect(comp_x + 30, branch_y - 40, 2 * UNIT, 48, 12),
            },
            "containers": {
                "Free branch": ("free_container_fill", "free_container_stroke", rect(free_x, branch_y, 4 * UNIT, 390, 22)),
                "Composition branch": ("comp_container_fill", "comp_container_stroke", rect(comp_x, branch_y, 4 * UNIT, comp_h, 22)),
                "Reconstruction branch": ("recon_container_fill", "recon_container_stroke", rect(recon_x, recon_y, 6 * UNIT, 300, 22)),
            },
            "routes": "top_down",
        }

    return [
        side_by_side(
            "0",
            "Focused side-by-side baseline A",
            "Round-5 starts from the least-bad equal-width family and keeps a conservative split corridor",
            input_x=120,
            pre_x=320,
            free_x=720,
            comp_x=1120,
            recon_x=880,
            input_units=3,
        ),
        side_by_side(
            "1",
            "Focused side-by-side baseline B",
            "The lower branch shifts slightly left to shorten both latent routes without changing branch widths",
            input_x=160,
            pre_x=320,
            free_x=720,
            comp_x=1120,
            recon_x=840,
        ),
        side_by_side(
            "2",
            "Focused side-by-side baseline C",
            "The top split is shortened and the reconstruction box is raised slightly to reduce long vertical lanes",
            input_x=160,
            pre_x=320,
            free_x=720,
            comp_x=1120,
            recon_x=840,
            top_y=160,
            recon_y=800,
        ),
        side_by_side(
            "3",
            "Centered reconstruction variant A",
            "The reconstruction package is pulled toward the midpoint between the two latent branches",
            input_x=120,
            pre_x=320,
            free_x=720,
            comp_x=1120,
            recon_x=800,
            comp_h=600,
            comp_step=140,
        ),
        side_by_side(
            "4",
            "Centered reconstruction variant B",
            "This keeps the branch boxes stable and only adjusts lower-branch centering and spacing",
            input_x=160,
            pre_x=320,
            free_x=720,
            comp_x=1120,
            recon_x=840,
            recon_y=800,
        ),
        side_by_side(
            "5",
            "Narrow split corridor variant",
            "The preprocessor sits closer to the branch pair so the two top routing lanes stay short and parallel",
            input_x=160,
            pre_x=320,
            free_x=720,
            comp_x=1120,
            recon_x=840,
            top_y=160,
        ),
        side_by_side(
            "6",
            "Expanded reconstruction variant",
            "The lower package widens its surrounding whitespace while keeping all internal boxes fixed on the unit grid",
            input_x=160,
            pre_x=320,
            free_x=720,
            comp_x=1120,
            recon_x=880,
            recon_y=800,
        ),
        side_by_side(
            "7",
            "Lower free-branch emphasis variant",
            "The free branch retains the same width but the reconstruction package is tuned around the free latent exit lane",
            input_x=120,
            pre_x=320,
            free_x=720,
            comp_x=1120,
            recon_x=840,
            comp_h=590,
        ),
        side_by_side(
            "8",
            "Lower composition-depth variant",
            "The composition stack is slightly deeper while preserving the same reconstruction containment strategy",
            input_x=160,
            pre_x=320,
            free_x=720,
            comp_x=1120,
            recon_x=880,
            comp_h=620,
            comp_step=145,
        ),
        side_by_side(
            "9",
            "Balanced side-by-side final variant",
            "A final blend of the retained 4-5-6 family with centered lower routing and equalized top spacing",
            input_x=160,
            pre_x=320,
            free_x=720,
            comp_x=1120,
            recon_x=840,
            recon_y=800,
        ),
    ]


def build_paths(spec):
    n = spec["nodes"]
    mode = spec["routes"]
    paths = []
    labels = []
    if mode in {"split_top", "split_top_wide", "split_top_compact", "split_top_mirror"}:
        paths.append(path_between(n, "input", "pre", "bottom", "top"))
        if mode == "split_top_mirror":
            paths.append(path_between(n, "pre", "pk", "right", "left", (n["pk"]["x"] - 40, anchor(n["pre"], "right")[1])))
            paths.append(path_between(n, "pre", "bg", "right", "left", (n["bg"]["x"] - 40, anchor(n["pre"], "right")[1])))
            paths.extend(vertical_chain(n, ["pk", "tr", "zc", "head"]))
            paths.append(output_lane(n, "head", "yhat"))
            paths.extend(vertical_chain(n, ["bg", "free_enc", "zf"]))
            paths.append(path_between(n, "warm", "tr", "bottom", "top", dashed=True))
            cat_left = anchor(n["cat"], "top", -40)
            cat_right = anchor(n["cat"], "top", 40)
            paths.append(path_between_points(anchor(n["zf"], "bottom"), cat_left, "bottom", "top", (anchor(n["zf"], "bottom")[0], cat_left[1] - 30), (cat_left[0], cat_left[1] - 30)))
            paths.append(path_between_points(anchor(n["zc"], "bottom"), cat_right, "bottom", "top", (anchor(n["zc"], "bottom")[0], cat_right[1] - 30), (cat_right[0], cat_right[1] - 30)))
            paths.append(path_between(n, "cat", "dec", "bottom", "top"))
            paths.append(path_between(n, "dec", "xhat", "right", "left"))
            paths.append(path_between(n, "zf", "zc", "right", "left", (anchor(n["zf"], "right")[0] + 50, anchor(n["zf"], "right")[1]), (anchor(n["zf"], "right")[0] + 50, anchor(n["zc"], "left")[1]), dashed=True))
            labels.append(label_svg(anchor(n["zf"], "right")[0] + 86, (anchor(n["zf"], "right")[1] + anchor(n["zc"], "left")[1]) / 2, "independence"))
            return paths, labels

        paths.append(pre_to_free_lane(spec))
        paths.append(pre_to_comp_lane(spec))
        paths.extend(vertical_chain(n, ["bg", "free_enc", "zf"]))
        paths.extend(vertical_chain(n, ["pk", "tr", "zc", "head"]))
        paths.append(output_lane(n, "head", "yhat"))
        paths.append(warmstart_lane(n))
        paths.append(recon_left_lane(n))
        paths.append(recon_right_lane(n))
        paths.append(path_between(n, "cat", "dec", "bottom", "top"))
        paths.append(path_between(n, "dec", "xhat", "right", "left"))
        paths.append(path_between(n, "zf", "zc", "right", "left", dashed=True))
        labels.append(label_svg(anchor(n["zf"], "right")[0] + 86, ((anchor(n["zf"], "right")[1] + anchor(n["zc"], "left")[1]) / 2) - 28, "independence"))
        return paths, labels

    if mode == "top_down":
        paths.append(path_between(n, "input", "pre", "bottom", "top"))
        paths.append(path_between(n, "pre", "bg", "bottom", "top", (anchor(n["bg"], "top")[0], anchor(n["pre"], "bottom")[1] + 60)))
        paths.append(path_between(n, "pre", "pk", "bottom", "top", (anchor(n["pk"], "top")[0], anchor(n["pre"], "bottom")[1] + 60)))
        paths.extend(vertical_chain(n, ["bg", "free_enc", "zf"]))
        paths.extend(vertical_chain(n, ["pk", "tr", "zc", "head"]))
        paths.append(output_lane(n, "head", "yhat"))
        paths.append(path_between(n, "warm", "tr", "bottom", "top", dashed=True))
        cat_left = anchor(n["cat"], "top", -40)
        cat_right = anchor(n["cat"], "top", 40)
        paths.append(path_between_points(anchor(n["zf"], "bottom"), cat_left, "bottom", "top", (anchor(n["zf"], "bottom")[0], cat_left[1] - 30), (cat_left[0], cat_left[1] - 30)))
        paths.append(path_between_points(anchor(n["zc"], "bottom"), cat_right, "bottom", "top", (anchor(n["zc"], "bottom")[0], cat_right[1] - 30), (cat_right[0], cat_right[1] - 30)))
        paths.append(path_between(n, "cat", "dec", "bottom", "top"))
        paths.append(path_between(n, "dec", "xhat", "right", "left"))
        paths.append(path_between(n, "zf", "zc", "right", "left", (anchor(n["zf"], "right")[0] + 55, anchor(n["zf"], "right")[1]), (anchor(n["zf"], "right")[0] + 55, anchor(n["zc"], "left")[1]), dashed=True))
        labels.append(label_svg(anchor(n["zf"], "right")[0] + 92, ((anchor(n["zf"], "right")[1] + anchor(n["zc"], "left")[1]) / 2) - 28, "independence"))
        return paths, labels

    if mode == "stacked_comp":
        paths.append(path_between(n, "input", "pre", "bottom", "top"))
        paths.append(path_between(n, "pre", "pk", "bottom", "top"))
        paths.append(path_between(n, "pre", "bg", "left", "top", (anchor(n["bg"], "top")[0], anchor(n["pre"], "left")[1])))
        paths.extend(vertical_chain(n, ["pk", "tr", "zc", "head"]))
        paths.extend(vertical_chain(n, ["bg", "free_enc", "zf"]))
        paths.append(output_lane(n, "head", "yhat"))
        paths.append(path_between(n, "warm", "tr", "bottom", "top", dashed=True))
        cat_left = anchor(n["cat"], "top", -40)
        cat_right = anchor(n["cat"], "top", 40)
        paths.append(path_between_points(anchor(n["zf"], "bottom"), cat_left, "bottom", "top", (anchor(n["zf"], "bottom")[0], cat_left[1] - 30), (cat_left[0], cat_left[1] - 30)))
        paths.append(path_between_points(anchor(n["zc"], "bottom"), cat_right, "bottom", "top", (anchor(n["zc"], "bottom")[0], cat_right[1] - 30), (cat_right[0], cat_right[1] - 30)))
        paths.append(path_between(n, "cat", "dec", "bottom", "top"))
        paths.append(path_between(n, "dec", "xhat", "right", "left"))
        paths.append(path_between(n, "zf", "zc", "right", "left", (anchor(n["zf"], "right")[0] + 55, anchor(n["zf"], "right")[1]), (anchor(n["zf"], "right")[0] + 55, anchor(n["zc"], "left")[1]), dashed=True))
        labels.append(label_svg(anchor(n["zf"], "right")[0] + 92, ((anchor(n["zf"], "right")[1] + anchor(n["zc"], "left")[1]) / 2) - 18, "independence"))
        return paths, labels

    if mode == "triangular":
        paths.append(path_between(n, "input", "pre", "bottom", "top"))
        paths.append(path_between(n, "pre", "bg", "bottom", "top", (anchor(n["bg"], "top")[0], anchor(n["pre"], "bottom")[1] + 60)))
        paths.append(path_between(n, "pre", "pk", "bottom", "top", (anchor(n["pk"], "top")[0], anchor(n["pre"], "bottom")[1] + 60)))
        paths.extend(vertical_chain(n, ["bg", "free_enc", "zf"]))
        paths.extend(vertical_chain(n, ["pk", "tr", "zc"]))
        paths.append(path_between(n, "zc", "head", "bottom", "top", (anchor(n["head"], "top")[0], anchor(n["zc"], "bottom")[1] + 55)))
        paths.append(output_lane(n, "head", "yhat"))
        paths.append(path_between(n, "warm", "tr", "bottom", "top", dashed=True))
        cat_left = anchor(n["cat"], "top", -40)
        cat_right = anchor(n["cat"], "top", 40)
        paths.append(path_between_points(anchor(n["zf"], "bottom"), cat_left, "bottom", "top", (anchor(n["zf"], "bottom")[0], cat_left[1] - 30), (cat_left[0], cat_left[1] - 30)))
        paths.append(path_between_points(anchor(n["zc"], "bottom"), cat_right, "bottom", "top", (anchor(n["zc"], "bottom")[0], cat_right[1] - 30), (cat_right[0], cat_right[1] - 30)))
        paths.append(path_between(n, "cat", "dec", "bottom", "top"))
        paths.append(path_between(n, "dec", "xhat", "right", "left"))
        paths.append(path_between(n, "zf", "zc", "right", "left", (anchor(n["zf"], "right")[0] + 55, anchor(n["zf"], "right")[1]), (anchor(n["zf"], "right")[0] + 55, anchor(n["zc"], "left")[1]), dashed=True))
        labels.append(label_svg(anchor(n["zf"], "right")[0] + 92, (anchor(n["zf"], "right")[1] + anchor(n["zc"], "left")[1]) / 2, "independence"))
        return paths, labels

    raise ValueError(mode)


def build_svg(spec):
    paths, labels = build_paths(spec)
    width, height = VIEW_W, VIEW_H
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img">',
        "<defs>",
        '<marker id="arrow" markerWidth="5.5" markerHeight="5.5" refX="5" refY="2.75" orient="auto">',
        f'<path d="M 0 0 L 5.5 2.75 L 0 5.5 z" fill="{COLORS["arrow"]}"/>',
        "</marker>",
        "</defs>",
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    for label, (fill_key, stroke_key, box) in spec["containers"].items():
        parts.append(container_svg(label, box, COLORS[fill_key], COLORS[stroke_key]))
    for name, box in spec["nodes"].items():
        parts.append(node_svg(name, box))
    parts.extend(path["svg"] for path in paths)
    parts.extend(label["svg"] for label in labels)
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def build_mmd(spec):
    direction = "LR" if spec["routes"].startswith("split_top") else "TB"
    return f"""%%{{init: {{'flowchart': {{'curve': 'linear', 'nodeSpacing': 36, 'rankSpacing': 64}} }} }}%%
flowchart {direction}
    X["Input PGAA spectrum"]:::input
    PR["Peak-routing preprocessor"]:::transform

    subgraph FREE["Free branch"]
        direction TB
        BG["Background-weighted"]:::transform
        FE["Background encoder"]:::model
        ZF["Free latent z_free"]:::free
        BG --> FE --> ZF
    end

    subgraph COMP["Composition branch"]
        direction TB
        PK["Peak-weighted"]:::transform
        TR["Transformer encoder"]:::model
        ZC["Composition latent z_comp"]:::guided
        HEAD["Abundance head"]:::model
        PK --> TR --> ZC --> HEAD
    end

    Y["y_hat"]:::output

    subgraph RECON["Reconstruction branch"]
        direction TB
        CAT["Concatenate"]:::free
        DEC["MLP decoder"]:::free
        XH["x_hat"]:::output
        CAT --> DEC --> XH
    end

    W["Warmstart init"]:::annotation
    IND["Independence penalty"]:::loss

    X --> PR
    PR --> BG
    PR --> PK
    W -.-> TR
    HEAD --> Y
    ZF --> CAT
    ZC --> CAT
    ZF -.-> IND
    ZC -.-> IND

classDef input fill:#e8f1ff,stroke:#3b82c4,stroke-width:1px,color:#111
classDef transform fill:#fff4cc,stroke:#c69214,stroke-width:1px,color:#111
classDef model fill:#f6f7f9,stroke:#52606d,stroke-width:1px,color:#111
classDef guided fill:#f6e7a8,stroke:#b68a14,stroke-width:1px,color:#111
classDef free fill:#f3e8ff,stroke:#8b5fd6,stroke-width:1px,color:#111
classDef annotation fill:#fff7ed,stroke:#d97706,stroke-width:1px,color:#111
classDef loss fill:#f8fafc,stroke:#7b8794,stroke-width:1px,color:#111
classDef output fill:#e8f7e8,stroke:#2f855a,stroke-width:1px,color:#111
"""


def build_readme(specs):
    lines = [
        "# Dual-Head Paper Graph Examples",
        "",
        "This folder contains 10 paper-style layout variants for the same dual-head peak-routing architecture.",
        "Each example is available as `N.svg` and `N.mmd`, where `N` runs from `0` to `9`.",
        "",
        "## Round",
        "",
        "This is the fifth comparison round.",
        "The previous round rated only `4`, `5`, and `6` as the least-bad group, with every top-down variant rejected more strongly.",
        "This batch therefore keeps only the retained side-by-side family derived from `4`, `5`, and `6`, and targets four failure modes explicitly:",
        "- arrows crossing captions or labels",
        "- boxes or labels too close to the frame or cut off",
        "- child boxes and containers drifting off the alignment grid",
        "- simple arrows with extra stubs or backtracking bends",
        "",
        "## Variants",
        "",
    ]
    for spec in specs:
        lines.append(f'- `{spec["name"]}`: {spec["title"]}. {spec["subtitle"]}')
    lines.append("")
    lines.append("Use these for side-by-side evaluation of routing, alignment, container placement, and branch emphasis.")
    return "\n".join(lines) + "\n"


def main():
    specs = variant_spec()
    ROOT.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        validate_spec(spec)
        (ROOT / f'{spec["name"]}.svg').write_text(build_svg(spec), encoding="utf-8")
        (ROOT / f'{spec["name"]}.mmd').write_text(build_mmd(spec), encoding="utf-8")
    (ROOT / "README.md").write_text(build_readme(specs), encoding="utf-8")


if __name__ == "__main__":
    main()
