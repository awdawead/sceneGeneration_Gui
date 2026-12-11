from __future__ import annotations

from pathlib import Path
import math


def _draw_query_segment(draw, start, end, point):
    """Draw a chronological edge; dashed jumps do not imply intermediate visits."""
    if point.kind == "refinement":
        color, dash = "#c592ff", (2, 4)
    elif point.action == 8:
        color, dash = "#ffb55e", (8, 5)
    else:
        color, dash = "#59b8ff", None
    dx, dy = end[0]-start[0], end[1]-start[1]
    distance = math.hypot(dx, dy)
    if distance < 1:
        return
    ux, uy = dx/distance, dy/distance
    if dash is None:
        draw.line((start, end), fill=color, width=2)
    else:
        offset = 0
        while offset < distance:
            tail = min(distance, offset+dash[0])
            draw.line(((start[0]+ux*offset, start[1]+uy*offset),
                       (start[0]+ux*tail, start[1]+uy*tail)), fill=color, width=2)
            offset += sum(dash)
    size = min(8, distance*0.3)
    anchor = (start[0]+dx*0.64, start[1]+dy*0.64)
    draw.polygon((anchor,
                  (anchor[0]-size*ux+size*0.5*uy, anchor[1]-size*uy-size*0.5*ux),
                  (anchor[0]-size*ux-size*0.5*uy, anchor[1]-size*uy+size*0.5*ux)), fill=color)


def export_demo_animation(path: Path, points: list[object], title: str, bounds=(0, 2, 0, 2), seeds=(), by_round=False, show_path=False) -> None:
    """Write compact GIF/PNG previews from recorded points using Pillow."""
    from PIL import Image, ImageDraw

    frames: list[Image.Image] = []
    a_min, a_max, b_min, b_max = bounds
    ends = list(range(1, len(points) + 1, max(1, math.ceil(len(points) / 48))))
    if points and (not ends or ends[-1] != len(points)):
        ends.append(len(points))
    if by_round:
        round_ends = [i for i in range(1, len(points)) if points[i - 1].decision != points[i].decision]
        if points:
            round_ends.append(len(points))
        ends = round_ends[::max(1, math.ceil(len(round_ends) / 48))]
        if round_ends and ends[-1] != round_ends[-1]:
            ends.append(round_ends[-1])
    for end in ends:
        image = Image.new("RGB", (640, 410), "#061a2b")
        draw = ImageDraw.Draw(image)
        draw.text((24, 18), title, fill="#e6f4ff")
        draw.rectangle((58, 52, 600, 310), outline="#2b607d", width=2)
        visible = points[:end]
        coordinates = [(58 + int((point.a - a_min) / max(1e-9, a_max - a_min) * 542),
                        310 - int((point.b - b_min) / max(1e-9, b_max - b_min) * 258))
                       for point in visible]
        if show_path:
            for previous, current, point in zip(coordinates, coordinates[1:], visible[1:]):
                _draw_query_segment(draw, previous, current, point)
        for point, (x, y) in zip(visible, coordinates):
            color = "#ec4899" if point.target_value == 1 else "#2563eb"
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=color)
        if show_path and coordinates:
            x, y = coordinates[0]
            draw.rectangle((x-7, y-7, x+7, y+7), outline="#4de3a5", width=2)
            draw.text((min(545, x+8), max(54, y-17)), "START 1", fill="#4de3a5")
            x, y = coordinates[-1]
            draw.polygon(((x,y-8), (x+8,y), (x,y+8), (x-8,y)), outline="white", width=2)
            draw.text((min(535, x+8), min(292, y+7)), f"END {end}", fill="white")
            every = max(1, math.ceil(len(visible)/35))
            for index in range(every, max(1, len(visible)-1), every):
                x, y = coordinates[index]
                draw.text((max(58, min(575, x+5)), max(54, min(294, y-14))),
                          str(index+1), fill="#e6f4ff")
        draw.text((58, 323), f"a: {a_min:g} .. {a_max:g} | b: {b_min:g} .. {b_max:g} | queries: {end}", fill="#e6f4ff")
        legend = ("Solid: policy | Dashed: global jump | Dotted: refinement"
                  if show_path else "Blue: label 0 | Pink: label 1 | Pink ring: initial")
        draw.text((24, 350), legend, fill="#a8c8db")
        draw.text((24, 370), "Arrows and numbers: request order; no implied intermediate queries."
                  if show_path else "Local expansion: up to 3 neighbors; random exploration: up to 1 point.", fill="#a8c8db")
        if end == len(points):
            for seed in seeds:
                x = 58 + int((seed.a - a_min) / (a_max - a_min) * 542)
                y = 310 - int((seed.b - b_min) / (b_max - b_min) * 258)
                draw.ellipse((x - 7, y - 7, x + 7, y + 7), outline="#ec4899", width=2)
        frames.append(image)
    if frames:
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=90, loop=0)
        frames[-1].save(path.with_suffix(".png"))
