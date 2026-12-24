"""Offline scene 3 conversion. Run directly with Python 3.10+."""
import argparse
import csv
import json
import math
import uuid
from collections import Counter, defaultdict
from datetime import datetime
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "assets/configs"


def read_json(path):
    return path.read_text(encoding="utf-8-sig")


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def records(path):
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("gb18030")
    reader = csv.DictReader(text.splitlines(), strict=True)
    if not reader.fieldnames:
        raise ValueError(f"{path.name} 空文件")
    reader.fieldnames = [name.strip().lower() for name in reader.fieldnames]
    if len(set(reader.fieldnames)) != len(reader.fieldnames):
        raise ValueError("重复列名")
    return reader


def number(value):
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("非有限数值")
    return x


def stop_time(path, cfg):
    start = prev = stop = None
    moved = False
    for row in records(path):
        t = datetime.fromisoformat(row["仿真时间"].strip())
        if prev is not None and t <= prev:
            raise ValueError("轨迹时间未递增")
        start = start or t
        prev = t
        if abs(number(row["速度"])) > cfg["stop_speed"]:
            moved = True
            stop = None
        elif moved and stop is None:
            stop = t
    if stop is None or (prev-stop).total_seconds() < cfg["min_stop_seconds"]:
        raise ValueError(f"{path.name} 未确认最终停车")
    return start, stop


def duration(folder, cfg):
    times = []
    for i in range(1, 4):
        files = [p for p in folder.glob("*.csv") if p.stem.endswith(f"_{i}")]
        if len(files) != 1:
            raise ValueError(f"搜索体{i}轨迹缺失或重复")
        times.append(stop_time(files[0], cfg))
    if len({t[0] for t in times}) != 1:
        raise ValueError("轨迹起始时刻不一致")
    return [(end-start).total_seconds() for start, end in times]


def targets(path, end):
    reader = records(path)
    if not {"仿真时间", "源id", "目标id"} <= set(reader.fieldnames):
        raise ValueError("探测表头缺少仿真时间、源Id或目标Id")
    found = set()
    for row in reader:
        if row["源id"].strip() not in {"1", "2", "3"}:
            continue
        if 0 <= number(row["仿真时间"]) <= end:
            key = row["目标id"].strip()
            if not key:
                raise ValueError("目标Id为空")
            found.add(key)
    if len(found) > 6:
        raise ValueError("出现超过6个目标Id，请核对目标范围")
    return sorted(found)


def distance(a, b):
    # Short local offsets in metres.
    east = (a[0]-b[0])*math.cos(math.radians((a[1]+b[1])/2))
    return 111195 * math.hypot(east, a[1]-b[1])


def coordinates(path, detection):
    parts = (path.stem if detection else path.name).split("_")[-6:]
    if len(parts) != 6:
        raise ValueError("坐标不足")
    values = list(map(number, parts))
    points = tuple(zip(values[::2], values[1::2]))
    if any(abs(x)>180 or abs(y)>90 for x,y in points):
        raise ValueError("经纬度越界")
    return points


def build_catalog(tracks, cfg, tolerance):
    manual = cfg.get("position_catalog_path")
    reference = ROOT / (manual or "data/proxy/position_catalog.csv")
    refs = list(records(reference)) if manual or reference.exists() else []
    anchors = [(number(r["longitude"]), number(r["latitude"])) for r in refs]
    if manual:
        positions = refs
    else:
        # Most frequent trajectory coordinate represents a cluster; never use
        # detection-only coordinates to invent additional starting positions.
        freq = Counter(pt for _, points in tracks for pt in points)
        centers = []
        for pt in sorted(freq, key=lambda x: (-freq[x], x)):
            if not any(distance(pt,c) <= tolerance for c in centers):
                centers.append(pt)
                if len(centers) > 128:
                    raise ValueError("自动识别超过128个位置，请核查容差或指定位置目录")
        if len(centers) < 3:
            raise ValueError("识别到的位置不足3个，请核查轨迹文件名或降低容差")
        x = sum(c[0] for c in centers)/len(centers)
        y = sum(c[1] for c in centers)/len(centers)
        # Clockwise from the north-west, matching the proxy perimeter sequence.
        start = min(centers, key=lambda c: (c[0]-min(a[0] for a in centers))**2 +
                    (c[1]-max(a[1] for a in centers))**2)
        def angle(c):
            return math.atan2(c[0]-x, c[1]-y)
        centers.sort(key=lambda c: ((angle(c)-angle(start)) % math.tau, c))
        matched = {}
        for c in centers:
            hits = [i for i,a in enumerate(anchors) if distance(c,a)<=tolerance]
            if len(hits)==1 and hits[0] not in matched:
                matched[hits[0]] = c
        if len(matched)==len(centers):
            centers = [matched[i] for i in sorted(matched)]
        names = {c:refs[i]["point_id"] for i,c in matched.items()}
        positions = [dict(point_id=names.get(c, f"S{i+1:02}"), longitude=c[0], latitude=c[1])
                     for i,c in enumerate(centers)]
    if len(positions)<3 or len({p["point_id"] for p in positions})!=len(positions):
        raise ValueError("位置目录不足3点或编号重复")
    points = [(number(p["longitude"]),number(p["latitude"])) for p in positions]
    if any(distance(a,b)<=tolerance for i,a in enumerate(points) for b in points[:i]):
        raise ValueError("位置重复或容差过大，请降低 position_tolerance_m")
    return positions, points


def convert(cfg):
    source = ROOT / cfg["input_dir"]
    tracks, detections = source / "轨迹", source / "探测"
    if not tracks.is_dir() or not detections.is_dir():
        raise ValueError("请设置包含轨迹、探测两个目录的 input_dir")
    for key in ("stop_speed", "min_stop_seconds"):
        if number(cfg[key]) < 0:
            raise ValueError(key)
    out = ROOT / "data/simulation_processed" / (datetime.now().strftime("run_%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    tolerance = number(cfg.get("position_tolerance_m", 10))
    policy = cfg.get("missing_detection", "unknown")
    if tolerance < 0 or policy not in ("unknown", "zero"):
        raise ValueError("坐标容差或探测缺失策略不合法")
    issues = []
    counts = Counter()

    def scan(paths, kind):
        for path in paths:
            counts[kind] += 1
            try:
                yield path, coordinates(path, kind=="detections")
            except ValueError as exc:
                issues.append((kind, path.name, str(exc)))

    entries = list(scan((p for p in tracks.iterdir() if p.is_dir()), "tracks"))
    positions, points = build_catalog(entries, cfg, tolerance)
    n = len(points)
    mapping = {}

    def locate(pt):
        if pt not in mapping:
            hits = [i for i,c in enumerate(points) if distance(pt,c)<=tolerance]
            if len(hits)!=1:
                raise ValueError(f"坐标 {pt} 匹配到 {len(hits)} 个位置")
            mapping[pt] = hits[0]
        return mapping[pt]

    def index(entries, kind):
        result = defaultdict(list)
        for path, coords in entries:
            try:
                result[tuple(map(locate, coords))].append(path)
            except ValueError as exc:
                issues.append((kind, path.name, str(exc)))
        return result

    tr = index(entries, "tracks")
    det = index(scan((p for p in detections.iterdir() if p.is_file() and p.suffix.lower()==".csv"),
                     "detections"), "detections")
    unsafe_missing = any(row[0]=="detections" for row in issues)
    labels = {}
    for state in sorted(tr.keys() | det.keys()):
        a, b = tr[state], det[state]
        if len(a) != 1 or len(b) != 1:
            issues.append((state, "|".join(p.name for p in a+b), f"轨迹目录 {len(a)}，探测文件 {len(b)}"))
            counts["unpaired_or_duplicate"] += 1
        if len(set(state)) < 3:
            counts["overlap"] += 1
        elif len(a) == len(b) == 1:
            labels[state] = (a[0], b[0])
        elif len(a)==1 and not b and policy=="zero" and not unsafe_missing:
            labels[state] = (a[0], None)
            counts["assumed_zero_detection"] += 1

    def table(name, fields, rows):
        with (out / name).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(fields)
            writer.writerows(rows)

    table("position_catalog.csv", ["point_id","longitude","latitude"],
          ((p["point_id"], *pt) for p,pt in zip(positions,points)))
    table("coordinate_mapping.csv", ["longitude","latitude","point_id","offset_m"],
          ((*pt,positions[i]["point_id"],round(distance(pt,points[i]),4)) for pt,i in sorted(mapping.items())))

    def details():
        for state, (folder, path) in labels.items():
            try:
                stops = duration(folder, cfg)
                end = max(stops)
                ids = targets(path, end) if path else []
            except (ValueError, KeyError, TypeError, AttributeError, OSError, csv.Error) as exc:
                issues.append((state, folder.name, str(exc)))
                continue
            label = int(end <= 2100 and len(ids) == 6)
            confirmed[state] = label
            counts[f"label{label}"] += 1
            yield (*state, *stops, end, len(ids), "|".join(ids), label)

    confirmed = {}
    table("simulation_details.csv", "i1 i2 i3 stop1_s stop2_s stop3_s duration_s target_count target_ids label".split(), details())
    table("issues.csv", ["state_or_source","name","reason"], issues)
    missing = n*(n-1)*(n-2)-len(confirmed)
    def rows():
        for state in product(range(n), repeat=3):
            valid = len(set(state)) == 3
            if valid and state not in confirmed:
                continue
            coords = [positions[i][k] for i in state for k in ("point_id","longitude","latitude")]
            yield (*state, *coords, int(valid), confirmed.get(state, ""))

    headers = ["i1","i2","i3"] + [f"{key}_{i}" for i in (1,2,3) for key in ("point_id","longitude","latitude")]
    table("decision_space.csv", headers + ["is_valid","label"], rows())
    table("missing_states.csv", ["i1","i2","i3"],
          (st for st in product(range(n),repeat=3) if len(set(st))==3 and st not in confirmed))
    space = json.loads(read_json(CONFIGS / "decision_space_config.json"))
    # Domain resolves paths from three parents above the config (here: data/).
    invalid = n**3-n*(n-1)*(n-2)
    space.update(num_positions=n, normalization={
        f"{axis}_{op.__name__}":op(pt[i] for pt in points)
        for i,axis in enumerate(("longitude","latitude")) for op in (min,max)},
        position_catalog_path=f"simulation_processed/{out.name}/position_catalog.csv",
                 decision_space_path=f"simulation_processed/{out.name}/decision_space.csv",
                 grid=dict(total_states=len(confirmed)+invalid, valid_states=len(confirmed),
                           invalid_states=invalid, missing_states=missing, theoretical_states=n**3))
    dump(out / "decision_space_config.json", space)
    dump(out / "conversion_report.json", dict(num_positions=n, counts=counts, grid=space["grid"], config=cfg,
         issues=len(issues), complete=not missing and not issues, time_limit_s=2100,
         search_paths={key:(out / filename).relative_to(ROOT).as_posix() for key, filename in
                       [("decision_space_path","decision_space.csv"),("decision_space_config_path","decision_space_config.json")]}))
    print(out, space["grid"], counts, "异常", len(issues))
    if not confirmed:
        raise ValueError("无可用场景，请勿切换数据源，检查 issues.csv")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=CONFIGS / "simulation_conversion_config.json")
    parser.add_argument("--input", type=Path)
    args = parser.parse_args()
    config = json.loads(read_json(args.config))
    if args.input:
        config["input_dir"] = str(args.input)
    convert(config)

