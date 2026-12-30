"""联机生机值耗尽时，往中间走、确认离开白线，打开背包逐格丢物品。"""
from __future__ import annotations

import json
import cv2
import numpy as np

from starvale.paths import app_root
from starvale.agent.tree_chopping.line import observe_line_route, segment_line_route
from starvale.agent.glenn_sell_plan import canonicalize_known_fish, is_aquatic_category
from starvale.agent.coastal.ocean_mask import segment_open_ocean
from starvale.agent.coastal_vision import detect_ocean_side

DROP_KEYWORDS = ("丢在地上", "丢弃", "扔掉", "放下")
DROP_ALL_KEYWORDS = ("丢下全部", "全部丢下")
BLOCKED_KEYWORDS = (
    "周围没有空间堆放物品了", "周围没有空间", "没有空间堆放", "没有空间", "没空间",
    # OCR 会漏掉被高亮的「没」字（实测："周围"+"有空间堆放物品"），这两个片段还能兜住
    "空间堆放", "堆放物品",
    "没空位置", "没有空位置", "没有空位", "空间不足", "无法放置", "这里无法放置",
    "位置不足", "放不下",
)
CONFIRM_KEYWORDS = ("确定", "确认", "知道了", "关闭")
_OPPOSITE = {"forward": "backward", "backward": "forward", "left": "right", "right": "left"}


def _config() -> dict:
    path = app_root() / "config" / "drop-fish.json"
    if not path.is_file():
        return {"enabled": False}
    try:
        cfg = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(cfg, dict):
            return {"enabled": False}
    except Exception:
        return {"enabled": False}
    cfg.setdefault("enabled", True)
    cfg.setdefault("max_drops", 1000)
    cfg.setdefault("walk_to_beach_seconds", 1.0)
    cfg.setdefault("inland_walk_seconds", 2.0)
    cfg.setdefault("move_on_blocked_seconds", 0.4)
    cfg.setdefault("coastal_move_key", "backward")
    cfg.setdefault("inland_move_key", "forward")
    cfg.setdefault("line_clear_step_seconds", 0.4)
    cfg.setdefault("line_clear_max_steps", 8)
    cfg.setdefault("line_clear_distance_px", 180)
    cfg.setdefault("coastal_clear_step_seconds", 0.5)
    cfg.setdefault("coastal_clear_max_steps", 8)
    cfg.setdefault("ocean_clear_distance_px", 100)
    cfg.setdefault("ocean_clear_ratio", 0.01)
    cfg.setdefault("max_blocked_moves", 50)
    cfg.setdefault("max_passes", 40)
    # 1920x1080 截图中背包第一格 (1400,132) 换算到 1280x720 采集坐标
    cfg.setdefault("grid_origin", [933, 100])
    cfg.setdefault("grid_step", [69, 69])
    cfg.setdefault("grid_cols", 4)
    cfg.setdefault("grid_rows", 8)
    # 1280x720 采集坐标：第一次按钮、滑条出现后下移的第二次按钮
    cfg.setdefault("drop_button_1", [746, 475])
    cfg.setdefault("drop_button_2", [673, 553])
    return cfg


def _move(runtime, key: str, seconds: float) -> bool:
    if seconds <= 0:
        return True
    if runtime.stopped:
        return False
    return bool(runtime.hold_key(key, seconds))


def _move_tracked(runtime, key: str, seconds: float, moves: list) -> None:
    if seconds <= 0:
        return
    _move(runtime, key, seconds)
    moves.append((key, seconds))


def _return_moves(runtime, moves: list) -> None:
    for key, seconds in reversed(moves):
        _move(runtime, _OPPOSITE.get(key, "backward"), seconds)


def _near_white_line(runtime, frame, cfg, *, fail_closed: bool = True) -> bool:
    """角色当前是否在白线附近（脚下、经过身体列，或中心 180px 内有白线像素）。"""
    if frame is None:
        return False
    try:
        view = observe_line_route(frame)
        if bool(getattr(view, "under_feet", False)):
            return True
        rail_x = getattr(view, "rail_x", None)
        if rail_x is not None and abs(float(rail_x) - 640.0) < 90.0:
            return True

        line, _, _ = segment_line_route(frame)
        if line is None or getattr(line, "size", 0) == 0:
            return False
        h, w = line.shape[:2]
        cx = int(round(640.0 * w / 1280.0))
        cy = int(round(450.0 * h / 720.0))
        rad = int(round(float(cfg.get("line_clear_distance_px", 180)) * min(w / 1280.0, h / 720.0)))
        x0, x1 = max(0, cx - rad), min(w, cx + rad + 1)
        y0, y1 = max(0, cy - rad), min(h, cy + rad + 1)
        ys, xs = np.nonzero(line[y0:y1, x0:x1])
        if len(xs) == 0:
            return False
        ys = ys + y0
        xs = xs + x0
        return bool(((xs - cx) ** 2 + (ys - cy) ** 2).min() <= rad * rad)
    except Exception as err:
        runtime.log(f"白线检测失败：{err}", detail=True)
        return fail_closed


def _ocean_near_player(runtime, frame, cfg, ocean_side: str | None = None) -> tuple[bool, str | None]:
    """Whether the player centre is in/too close to the sea, plus detected ocean side."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return True, ocean_side
    try:
        ocean = segment_open_ocean(frame, tracker=None, use_ai=True)
        side = ocean_side or detect_ocean_side(frame, ocean_mask=ocean)
        if ocean is None or getattr(ocean, "size", 0) == 0:
            return True, side
        h, w = ocean.shape[:2]
        cx = int(round(640.0 * w / 1280.0))
        cy = int(round(450.0 * h / 720.0))
        rad = int(round(float(cfg.get("ocean_clear_distance_px", 150)) * min(w / 1280.0, h / 720.0)))
        roi = ocean[max(0, cy - rad):min(h, cy + rad + 1), max(0, cx - rad):min(w, cx + rad + 1)]
        ratio = float(np.count_nonzero(roi)) / max(1, roi.size)
        return ratio > float(cfg.get("ocean_clear_ratio", 0.02)), side
    except Exception as err:
        runtime.log(f"海面安全检测失败，按不安全处理：{err}", detail=True)
        return True, ocean_side


def _safe_drop_position(runtime, frame, cfg, mode: str, ocean_side: str | None = None) -> tuple[bool, str | None]:
    """Both modes must be off the white line; coastal also must be away from sea water."""
    if frame is None or getattr(frame, "size", 0) == 0:
        return False, ocean_side
    if mode == "inland":
        if _near_white_line(runtime, frame, cfg, fail_closed=True):
            return False, ocean_side
        return True, ocean_side
    near_water, side = _ocean_near_player(runtime, frame, cfg, ocean_side)
    return (not near_water), side


def _ensure_safe_drop_position(
    runtime,
    cfg: dict,
    mode: str,
    away_key: str,
    moves: list,
    ocean_side: str | None,
    *,
    step_seconds: float | None = None,
    max_steps: int | None = None,
) -> tuple[bool, str | None]:
    """Move inland until safe; coastal mode also tries along-shore directions if blocked."""
    if step_seconds is None:
        step_seconds = float(cfg.get("coastal_clear_step_seconds", 0.5)) if mode == "coastal" else float(
            cfg.get("line_clear_step_seconds", 0.4)
        )
    if max_steps is None:
        max_steps = int(cfg.get("coastal_clear_max_steps", 16)) if mode == "coastal" else int(
            cfg.get("line_clear_max_steps", 8)
        )
    candidates = [away_key]
    if mode == "coastal":
        candidates.extend([k for k in ("forward", "backward") if k != away_key])
    for key in candidates:
        trial_start = len(moves)
        for _ in range(max(1, int(max_steps))):
            frame = runtime.capture()
            safe, ocean_side = _safe_drop_position(runtime, frame, cfg, mode, ocean_side)
            if safe:
                runtime.log("已找到安全丢鱼位置。", detail=True)
                return True, ocean_side
            if runtime.stopped:
                return False, ocean_side
            _move_tracked(runtime, key, step_seconds, moves)
        frame = runtime.capture()
        safe, ocean_side = _safe_drop_position(runtime, frame, cfg, mode, ocean_side)
        if safe:
            runtime.log("已找到安全丢鱼位置。", detail=True)
            return True, ocean_side
        # Undo this direction's trial before trying the next one.
        for k, sec in reversed(moves[trial_start:]):
            _move(runtime, _OPPOSITE.get(k, "backward"), sec)
        del moves[trial_start:]
    frame = runtime.capture()
    safe, ocean_side = _safe_drop_position(runtime, frame, cfg, mode, ocean_side)
    return safe, ocean_side


def _line_perpendicular_key(frame, away_key: str, cfg) -> str:
    """根据附近白线像素的主方向，返回垂直白线的四个方向键之一。"""
    try:
        line, _, _ = segment_line_route(frame)
        if line is None or getattr(line, "size", 0) == 0:
            return away_key
        h, w = line.shape[:2]
        cx = int(round(640.0 * w / 1280.0))
        cy = int(round(450.0 * h / 720.0))
        rad = int(round(220.0 * min(w / 1280.0, h / 720.0)))
        x0, x1 = max(0, cx - rad), min(w, cx + rad + 1)
        y0, y1 = max(0, cy - rad), min(h, cy + rad + 1)
        ys, xs = np.nonzero(line[y0:y1, x0:x1])
        if len(xs) < 40:
            return away_key
        pts = np.column_stack((xs + x0, ys + y0)).astype(np.float32)
        mean = pts.mean(axis=0)
        cov = np.cov((pts - mean).T)
        _vals, vecs = np.linalg.eigh(cov)
        v = vecs[:, -1]
        px, py = -float(v[1]), float(v[0])
        norm = (px * px + py * py) ** 0.5
        if norm <= 1e-6:
            return away_key
        px, py = px / norm, py / norm

        away_vec = {
            "forward": (0.0, -1.0),
            "backward": (0.0, 1.0),
            "left": (-1.0, 0.0),
            "right": (1.0, 0.0),
        }.get(away_key, (0.0, -1.0))
        if px * away_vec[0] + py * away_vec[1] < 0.0:
            px, py = -px, -py
        if abs(px) >= abs(py):
            return "right" if px > 0 else "left"
        return "backward" if py > 0 else "forward"
    except Exception:
        return away_key


def _leave_white_line(runtime, frame, moves: list, cfg: dict, away_key: str) -> bool:
    """尝试四个方向，直到真正离开白线；失败的方向会原路退回再试下一个。"""
    if not _near_white_line(runtime, frame, cfg):
        return True
    step = float(cfg.get("line_clear_step_seconds", 0.4))
    per_dir = max(2, int(cfg.get("line_clear_steps_per_direction", 4)))
    if away_key in ("forward", "backward"):
        candidates = [away_key, "left", "right", _OPPOSITE.get(away_key, "backward")]
    else:
        candidates = [away_key, "forward", "backward", _OPPOSITE.get(away_key, "right")]

    for key in candidates:
        trial_start = len(moves)
        for _ in range(per_dir):
            _move_tracked(runtime, key, step, moves)
            cap = runtime.capture()
            if cap is None:
                return False
            if not _near_white_line(runtime, cap, cfg):
                return True
        # 这个方向没走白线，退回原处换方向
        for k, sec in reversed(moves[trial_start:]):
            _move(runtime, _OPPOSITE.get(k, key), sec)
        del moves[trial_start:]
        frame = runtime.capture()
        if frame is None:
            return False
        if not _near_white_line(runtime, frame, cfg):
            return True
    return False


def _standing_on_line(runtime, frame) -> bool:
    if frame is None:
        return False
    try:
        view = observe_line_route(frame)
        if bool(getattr(view, "under_feet", False)):
            return True
        rail_x = getattr(view, "rail_x", None)
        return rail_x is not None and abs(float(rail_x) - 640.0) < 55.0
    except Exception:
        return False


def _return_to_line(runtime, moves: list, cfg: dict, mode: str) -> bool:
    """原路返回；每走一段就扫描白线，一旦看到就停止返回并重置记忆位置。"""
    if mode != "inland":
        _return_moves(runtime, moves)
        return False
    for key, seconds in reversed(moves):
        _move(runtime, _OPPOSITE.get(key, "backward"), seconds)
        frame = runtime.capture()
        if _standing_on_line(runtime, frame):
            runtime.log("返回途中看到白线，重置返回位置。")
            moves.clear()
            return True
    return False


def _restore_line(runtime, moves: list, cfg: dict, mode: str) -> None:
    """丢完已原路返回；若仍看不到白线，继续沿返回方向找一小段。"""
    if mode != "inland" or not moves:
        return
    frame = runtime.capture()
    if frame is not None and _near_white_line(runtime, frame, cfg):
        return
    ret_key = _OPPOSITE.get(moves[0][0], "backward")
    step = float(cfg.get("line_clear_step_seconds", 0.4))
    for _ in range(2):
        _move(runtime, ret_key, step)
        frame = runtime.capture()
        if frame is not None and _near_white_line(runtime, frame, cfg):
            runtime.log("沿返回方向重新找到白线。")
            return
    runtime.log("原路返回后仍未检测到白线，交给后续巡逻重新找线。")

def _scale_xy(frame, x: float, y: float) -> tuple[int, int]:
    """配置坐标基于 1280x720；按当前采集帧宽高自动缩放。"""
    if frame is None or getattr(frame, "size", 0) == 0:
        return int(round(x)), int(round(y))
    h, w = frame.shape[:2]
    return int(round(x * w / 1280.0)), int(round(y * h / 720.0))


def _cell_has_item(frame, x: int, y: int) -> bool:
    """背包格子是否有物品：空格是浅色空圆，有鱼时图案纹理明显更大。"""
    try:
        if frame is None or getattr(frame, "size", 0) == 0:
            return True
        h, w = frame.shape[:2]
        sx = w / 1280.0
        sy = h / 720.0
        px, py = int(round(x * sx)), int(round(y * sy))
        rad = max(8, int(round(22 * min(sx, sy))))
        patch = frame[max(0, py - rad):min(h, py + rad), max(0, px - rad):min(w, px + rad)]
        if patch.size == 0:
            return True
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        return float(gray.std()) > 12.0
    except Exception:
        return True


def _selected_item_is_fish(runtime, frame) -> bool:
    """Fail closed unless the selected inventory card identifies a known fish/aquatic item."""
    try:
        hits = runtime.ocr(
            roi=(560, 160, 390, 180),
            frame=frame,
            anchor="panel",
        )
    except Exception as err:
        runtime.log(f"鱼类详情 OCR 失败，跳过当前格：{err}", detail=True)
        return False
    texts = [str(getattr(hit, "text", "") or "").strip() for hit in hits]
    if not texts:
        return False
    joined = " ".join(texts)
    if is_aquatic_category(joined):
        return True
    return any(canonicalize_known_fish(text) is not None for text in texts)


def _drop_button_visible(runtime, frame) -> bool:
    """Require a visible discard action before sending any destructive click."""
    try:
        return bool(_drop_hits(runtime, frame))
    except Exception:
        return False


def _box_center(box) -> tuple[float, float]:
    x, y, w, h = box
    return float(x + w / 2.0), float(y + h / 2.0)


def _box_dist(a, b) -> float:
    ax, ay = _box_center(a)
    bx, by = _box_center(b)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


def _drop_hits(runtime, frame):
    try:
        hits = runtime.ocr(frame=frame)
    except Exception:
        return []
    out = []
    for hit in hits:
        text = str(getattr(hit, "text", "") or "")
        if any(key in text for key in DROP_KEYWORDS):
            out.append(hit)
    out.sort(key=lambda h: (h.box[1], h.box[0]))
    return out


def _click_text(runtime, keywords, frame):
    hit = runtime.find_text(keywords, frame=frame)
    if hit is None:
        return False
    runtime.click_box(hit.box, post_delay=0.35)
    return True


def _ocr_line_texts(hits) -> list[str]:
    """把同一行的 OCR 结果按 x 顺序拼起来——游戏提示常被切成好几个框。"""
    rows: list[list] = []
    for hit in hits:
        box = getattr(hit, "box", None)
        if not box or len(box) < 4:
            continue
        cy = float(box[1]) + float(box[3]) / 2.0
        placed = False
        for row in rows:
            ref = row[0].box
            ref_cy = float(ref[1]) + float(ref[3]) / 2.0
            if abs(cy - ref_cy) <= max(8.0, 0.55 * max(float(box[3]), float(ref[3]))):
                row.append(hit)
                placed = True
                break
        if not placed:
            rows.append([hit])
    texts: list[str] = []
    for row in rows:
        row.sort(key=lambda h: float(h.box[0]))
        texts.append("".join(str(getattr(h, "text", "") or "") for h in row))
    return texts


def _blocked(runtime, frame) -> bool:
    """没空间提示可能被 OCR 切成多段（"周围" + "有空间堆放物品"），要按行拼起来再匹配。"""
    try:
        hits = runtime.ocr(frame=frame)
    except Exception:
        return False
    for hit in hits:
        if any(key in str(getattr(hit, "text", "") or "") for key in BLOCKED_KEYWORDS):
            return True
    return any(any(key in text for key in BLOCKED_KEYWORDS) for text in _ocr_line_texts(hits))


def _dismiss_blocked(runtime, frame) -> None:
    if not _click_text(runtime, CONFIRM_KEYWORDS, frame):
        runtime.press_key("interact", post_delay=0.35)


def _confirm_drop_dialogs(runtime, frame, first_box):
    """点第一次「丢在地上」后，最多处理一次额外确认（丢下全部或位置不同的第二次丢在地上）。"""
    for _ in range(2):
        if frame is None:
            return frame
        if _click_text(runtime, DROP_ALL_KEYWORDS, frame):
            runtime.log("已点「丢下全部」。")
            runtime.sleep(0.2)
            return runtime.capture()
        hits = _drop_hits(runtime, frame)
        nxt = None
        for hit in hits:
            if _box_dist(hit.box, first_box) > 10.0:
                nxt = hit
                break
        if nxt is not None:
            runtime.click_box(nxt.box, post_delay=0.3)
            runtime.log("已点第二次「丢在地上」。")
            runtime.sleep(0.2)
            return runtime.capture()
        runtime.sleep(0.12)
        frame = runtime.capture()
    return frame


def drop_fish(
    runtime,
    max_drops: int | None = None,
    mode: str = "coastal",
    away_key: str | None = None,
    ocean_side: str | None = None,
) -> int:
    """离开白线/海水，逐格丢鱼；无空间时移位继续，丢完原路返回。"""
    cfg = _config()
    if not cfg.get("enabled", True):
        return 0
    if max_drops is None:
        max_drops = int(cfg.get("max_drops", 1000) or 0)
    max_drops = min(1000, max(0, int(max_drops)))
    if max_drops == 0:
        runtime.log("自动丢鱼上限为 0，本次不执行丢弃。", detail=True)
        return 0

    if mode == "inland":
        away_key = away_key or str(cfg.get("inland_move_key", "forward"))
        away_seconds = float(cfg.get("inland_walk_seconds", 2.0))
        where = "往鱼塘中间方向走，离开白线"
    else:
        frame0 = runtime.capture()
        if ocean_side not in ("left", "right") and frame0 is not None:
            ocean_side = detect_ocean_side(
                frame0,
                ocean_mask=segment_open_ocean(frame0, tracker=None, use_ai=True),
            )
        if ocean_side == "left":
            away_key = away_key or "right"
        elif ocean_side == "right":
            away_key = away_key or "left"
        else:
            runtime.log("无法判断海面方向，放弃丢鱼以避免走进海水。")
            return 0
        away_seconds = float(cfg.get("walk_to_beach_seconds", 1.0))
        where = "离开海岸往沙滩内侧走"

    if mode == "inland":
        frame0 = runtime.capture()
        if frame0 is not None and _near_white_line(runtime, frame0, cfg):
            away_key = _line_perpendicular_key(frame0, away_key, cfg)

    runtime.log(f"检测到联机生机值耗尽，先{where} {away_seconds:.1f} 秒……")
    moves: list[tuple[str, float]] = []
    _move_tracked(runtime, away_key, away_seconds, moves)

    if mode == "inland":
        frame = runtime.capture()
        if frame is not None and not _leave_white_line(runtime, frame, moves, cfg, away_key):
            runtime.log("往中间走了多步仍压在白线上，放弃丢鱼，避免挡住白线。")
            _return_moves(runtime, moves)
            return 0
    else:
        safe, ocean_side = _ensure_safe_drop_position(runtime, cfg, mode, away_key, moves, ocean_side)
        if not safe:
            runtime.log("往沙滩内侧走了多步仍靠近海水/白线，放弃丢鱼。")
            _return_moves(runtime, moves)
            return 0

    runtime.log("已离开海水/白线，打开背包开始丢鱼。")
    runtime.press_key("backpack", post_delay=1.0)
    dropped = 0
    blocked_count = 0
    gave_up = False

    origin = cfg.get("grid_origin") or [933, 100]
    step = cfg.get("grid_step") or [69, 69]
    cols = max(1, int(cfg.get("grid_cols", 4)))
    rows = max(1, int(cfg.get("grid_rows", 8)))
    cells = [
        (int(origin[0] + c * step[0]), int(origin[1] + r * step[1]))
        for r in range(rows) for c in range(cols)
    ]

    max_passes = max(1, int(cfg.get("max_passes", 40)))
    for _pass in range(max_passes):
        if gave_up or runtime.stopped or dropped >= max_drops:
            break
        dropped_before_pass = dropped
        for x, y in cells:
            if gave_up or runtime.stopped or dropped >= max_drops:
                break

            frame = runtime.capture()
            if frame is None:
                gave_up = True
                break
            if not _cell_has_item(frame, x, y):
                continue
            click_x, click_y = _scale_xy(frame, x, y)

            for _attempt in range(3):
                if not runtime.click(click_x, click_y, post_delay=0.3):
                    runtime.log("无法选中背包格，停止当前丢鱼流程。")
                    gave_up = True
                    break
                selected = runtime.capture()
                if selected is None or not _selected_item_is_fish(runtime, selected):
                    runtime.log("当前格不是可确认的鱼类，跳过以避免误丢。", detail=True)
                    break
                if not _drop_button_visible(runtime, selected):
                    runtime.log("未检测到丢弃按钮，停止以避免误操作。")
                    gave_up = True
                    break
                # 两次固定坐标：数量滑条出现后按钮整体下移；按当前帧尺寸缩放
                b1 = cfg.get("drop_button_1") or [746, 475]
                b2 = cfg.get("drop_button_2") or [673, 553]
                b1x, b1y = _scale_xy(frame, b1[0], b1[1])
                b2x, b2y = _scale_xy(frame, b2[0], b2[1])
                runtime.click(b1x, b1y, post_delay=0.28)
                runtime.click(b2x, b2y, post_delay=0.3)
                frame = runtime.capture()
                if frame is None:
                    gave_up = True
                    break

                blocked = _blocked(runtime, frame)
                if not blocked:
                    # 提示有时晚半拍才弹出来，再看一眼
                    runtime.sleep(0.25)
                    later = runtime.capture()
                    if later is not None:
                        frame = later
                        blocked = _blocked(runtime, frame)

                if blocked:
                    blocked_count += 1
                    if blocked_count > int(cfg.get("max_blocked_moves", 50)):
                        runtime.log("多次提示没空位置，停止丢鱼。")
                        gave_up = True
                        break
                    step_s = float(cfg.get("move_on_blocked_seconds", 0.4))
                    runtime.log(f"提示没空位置，关背包移动再丢（第 {blocked_count} 次）。")
                    _dismiss_blocked(runtime, frame)
                    runtime.press_key("menu", post_delay=0.7)
                    _move_tracked(runtime, away_key, step_s, moves)
                    safe, ocean_side = _ensure_safe_drop_position(
                        runtime, cfg, mode, away_key, moves, ocean_side
                    )
                    if not safe:
                        runtime.log("没空位后仍靠近白线/海水，停止丢鱼。")
                        gave_up = True
                        break
                    runtime.press_key("backpack", post_delay=1.0)
                    continue

                frame = runtime.capture()
                if frame is not None and _cell_has_item(frame, x, y):
                    runtime.log("这一格还有物品，重试当前格。")
                    continue

                dropped += 1
                runtime.log(f"已丢下第 {dropped} 条。")
                break
        if dropped == dropped_before_pass and not gave_up:
            break

    frame = runtime.capture()
    remaining = 0
    if frame is not None:
        remaining = sum(1 for cx, cy in cells if _cell_has_item(frame, cx, cy))

    runtime.press_key("menu", post_delay=0.7)
    if remaining:
        runtime.log(f"丢鱼结束，共丢 {dropped} 条；还有 {remaining} 格未丢出，先回钓鱼。")
    else:
        runtime.log(f"丢鱼结束，共丢 {dropped} 条；现在走回原来的位置继续钓鱼。")
    if mode == "inland":
        if not _return_to_line(runtime, moves, cfg, mode):
            _restore_line(runtime, moves, cfg, mode)
    else:
        _return_moves(runtime, moves)
    return dropped
