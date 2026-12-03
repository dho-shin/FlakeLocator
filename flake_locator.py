"""Locate 5x bright-field microscope photographs on a large TIFF map.

Run without arguments for the desktop window, or use --help for batch mode.
Source pixels are read-only. Optional source-map deletion happens after export verification.
"""
from __future__ import annotations

import argparse
import math
import os
import queue
import re
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

try:
    import cv2
    import numpy as np
    import tifffile
    from PIL import Image, ImageDraw, ImageFont, ImageTk
except ImportError as exc:
    raise SystemExit(
        f"필요한 패키지가 없습니다: {exc}\n"
        "personal 폴더에서 uv sync를 실행한 뒤 uv run python flake_locator.py로 실행하세요."
    ) from exc


Log = Callable[[str], None]


@dataclass
class MatchResult:
    source: str
    label: str
    status: str = "unmatched"
    reason: str = ""
    corners: list = field(default_factory=list)
    inliers: int = 0
    matches: int = 0
    coverage: float = 0.0
    error_px: float = 0.0
    stage: str = ""
    included: bool = True


@dataclass
class Session:
    map_path: Path
    width: int
    height: int
    preview: Image.Image
    results: list[MatchResult]
    map_signature: tuple | None = None


def file_signature(path: Path) -> tuple:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def label_for(path: Path) -> str:
    name = re.sub(r"_\d{8}_\d{6}_\d+$", "", path.stem)
    return re.sub(r"x5$", "", name, flags=re.IGNORECASE)


def accepted(result: MatchResult) -> bool:
    return result.status in {"matched", "confirmed"}


@contextmanager
def open_pixels(path: Path):
    """Map uncompressed TIFF directly; decode compressed TIFF to temporary disk.

    A compressed map can require free temporary disk space about equal to its
    uncompressed pixel data. No persistent cache or source modification is used.
    """
    array = None
    temp = None
    try:
        if path.suffix.lower() in {".tif", ".tiff"}:
            with tifffile.TiffFile(path) as tif:
                # Use physical page metadata: some microscope TIFFs retain stale
                # OME dimensions or embedded thumbnails after being re-saved.
                if len(tif.pages) != 1 or tif.pages[0].axes not in {"YX", "YXS"}:
                    raise ValueError("단일 평면의 회색조/RGB TIFF를 선택해주세요. 스택은 지원하지 않습니다.")
                page = tif.pages[0]
                decoded_bytes = math.prod(page.shape) * page.dtype.itemsize
                if int(page.tags.get("Orientation").value if "Orientation" in page.tags else 1) != 1:
                    raise ValueError("TIFF 방향 태그가 표준 방향이 아닙니다. 정방향으로 저장 후 사용해주세요.")
                if int(page.photometric) not in {1, 2}:
                    raise ValueError("RGB 또는 검은색=0인 회색조 TIFF만 지원합니다.")
            try:
                array = tifffile.memmap(path, page=0, mode="r")
            except ValueError:
                temp = tempfile.TemporaryDirectory(prefix="flake-locator-")
                try:
                    with tifffile.TiffFile(path) as tif:
                        array = tif.pages[0].asarray(out=str(Path(temp.name) / "pixels.memmap"))
                except ImportError:
                    # Pillow's libtiff supports LZW even if an imagecodecs wheel
                    # for the selected Python does not include that codec.
                    if decoded_bytes > 256 * 1024**2:
                        raise ValueError("TIFF 압축 디코더가 없습니다. map을 비압축 TIFF로 저장 후 사용해주세요.")
                    with Image.open(path) as image:
                        array = np.array(image.convert("RGB"))
        else:
            with Image.open(path) as image:
                array = np.asarray(image.convert("RGB"))
        if array.ndim not in (2, 3) or (array.ndim == 3 and array.shape[2] not in (3, 4)):
            raise ValueError("2차원 회색조 또는 RGB 사진만 지원합니다.")
        if array.dtype not in (np.dtype("uint8"), np.dtype("uint16")):
            raise ValueError("8비트/16비트 정수 사진만 지원합니다.")
        yield array
    finally:
        if isinstance(array, np.memmap):
            array._mmap.close()
        array = None
        if temp is not None:
            temp.cleanup()


def scaled_rgb(array, max_side: int) -> np.ndarray:
    """Sample before resizing so OpenCV never copies the complete large map."""
    height, width = array.shape[:2]
    step = max(1, math.ceil(max(height, width) / (max_side * 1.5)))
    sample = np.array(array[::step, ::step], copy=True)
    if sample.dtype == np.uint16:
        # Fixed 16-to-8 bit conversion, shared by maps and photographs.
        sample = (sample / 257).round().astype(np.uint8)
    if sample.ndim == 2:
        sample = cv2.cvtColor(sample, cv2.COLOR_GRAY2RGB)
    else:
        sample = sample[:, :, :3]
    scale = min(1.0, max_side / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(sample, size, interpolation=cv2.INTER_AREA)


def features(rgb: np.ndarray, *, photo: bool = False):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(16, 16)).apply(gray)
    mask = np.full(gray.shape, 255, dtype=np.uint8)
    # Frame borders and the usual bottom-right microscope scale bar are excluded.
    h, w = gray.shape
    border = max(3, round(min(h, w) * 0.015))
    mask[:border] = mask[-border:] = 0
    mask[:, :border] = mask[:, -border:] = 0
    if photo:
        mask[round(h * 0.88):, round(w * 0.72):] = 0
    sift = cv2.SIFT_create(nfeatures=18000 if photo else 65000, contrastThreshold=0.018)
    return sift.detectAndCompute(gray, mask)


def estimate(query_rgb, query_features, target_rgb, target_features):
    qkeys, qdesc = query_features
    tkeys, tdesc = target_features
    if qdesc is None or tdesc is None or len(qdesc) < 4 or len(tdesc) < 4:
        raise ValueError("비교할 특징점이 부족합니다.")
    matcher = cv2.FlannBasedMatcher(dict(algorithm=1, trees=5), dict(checks=100))
    pairs = matcher.knnMatch(qdesc, tdesc, k=2)
    good = [a for pair in pairs if len(pair) == 2 for a, b in [pair] if a.distance < 0.72 * b.distance]
    # Several query keypoints must not vote for the same target keypoint.
    unique = {}
    for match in sorted(good, key=lambda item: item.distance):
        unique.setdefault(match.trainIdx, match)
    good = list(unique.values())
    if len(good) < 4:
        raise ValueError(f"위치 후보를 계산할 대응점 부족 ({len(good)}개, 최소 4개)")
    source = np.float32([qkeys[m.queryIdx].pt for m in good])
    target = np.float32([tkeys[m.trainIdx].pt for m in good])
    # Microscope images have essentially uniform scale + rotation + translation.
    # This constrained model resists implausible perspective matches.
    affine, mask = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=3.0,
        maxIters=10000, confidence=0.999, refineIters=20,
    )
    if affine is None or mask is None:
        raise ValueError("일관된 위치 변환을 찾지 못했습니다.")
    valid = mask.ravel().astype(bool)
    count = int(valid.sum())
    h, w = query_rgb.shape[:2]
    coverage = float(cv2.contourArea(cv2.convexHull(source[valid]))) / (w * h) if count >= 3 else 0
    projected = cv2.transform(source[None], affine)[0]
    error = float(np.median(np.linalg.norm(projected[valid] - target[valid], axis=1))) if count else math.inf
    if count < 4 or coverage < 0.001:
        raise ValueError("대응점이 너무 적거나 한곳에 몰려 위치 후보를 계산할 수 없습니다.")
    reason = ""
    if count < 12 or count / len(good) < 0.30 or coverage < 0.06 or error > 3.0:
        reason = f"위치 확신 부족 (일치 {count}/{len(good)}, 분포 {coverage:.1%}, 오차 {error:.2f}px)"
    corners = cv2.transform(np.float32([[[0, 0], [w, 0], [w, h], [0, h]]]), affine)[0]
    th, tw = target_rgb.shape[:2]
    if not np.isfinite(corners).all():
        raise ValueError("유효한 위치 좌표를 계산하지 못했습니다.")
    tolerance = max(th, tw) * 0.015
    if (corners[:, 0].min() < -tolerance or corners[:, 1].min() < -tolerance
            or corners[:, 0].max() > tw + tolerance or corners[:, 1].max() > th + tolerance):
        reason = (reason + "; " if reason else "") + "예측 촬영 범위가 map 경계를 일부 벗어납니다."
    area = abs(cv2.contourArea(corners))
    if (area < 100 or area > th * tw * 4 or corners[:, 0].max() <= 0
            or corners[:, 1].max() <= 0 or corners[:, 0].min() >= tw or corners[:, 1].min() >= th):
        raise ValueError("예측 촬영 범위의 크기가 비정상적입니다.")
    if area > th * tw * 0.85:
        reason = (reason + "; " if reason else "") + "촬영 범위가 map에 비해 큽니다."
    return corners, count, len(good), coverage, error, reason


def locate(map_path: Path, photos: list[Path], log: Log = print, search_side: int = 6000) -> Session:
    cv2.setNumThreads(min(4, max(1, cv2.getNumberOfCPUs())))
    cv2.setRNGSeed(42)
    photos = list(dict.fromkeys(path.resolve() for path in photos))
    if not photos:
        raise ValueError("5배율 bright field 사진을 한 장 이상 선택해주세요.")
    if map_path.resolve() in photos:
        raise ValueError("map을 대상 사진 목록에 넣을 수 없습니다.")
    map_path = map_path.resolve()
    signature = file_signature(map_path)
    log("map 읽기 및 축소 중… (압축 TIFF는 임시 디스크 공간이 필요할 수 있습니다.)")
    with open_pixels(map_path) as pixels:
        height, width = pixels.shape[:2]
        rgb = scaled_rgb(pixels, search_side)
        log(f"map {width:,} × {height:,}px → 탐색 {rgb.shape[1]:,} × {rgb.shape[0]:,}px")
        log("map 특징점 분석 중…")
        map_features = features(rgb)
        results = []
        names = {}
        for index, path in enumerate(photos, 1):
            base = label_for(path)
            names[base] = names.get(base, 0) + 1
            label = base if names[base] == 1 else f"{base} ({names[base]})"
            result = MatchResult(str(path), label)
            log(f"[{index}/{len(photos)}] {path.name}")
            try:
                with open_pixels(path) as photo:
                    query = scaled_rgb(photo, 1800)
                query_features = features(query, photo=True)
                corners, count, total, coverage, error, reason = estimate(query, query_features, rgb, map_features)
                full = corners * np.float64([width / rgb.shape[1], height / rgb.shape[0]])
                result.stage = "coarse"
                # Read only a candidate neighborhood for a second, finer match.
                lo, hi = full.min(axis=0), full.max(axis=0)
                margin = (hi - lo) * 0.30
                x0, y0 = np.maximum(0, np.floor(lo - margin)).astype(int)
                x1, y1 = np.minimum([width, height], np.ceil(hi + margin)).astype(int)
                crop = scaled_rgb(pixels[y0:y1, x0:x1], 3600)
                try:
                    refined, n2, t2, cov2, err2, reason2 = estimate(query, query_features, crop, features(crop))
                    fine = refined * np.float64([(x1-x0) / crop.shape[1], (y1-y0) / crop.shape[0]]) + [x0, y0]
                    # Do not silently jump to another repeated pattern in the crop.
                    drift = np.linalg.norm(fine.mean(axis=0) - full.mean(axis=0))
                    if drift <= np.linalg.norm(hi - lo) * 0.10 and (not reason2 or reason):
                        full, count, total, coverage, error = fine, n2, t2, cov2, err2
                        reason = reason2
                        result.stage = "refined"
                except ValueError:
                    pass
                result.corners = full.tolist()
                result.inliers, result.matches = count, total
                result.coverage, result.error_px = coverage, error
                result.status = "candidate" if reason else "matched"
                result.reason = reason
                prefix = "후보 확인 필요" if reason else "찾음"
                log(f"  {prefix}: 일치 {count}/{total}, 분포 {coverage:.0%}, {result.stage}")
            except Exception as exc:
                result.reason = str(exc)
                log(f"  위치 없음: {exc}")
            results.append(result)
    if file_signature(map_path) != signature:
        raise ValueError("분석 중 원본 map이 변경되었습니다. 다시 위치 찾기를 실행해주세요.")
    return Session(map_path, width, height, Image.fromarray(rgb), results, signature)


def font_for(size):
    for name in ("C:/Windows/Fonts/malgun.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def annotated(session: Session, max_side: int = 6000, highlight: int | None = None,
              *, include_candidates=False):
    image = session.preview.copy()
    image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(image)
    sx, sy = image.width / session.width, image.height / session.height
    fontsize = max(14, round(max(image.size) / 190))
    font = font_for(fontsize)
    line_width = max(2, round(max(image.size) / 1200))
    occupied = []
    for index, result in enumerate(session.results):
        candidate = result.status == "candidate"
        if not result.included or not (accepted(result) or (include_candidates and candidate)):
            continue
        points = [(x*sx, y*sy) for x, y in result.corners]
        color = "#ff9900" if candidate else ("#ffff00" if index == highlight else "#ff2020")
        draw.line(points + points[:1], fill=color, width=line_width * (2 if index == highlight else 1))
        left = min(x for x, y in points)
        bottom = max(y for x, y in points)
        label = result.label + (" [확인 필요]" if candidate else "")
        text_box = draw.textbbox((0, 0), label, font=font)
        tw, th = text_box[2]-text_box[0]+10, text_box[3]-text_box[1]+8
        x = max(0, min(left, image.width-tw))
        y = max(0, min(bottom+4, image.height-th))
        for _ in range(100):
            if not any(x < b[2] and x+tw > b[0] and y < b[3] and y+th > b[1] for b in occupied):
                break
            next_y = y + th + 3
            y = next_y if next_y+th <= image.height else max(0, y-2*th-6)
        occupied.append((x, y, x+tw, y+th))
        if abs(y-bottom) > th:
            draw.line([(left, bottom), (x+5, y+th/2)], fill=color, width=line_width)
        draw.rectangle((x, y, x+tw, y+th), fill="#181818")
        draw.text((x+5, y+4-text_box[1]), label, font=font, fill=color)
    return image


def write_new_file(preferred: Path, writer, verify) -> Path:
    """Reserve a new filename exclusively; remove only our own incomplete output."""
    number = 1
    while True:
        path = preferred if number == 1 else preferred.with_stem(f"{preferred.stem}_{number}")
        try:
            stream = path.open("xb")
            break
        except FileExistsError:
            number += 1
    try:
        with stream:
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        verify(path)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def save_session(session: Session, output: Path | None = None, max_side=6000,
                 crops=False, log: Log = print, *, delete_original=False) -> Path:
    if any(r.status == "candidate" and r.included for r in session.results):
        raise ValueError("확정하지 않은 후보가 있습니다. 주황색 후보를 비교한 뒤 위치 확정 또는 제외해주세요.")
    selected = [r for r in session.results if accepted(r) and r.included]
    if not selected:
        raise ValueError("저장할 위치가 없습니다. 사진이나 map을 다시 확인해주세요.")
    destination = session.map_path.parent if output is None else Path(output)
    destination.mkdir(parents=True, exist_ok=True)
    marked = annotated(session, max_side)

    def verify_jpeg(path):
        with Image.open(path) as image:
            image.load()
            if image.format != "JPEG" or image.size != marked.size:
                raise ValueError("저장한 map 이미지 검증에 실패했습니다. 원본 map은 유지됩니다.")

    image_path = write_new_file(
        destination / f"{session.map_path.stem}_marked.jpg",
        lambda stream: marked.save(stream, format="JPEG", quality=90, optimize=True, subsampling=0),
        verify_jpeg,
    )
    if crops:
        log("찾은 구역을 원본 해상도 무손실 TIFF로 저장 중…")
        with open_pixels(session.map_path) as pixels:
            for index, r in enumerate(selected, 1):
                points = np.array(r.corners)
                lo, hi = points.min(axis=0), points.max(axis=0)
                margin = (hi-lo) * 0.05
                x0, y0 = np.maximum(0, np.floor(lo-margin)).astype(int)
                x1, y1 = np.minimum([session.width, session.height], np.ceil(hi+margin)).astype(int)
                safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", r.label)
                region = np.array(pixels[y0:y1, x0:x1], copy=True)
                def verify_detail(path):
                    if not np.array_equal(tifffile.imread(path), region):
                        raise ValueError("상세 TIFF 검증에 실패했습니다. 원본 map은 유지됩니다.")

                write_new_file(
                    destination / f"{image_path.stem}_{index:02d}_{safe}_detail.tif",
                    lambda stream: tifffile.imwrite(stream, region, compression="deflate"),
                    verify_detail,
                )
    if delete_original:
        verify_jpeg(image_path)
    log(f"저장 완료: {image_path.name} ({image_path.stat().st_size/1024**2:.2f} MB)")
    if delete_original and any(r.included and not accepted(r) for r in session.results):
        log("위치를 찾지 못한 사진이 남아 있어 원본 map은 삭제하지 않았습니다.")
    elif delete_original:
        # Delete only the exact source that was analyzed, after every export
        # succeeded and all TIFF memory maps/file handles have been closed.
        try:
            if (session.map_signature is None or session.map_path.is_symlink()
                    or file_signature(session.map_path) != session.map_signature):
                log("원본 map이 분석 이후 변경되어 삭제하지 않았습니다. 결과 이미지는 저장되었습니다.")
            else:
                session.map_path.unlink()
                log(f"원본 map 삭제 완료: {session.map_path.name}")
        except OSError as exc:
            log(f"결과 이미지는 저장했지만 원본 map을 삭제하지 못했습니다: {exc}")
    return image_path


class ReviewWindow:
    """One persistent comparison window for a stable review queue."""
    def __init__(self, app, indices, start):
        self.app = app
        self.session = app.session
        self.base_indices = list(indices)
        self.indices = list(indices)
        self.position = self.indices.index(start)
        self.window = app.tk.Toplevel(app.root)
        self.window.title("사진과 map 후보 연속 비교")
        self.window.transient(app.root)
        self.only_pending = app.tk.BooleanVar(value=False)
        self.heading = app.tk.StringVar()
        self.detail = app.tk.StringVar()
        app.ttk.Label(self.window, textvariable=self.heading, padding=10).pack()
        app.ttk.Checkbutton(self.window, text="확인 필요한 후보만 보기", variable=self.only_pending,
                            command=self.filter_queue).pack()
        images = app.ttk.Frame(self.window, padding=10)
        images.pack(fill="both", expand=True)
        self.panels = []
        for title in ("입력한 5배율 사진", "map의 예측 위치 (촬영 방향 차이 가능)"):
            panel = app.ttk.Frame(images, width=520, height=460)
            panel.pack(side="left", fill="both", expand=True, padx=5)
            panel.pack_propagate(False)
            app.ttk.Label(panel, text=title).pack()
            label = app.ttk.Label(panel, anchor="center")
            label.pack(fill="both", expand=True)
            self.panels.append(label)
        app.ttk.Label(self.window, textvariable=self.detail, wraplength=1000, padding=10).pack()
        controls = app.ttk.Frame(self.window, padding=10)
        controls.pack()
        self.previous = app.ttk.Button(controls, text="← 이전", command=lambda: self.move(-1))
        self.confirm = app.ttk.Button(controls, text="확정 후 다음 (Enter)", command=lambda: self.decide("confirm"))
        self.exclude = app.ttk.Button(controls, text="제외 후 다음", command=lambda: self.decide("exclude"))
        self.next = app.ttk.Button(controls, text="다음 →", command=lambda: self.move(1))
        for button in (self.previous, self.confirm, self.exclude, self.next):
            button.pack(side="left", padx=5)
        app.ttk.Button(controls, text="닫기", command=self.window.destroy).pack(side="left", padx=5)
        self.window.bind("<Left>", lambda event: self.key_move(-1))
        self.window.bind("<Right>", lambda event: self.key_move(1))
        self.window.bind("<Return>", self.key_confirm)
        # Handle shortcuts before a focused ttk button's default key binding,
        # so Enter cannot both invoke that button and advance a second time.
        for button in controls.winfo_children():
            button.bind("<Return>", self.key_confirm)
            button.bind("<Left>", lambda event: self.key_move(-1))
            button.bind("<Right>", lambda event: self.key_move(1))
        self.window.preview_images = []
        self.show()
        self.window.grab_set()
        self.window.focus_set()

    def key_move(self, direction):
        self.move(direction)
        return "break"

    def key_confirm(self, event):
        self.decide("confirm")
        return "break"

    def filter_queue(self):
        current = self.indices[self.position] if self.position < len(self.indices) else None
        self.indices = [i for i in self.base_indices if not self.only_pending.get()
                        or (self.session.results[i].status == "candidate" and self.session.results[i].included)]
        self.position = self.indices.index(current) if current in self.indices else 0
        self.show()

    def move(self, direction):
        self.position = min(len(self.indices), max(0, self.position + direction))
        self.show()

    def decide(self, action):
        if self.position >= len(self.indices):
            return
        index = self.indices[self.position]
        result = self.session.results[index]
        if action == "confirm":
            if not result.corners or result.status == "unmatched":
                return
            result.status = "confirmed"
            result.included = True
        else:
            result.included = False
        self.app.refresh_tree()
        self.app.tree.selection_set(str(index))
        self.app.tree.focus(str(index))
        self.app.render()
        self.app.log(f"{'사용자 위치 확정' if action == 'confirm' else '저장 대상 제외'}: {result.label}")
        self.move(1)

    def show(self):
        app = self.app
        for panel in self.panels:
            panel.configure(image="", text="")
        self.window.preview_images = []
        done = self.position >= len(self.indices)
        self.previous.configure(state="normal" if self.position > 0 else "disabled")
        self.next.configure(state="disabled" if done else "normal")
        self.confirm.configure(state="disabled")
        self.exclude.configure(state="disabled" if done else "normal")
        pending = sum(self.session.results[i].included and self.session.results[i].status == "candidate"
                      for i in self.base_indices)
        missing = sum(self.session.results[i].included and self.session.results[i].status == "unmatched"
                      for i in self.base_indices)
        if done:
            self.heading.set(f"목록 끝 · {len(self.indices)} / {len(self.indices)} · 미확정 후보 {pending}장 · 위치 없음 {missing}장")
            self.detail.set("미확정 후보가 남아 있습니다. 이전으로 돌아가거나 후보만 보기로 확인해주세요."
                            if pending else ("위치 없는 사진이 남아 있습니다. 필요하면 이전으로 돌아가 제외해주세요."
                                             if missing else "이 목록에 미확정 후보가 없습니다. 닫고 결과를 저장할 수 있습니다."))
            return
        index = self.indices[self.position]
        result = self.session.results[index]
        app.tree.selection_set(str(index))
        app.tree.focus(str(index))
        app.tree.see(str(index))
        state = "제외" if not result.included else {
            "matched": "찾음", "candidate": "후보 확인", "confirmed": "직접 확정", "unmatched": "위치 없음"}[result.status]
        self.heading.set(f"{self.position+1} / {len(self.indices)} · {Path(result.source).name} · {state}")
        self.detail.set(f"{result.label} · 일치 {result.inliers}/{result.matches}, 분포 {result.coverage:.0%}\n"
                        + (result.reason or "자동 매칭 조건을 통과한 위치입니다."))
        try:
            with open_pixels(Path(result.source)) as pixels:
                photo = Image.fromarray(scaled_rgb(pixels, 1000))
            self.put_image(0, photo)
        except Exception as exc:
            self.panels[0].configure(text=f"사진을 읽을 수 없습니다.\n{exc}")
        if result.corners:
            # Draw only this photo's box, including excluded boxes for re-review.
            display_result = MatchResult(result.source, result.label, status=result.status,
                                         corners=result.corners, included=True)
            display = Session(self.session.map_path, self.session.width, self.session.height,
                              self.session.preview, [display_result])
            preview = annotated(display, 6000, 0, include_candidates=True)
            points = np.asarray(result.corners) * [preview.width/self.session.width, preview.height/self.session.height]
            lo, hi = points.min(axis=0), points.max(axis=0)
            margin = (hi-lo)*0.15
            x0, y0 = np.maximum(0, np.floor(lo-margin)).astype(int)
            x1, y1 = np.minimum(preview.size, np.ceil(hi+margin)).astype(int)
            self.put_image(1, preview.crop((x0,y0,x1,y1)))
            self.confirm.configure(state="normal" if result.status != "unmatched" else "disabled")
        else:
            self.panels[1].configure(text="표시할 위치 후보가 없습니다.\n제외하거나 다음 사진으로 넘어갈 수 있습니다.")

    def put_image(self, position, picture):
        picture.thumbnail((520,430), Image.Resampling.LANCZOS)
        image = ImageTk.PhotoImage(picture)
        self.window.preview_images.append(image)
        self.panels[position].configure(image=image)


class App:
    def __init__(self):
        import tkinter as tk
        from tkinter import ttk
        self.tk, self.ttk = tk, ttk
        self.dnd_error = ""
        try:
            from tkinterdnd2 import DND_FILES, TkinterDnD
            self.root = TkinterDnD.Tk()
            self.dnd_type = DND_FILES
        except (ImportError, RuntimeError, tk.TclError) as exc:
            self.root = tk.Tk()
            self.dnd_type = None
            self.dnd_error = str(exc)
        self.root.title("Flake Locator · 5배율 Bright Field")
        self.root.geometry("1250x850")
        self.root.minsize(950, 650)
        self.map_path = None
        self.photos = []
        self.session = None
        self.busy = False
        self.events = queue.Queue()
        self.zoom = 1.0
        self.tkimage = None
        self.drawn = None
        self.review = None
        self.buttons = []
        self.map_text = tk.StringVar(value="① map TIFF 한 장을 선택하세요.")
        self.status = tk.StringVar(value="입력: map 한 장 + 5배율 bright field 사진 여러 장")
        self.export_side = tk.StringVar(value="6000")
        self.export_crops = tk.BooleanVar(value=False)
        self.delete_original = tk.BooleanVar(value=False)
        top = ttk.Frame(self.root, padding=10)
        top.pack(fill="x")
        for text, command in [("① map 선택", self.choose_map), ("② 사진 선택", self.choose_photos),
                              ("③ 위치 찾기", self.start_match), ("④ 결과 저장", self.start_save)]:
            button = ttk.Button(top, text=text, command=command)
            button.pack(side="left", padx=(0, 8))
            self.buttons.append(button)
        ttk.Label(top, text="저장 긴 변(px)").pack(side="left", padx=(12, 4))
        self.side_widget = ttk.Combobox(top, width=7, values=(3000, 4000, 6000), textvariable=self.export_side, state="readonly")
        self.side_widget.pack(side="left")
        self.crop_widget = ttk.Checkbutton(top, text="상세 TIFF 추가", variable=self.export_crops)
        self.crop_widget.pack(side="left", padx=10)
        save_options = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        save_options.pack(fill="x")
        self.delete_widget = ttk.Checkbutton(save_options, text="저장 후 원본 map 삭제 (휴지통 없이 삭제)",
                                             variable=self.delete_original)
        self.delete_widget.pack(side="left")
        ttk.Label(save_options, text="저장 위치: 원본 map과 같은 폴더 · 결과 JPEG만 저장").pack(side="left", padx=12)
        drop_frame = ttk.Frame(self.root, padding=(10, 0, 10, 8))
        drop_frame.pack(fill="x")
        self.map_drop = tk.Label(drop_frame, textvariable=self.map_text, anchor="w", padx=14, pady=16,
                                 background="#e8f0fa", foreground="#183654", relief="groove", wraplength=650)
        self.map_drop.pack(side="left", fill="both", expand=True, padx=(0, 8))
        self.photo_drop = tk.Label(drop_frame, text="② 5배율 bright field 사진들을 여기에 놓으세요\n여러 장 선택 가능 · 추가로 넣으면 목록에 추가",
                                   padx=14, pady=16, background="#edf5ea", foreground="#254322", relief="groove")
        self.photo_drop.pack(side="left", fill="both", expand=True)
        panes = ttk.Panedwindow(self.root, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=10)
        sidebar = ttk.Frame(panes, width=330)
        panes.add(sidebar, weight=0)
        self.tree = ttk.Treeview(sidebar, columns=("name", "state"), show="headings", selectmode="extended")
        self.tree.heading("name", text="사진 / 이름")
        self.tree.heading("state", text="결과")
        self.tree.column("name", width=220)
        self.tree.column("state", width=85)
        scroll = ttk.Scrollbar(sidebar, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.tree.pack(fill="both", expand=True)
        self.tree.bind("<<TreeviewSelect>>", lambda event: self.render())
        self.tree.bind("<Double-1>", lambda event: self.compare())
        self.tree.bind("<Control-a>", self.select_all)
        self.tree.bind("<Control-A>", self.select_all)
        self.tree.bind("<Delete>", lambda event: self.remove_photo())
        selection_tools = ttk.Frame(sidebar)
        selection_tools.pack(fill="x", pady=(5,0))
        for text, command in [("모두 선택", self.select_all), ("선택 해제", lambda: self.tree.selection_remove(*self.tree.selection()))]:
            button = ttk.Button(selection_tools, text=text, command=command)
            button.pack(side="left", fill="x", expand=True)
            self.buttons.append(button)
        for text, command in [("선택 사진과 후보 비교", self.compare), ("선택 후보 위치 확정", self.confirm)]:
            button = ttk.Button(sidebar, text=text, command=command)
            button.pack(fill="x", pady=(5, 0))
            self.buttons.append(button)
        remove = ttk.Button(sidebar, text="선택 사진 목록에서 제거 (Delete)", command=self.remove_photo)
        remove.pack(fill="x", pady=(5, 0))
        self.buttons.append(remove)
        toggle = ttk.Button(sidebar, text="선택한 박스 제외 / 복원", command=self.toggle)
        toggle.pack(fill="x", pady=5)
        self.buttons.append(toggle)
        ttk.Label(sidebar, text="박스 = 사진 전체의 촬영 범위\n휠: 확대/축소 · 드래그: 이동\n주황색: 확인할 후보 · 노란색: 선택한 확정 위치\n후보를 확정하거나 제외한 뒤 저장", padding=5).pack(fill="x")
        self.detail_text = tk.StringVar(value="사진을 선택하면 매칭 근거를 표시합니다.")
        ttk.Label(sidebar, textvariable=self.detail_text, wraplength=300, padding=5).pack(fill="x")
        viewer = ttk.Frame(panes)
        panes.add(viewer, weight=1)
        self.canvas = tk.Canvas(viewer, background="#25282e", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda event: self.render())
        self.canvas.bind("<MouseWheel>", self.wheel)
        self.canvas.bind("<ButtonPress-1>", lambda event: self.canvas.scan_mark(event.x, event.y))
        self.canvas.bind("<B1-Motion>", lambda event: self.canvas.scan_dragto(event.x, event.y, gain=1))
        self.logbox = tk.Text(self.root, height=7, state="disabled", wrap="word")
        self.logbox.pack(fill="x", padx=10, pady=5)
        ttk.Label(self.root, textvariable=self.status, padding=(10, 0, 10, 8)).pack(fill="x")
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        if self.dnd_type:
            for widget, target in [(self.map_drop, "map"), (self.photo_drop, "photos"), (self.tree, "photos")]:
                widget.drop_target_register(self.dnd_type)
                widget.dnd_bind("<<Drop>>", lambda event, target=target: self.drop(event, target))
        else:
            self.log("드래그 앤 드롭을 사용할 수 없어 파일 선택 버튼으로 입력해주세요. " + self.dnd_error)
        self.poll_id = self.root.after(100, self.poll)
        self.root.bind("<Destroy>", self.on_destroy, add="+")

    def on_destroy(self, event):
        if event.widget is self.root:
            try:
                self.root.after_cancel(self.poll_id)
            except self.tk.TclError:
                pass

    def log(self, message):
        self.logbox.configure(state="normal")
        self.logbox.insert("end", message+"\n")
        self.logbox.see("end")
        self.logbox.configure(state="disabled")
        self.status.set(message)

    def choose_map(self):
        from tkinter import filedialog
        path = filedialog.askopenfilename(title="map 선택", filetypes=[("TIFF", "*.tif *.tiff"), ("Images", "*.png *.jpg *.jpeg")])
        if path:
            self.map_path = Path(path)
            self.map_text.set(str(self.map_path))
            self.reset()

    def choose_photos(self):
        from tkinter import filedialog
        paths = filedialog.askopenfilenames(title="5배율 bright field 사진 선택", filetypes=[("Images", "*.tif *.tiff *.png *.jpg *.jpeg")])
        if paths:
            self.add_photos([Path(p) for p in paths])

    def add_photos(self, paths):
        valid = [p.resolve() for p in paths if p.is_file() and p.suffix.lower() in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}]
        if self.map_path:
            valid = [p for p in valid if p != self.map_path.resolve()]
        self.photos = list(dict.fromkeys(self.photos + valid))
        self.reset()
        self.status.set(f"사진 {len(self.photos)}장 선택됨 · 위치 찾기를 누르세요.")

    def drop(self, event, target):
        from tkinter import messagebox
        if self.busy:
            return "refuse_drop"
        # Windows paths containing spaces arrive as a Tcl list, not space-separated text.
        paths = [Path(p) for p in self.root.tk.splitlist(event.data)]
        if target == "map":
            if len(paths) != 1 or not paths[0].is_file() or paths[0].suffix.lower() not in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}:
                messagebox.showinfo("map 선택", "map 이미지 한 장만 넣어주세요.")
                return "refuse_drop"
            self.map_path = paths[0].resolve()
            self.map_text.set("① map: " + str(self.map_path))
            self.photos = [p for p in self.photos if p.resolve() != self.map_path]
            self.reset()
        else:
            self.add_photos(paths)
        return "copy"

    def remove_photo(self):
        selected = self.tree.selection()
        if selected and not self.busy:
            indices = sorted((int(item) for item in selected), reverse=True)
            for index in indices:
                del self.photos[index]
                if self.session:
                    del self.session.results[index]
            if self.session:
                self.drawn = None
                self.refresh_tree()
                self.render()
            else:
                self.reset()
            self.status.set(f"목록에서 {len(indices)}장 제거 · 실제 사진 파일은 유지됩니다.")

    def select_all(self, event=None):
        if not self.busy:
            self.tree.selection_set(self.tree.get_children())
        return "break"

    def reset(self):
        self.session = None
        self.drawn = None
        self.canvas.delete("all")
        self.zoom = 1.0
        self.detail_text.set("사진을 선택하면 매칭 근거를 표시합니다.")
        self.refresh_tree()

    def refresh_tree(self):
        self.tree.delete(*self.tree.get_children())
        for i, path in enumerate(self.photos):
            if self.session:
                result = self.session.results[i]
                state = {"matched": "찾음", "confirmed": "직접 확정", "candidate": "후보 확인", "unmatched": "위치 없음"}[result.status]
                if not result.included:
                    state = "제외"
                name = result.label
            else:
                name, state = path.name, "대기"
            self.tree.insert("", "end", iid=str(i), values=(name, state))

    def work(self, task):
        self.busy = True
        for button in self.buttons:
            button.configure(state="disabled")
        self.side_widget.configure(state="disabled")
        self.crop_widget.configure(state="disabled")
        self.delete_widget.configure(state="disabled")
        def worker():
            try:
                self.events.put(("done", task()))
            except Exception as exc:
                self.events.put(("error", str(exc)))
        threading.Thread(target=worker, daemon=True).start()

    def start_match(self):
        from tkinter import messagebox
        if not self.map_path or not self.photos:
            messagebox.showinfo("입력 선택", "map 한 장과 5배율 bright field 사진을 선택해주세요.")
            return
        self.work(lambda: locate(self.map_path, self.photos, lambda msg: self.events.put(("log", msg))))

    def start_save(self):
        from tkinter import messagebox
        if not self.session:
            messagebox.showinfo("위치 찾기", "먼저 위치 찾기를 실행해주세요.")
            return
        side, crops = int(self.export_side.get()), self.export_crops.get()
        delete = self.delete_original.get()
        self.work(lambda: save_session(self.session, max_side=side, crops=crops,
                                       log=lambda msg: self.events.put(("log", msg)), delete_original=delete))

    def poll(self):
        from tkinter import messagebox
        try:
            while True:
                kind, value = self.events.get_nowait()
                if kind == "log":
                    self.log(value)
                    continue
                self.busy = False
                for button in self.buttons:
                    button.configure(state="normal")
                self.side_widget.configure(state="readonly")
                self.crop_widget.configure(state="normal")
                self.delete_widget.configure(state="normal")
                if kind == "error":
                    self.log("오류: " + value)
                    messagebox.showerror("처리 오류", value)
                elif isinstance(value, Session):
                    self.session = value
                    self.zoom = 1.0
                    self.refresh_tree()
                    self.render()
                    found = sum(accepted(r) for r in value.results)
                    pending = sum(r.status == "candidate" for r in value.results)
                    self.log(f"완료: {found}장 찾음, {pending}장 후보 확인, {len(value.results)-found-pending}장 위치 없음.")
                else:
                    self.log(f"저장 위치: {value}")
                    messagebox.showinfo("저장 완료", f"빨간 박스와 이름이 표시된 작은 map을 저장했습니다.\n\n{value}")
        except queue.Empty:
            pass
        self.poll_id = self.root.after(100, self.poll)

    def toggle(self):
        selected = self.tree.selection()
        if self.session and selected and not self.busy:
            for item in selected:
                r = self.session.results[int(item)]
                r.included = not r.included
            self.refresh_tree()
            self.tree.selection_set(selected)
            self.render()

    def confirm(self):
        selected = self.tree.selection()
        if not self.session or not selected or self.busy:
            return
        for item in selected:
            result = self.session.results[int(item)]
            if result.status == "candidate":
                result.status = "confirmed"
                result.included = True
                self.log(f"사용자 위치 확정: {result.label}")
        self.refresh_tree()
        self.tree.selection_set(selected)
        self.render()

    def compare(self):
        selected = self.tree.selection()
        if not self.session or not self.session.results or self.busy:
            return
        if self.review and self.review.window.winfo_exists():
            self.review.window.lift()
            return
        indices = sorted(int(item) for item in selected) if len(selected) > 1 else list(range(len(self.session.results)))
        start = indices[0] if len(selected) > 1 else (int(selected[0]) if selected else indices[0])
        self.review = ReviewWindow(self, indices, start)

    def render(self):
        if not self.session:
            return
        selection = self.tree.selection()
        focus = self.tree.focus()
        selected = int(focus if focus in selection else selection[0]) if selection else None
        if selected is not None:
            result = self.session.results[selected]
            self.detail_text.set(f"{result.label}\n일치 {result.inliers}/{result.matches}, 분포 {result.coverage:.0%}\n{result.reason}")
        cache_key = (id(self.session), selected, tuple((r.included, r.status) for r in self.session.results))
        if self.drawn is None or self.drawn[0] != cache_key:
            self.drawn = (cache_key, annotated(self.session, 6000, selected, include_candidates=True))
        image = self.drawn[1]
        cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
        scale = min(cw/image.width, ch/image.height) * self.zoom
        size = (max(1, round(image.width*scale)), max(1, round(image.height*scale)))
        # Bound Tk's backing image, including on unusually large displays.
        if max(size) > 8000:
            factor = 8000/max(size)
            size = tuple(max(1, round(v*factor)) for v in size)
        self.tkimage = ImageTk.PhotoImage(image.resize(size, Image.Resampling.BILINEAR))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.tkimage)
        self.canvas.configure(scrollregion=(0, 0, *size))

    def wheel(self, event):
        self.zoom = min(8.0, max(1.0, self.zoom*(1.2 if event.delta > 0 else 1/1.2)))
        self.render()

    def close(self):
        from tkinter import messagebox
        if self.busy:
            messagebox.showinfo("처리 중", "현재 작업이 끝난 뒤 창을 닫아주세요.")
            return
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", type=Path, dest="map_path")
    parser.add_argument("--photos", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, help="Output directory (default: source map directory)")
    parser.add_argument("--max-side", type=int, choices=(3000, 4000, 6000), default=6000)
    parser.add_argument("--crops", action="store_true", help="Also save lossless full-resolution detail TIFFs")
    parser.add_argument("--delete-original", action="store_true", help="Permanently delete source map after successful export")
    args = parser.parse_args()
    if not any((args.map_path, args.photos, args.output, args.delete_original, args.crops)):
        App().root.mainloop()
        return 0
    if not all((args.map_path, args.photos)):
        parser.error("배치 실행에는 --map과 --photos가 모두 필요합니다.")
    session = locate(args.map_path, args.photos)
    if any(r.status == "candidate" for r in session.results):
        print("확인할 후보가 있습니다. GUI에서 위치를 확정하거나 제외한 뒤 저장해주세요.")
        return 2
    if any(accepted(r) for r in session.results):
        print(save_session(session, args.output, args.max_side, args.crops, delete_original=args.delete_original))
    else:
        print("찾은 위치가 없어 이미지를 저장하지 않았습니다.")
    return 0 if all(accepted(r) for r in session.results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
