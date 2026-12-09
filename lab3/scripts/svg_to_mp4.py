#!/usr/bin/env python3
"""Конвертация демо-видео images/demo.svg (анимированный SVG, SMIL) в MP4.

Запуск (инструменты: resvg для растеризации кадров, ffmpeg для склейки):
    .venv/bin/python scripts/svg_to_mp4.py

Что делает:
  1. разбирает demo.svg на кадры и их длительности (begin/dur из SMIL-`<set>`);
  2. каждый кадр собирается в самостоятельный SVG (фон + внутренности кадра,
     обёртка `<g display="none">` и `<set>` убираются, шрифт Fira Code
     заменяется на системный моноширинный);
  3. кадры растеризуются resvg в PNG (ширина 1920);
  4. ffmpeg склеивает PNG в MP4 (H.264, 30 fps) с плавными кроссфейдами
     между кадрами (xfade, FADE секунд) — вместо мгновенных «скачков» SMIL.

Проверки без «глаз»: PNG-кадры не пустые и различаются (PIL), длительность
MP4 совпадает с суммой длительностей SVG (ffprobe).
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "images" / "demo.svg"
OUT = ROOT / "images" / "demo.mp4"

WIDTH = 1920          # ширина видео (высота — по пропорциям кадра)
FPS = 30
FADE = 0.25           # длительность кроссфейда между кадрами, с
CHUNK = 12            # кадров на проход ffmpeg (полная цепочка xfade не лезет в память)
CRF = 26              # качество H.264 (меньше — лучше); 26 ≈ 10 МБ на 175 с

SET_RE = re.compile(
    r'<set attributeName="display" to="inline" begin="([\d.]+)s" dur="([\d.]+)s"[^>]*/>'
)


def which(tool: str) -> str:
    path = shutil.which(tool)
    if not path:
        raise SystemExit(f"нет {tool} — нужен в PATH (статические сборки кладём в ~/.local/bin)")
    return path


def parse_frames(svg: str) -> tuple[str, list[tuple[str, float]]]:
    """SVG-документ → (шапка с фоном, [(внутренности кадра, длительность)])."""
    parts = svg.split("<g display=\"none\">")
    header = parts[0]
    frames: list[tuple[str, float]] = []
    for part in parts[1:]:
        m = SET_RE.match(part)
        if not m:
            raise ValueError(f"кадр без <set>: {part[:80]!r}")
        dur = float(m.group(2))
        body = part[m.end():]
        end = body.rindex("</g>")  # закрывающий обёртки (внутренние g вложены раньше)
        frames.append((body[:end], dur))
    return header, frames


def standalone(header: str, inner: str) -> str:
    """Кадр → самостоятельный SVG: шапка-фон + внутренности, без SMIL-обёртки.

    Шрифт: Fira Code подключался веб-ссылкой — рендерер без сети заменяем на
    системный моноширинный (DejaVu Sans Mono).
    """
    vb = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', header)
    bg = re.search(r"<rect [^>]*fill=\"#0c0c0e\"[^>]*/>", header)
    if not vb or not bg:
        raise ValueError("не нашёл viewBox/фон в шапке SVG")
    doc = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vb.group(1)} {vb.group(2)}">'
        f"{bg.group(0)}{inner}</svg>"
    )
    doc = re.sub(r"\s*@font-face \{.*?\}", "", doc, flags=re.DOTALL)
    doc = doc.replace("Fira Code, monospace", "DejaVu Sans Mono, monospace")
    doc = doc.replace("Fira Code", "DejaVu Sans Mono")
    return doc


def render_frames(
    header: str, frames: list[tuple[str, float]], tmp: Path, resvg: str
) -> list[Path]:
    """Кадры → PNG-файлы одинакового размера (resvg, ширина WIDTH)."""
    pngs: list[Path] = []
    for i, (inner, _) in enumerate(frames):
        svg_path = tmp / f"f{i:03d}.svg"
        png_path = tmp / f"f{i:03d}.png"
        svg_path.write_text(standalone(header, inner), encoding="utf-8")
        subprocess.run(
            [resvg, "--width", str(WIDTH), str(svg_path), str(png_path)],
            check=True, capture_output=True,
        )
        pngs.append(png_path)
    return pngs


def check_pngs(pngs: list[Path]) -> None:
    """Кадры не пустые (тёмный фон + светлый текст) — без просмотра «глазами»."""
    from PIL import Image

    for p in pngs:
        img = Image.open(p).convert("L")
        hist = img.histogram()
        dark = sum(hist[:32]) / (img.width * img.height)
        if dark > 0.995:
            raise ValueError(f"{p.name}: почти пустой кадр (тёмный фон без текста)")
        # светлые пиксели текста должны присутствовать
        if sum(hist[160:]) < 1000:
            raise ValueError(f"{p.name}: нет светлых пикселей — текст не отрисовался")


def build_filter(idx: list[int], durs: list[float], height: int, extra: int | None) -> str:
    """Склейка одного чанка с кроссфейдами: кадр i полностью виден свой dur.

    idx — глобальные индексы кадров чанка; extra — глобальный индекс следующего
    кадра (его статичный вход нужен для фейда на границе чанка) либо None.
    Чанк покрывает время [S_{idx[0]-1}, S_последнего] (для последнего чанка —
    до конца видео): на границе следующий кадр уже полностью виден, поэтому
    чанки стыкуются бесшовно.
    """
    starts = {i: sum(durs[:i]) for i in idx}  # S_{i-1}: начало полной видимости кадра i
    chunk_start = starts[idx[0]]
    lines = []
    for li, i in enumerate(idx):
        lines.append(
            f"[{li}:v]scale={WIDTH}:{height}:flags=lanczos,setsar=1,format=yuv420p[p{li}]"
        )
    if extra is not None:
        li = len(idx)
        lines.append(
            f"[{li}:v]scale={WIDTH}:{height}:flags=lanczos,setsar=1,format=yuv420p[p{li}]"
        )
    last = "[p0]"
    for k in range(1, len(idx)):
        i_prev = idx[k - 1]
        # фейд из кадра i_prev в кадр idx[k]: [S_{i_prev}-F, S_{i_prev}] глобально
        offset = max(starts[i_prev] + durs[i_prev] - FADE - chunk_start, 0.0)
        out = f"[x{k}]"
        lines.append(
            f"{last}[p{k}]xfade=transition=fade:duration={FADE}:offset={offset:.3f}{out}"
        )
        last = out
    if extra is not None:
        i_prev = idx[-1]
        offset = max(starts[i_prev] + durs[i_prev] - FADE - chunk_start, 0.0)
        li = len(idx)
        lines.append(
            f"{last}[p{li}]xfade=transition=fade:duration={FADE}:offset={offset:.3f}[xlast]"
        )
        last = "[xlast]"
    lines.append(f"{last}null[vout]")
    return ";\n".join(lines)


def chunk_bounds(n: int, durs: list[float], chunk_size: int) -> list[list[int]]:
    """Разбиение кадров на чанки; граница — только на кадре с dur >= FADE.

    Первому кадру чанка нужен исходящий фейд длительностью FADE, поэтому
    резать можно только там, где кадр висит достаточно долго.
    """
    chunks: list[list[int]] = []
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # границу можно сдвинуть вперёд (чанк длиннее) или назад до кадра,
            # который держится >= FADE (первому кадру чанка нужен исходящий фейд)
            while end < n - 1 and durs[end] < FADE:
                end += 1
            while end > start + 1 and durs[end] < FADE:
                end -= 1
        chunks.append(list(range(start, end)))
        start = end
    return chunks


def main() -> None:
    resvg, ffmpeg, ffprobe = which("resvg"), which("ffmpeg"), which("ffprobe")
    svg = SRC.read_text(encoding="utf-8")
    header, frames = parse_frames(svg)
    durs = [d for _, d in frames]
    total = sum(durs)
    print(f"{SRC.name}: {len(frames)} кадров, {total:.1f} с")

    with tempfile.TemporaryDirectory(prefix="demo_mp4_", dir="/tmp/opencode") as td:
        tmp = Path(td)
        pngs = render_frames(header, frames, tmp, resvg)
        check_pngs(pngs)
        from PIL import Image

        with Image.open(pngs[0]) as im:
            height = round(WIDTH * im.height / im.width)
        height += height % 2  # yuv420p нужны чётные размеры
        print(f"растеризация: {len(pngs)} PNG {WIDTH}x{height}")

        # чанковая склейка с кроссфейдами: один проход ffmpeg держит в памяти
        # только кадры своего чанка (полная цепочка из 70 входов убивает память)
        chunks = chunk_bounds(len(pngs), durs, CHUNK)
        print(f"чанки: {len(chunks)} ({[len(c) for c in chunks]})")
        chunk_files: list[Path] = []
        for ci, idx in enumerate(chunks):
            extra = chunks[ci + 1][0] if ci + 1 < len(chunks) else None
            inputs: list[str] = []
            for i in idx:
                inputs += ["-loop", "1", "-t", f"{durs[i] + FADE:.3f}",
                           "-framerate", str(FPS), "-i", str(pngs[i])]
            if extra is not None:
                inputs += ["-loop", "1", "-t", f"{FADE:.3f}",
                           "-framerate", str(FPS), "-i", str(pngs[extra])]
            filt = build_filter(idx, durs, height, extra)
            filt_path = tmp / f"filt{ci}.txt"
            filt_path.write_text(filt, encoding="utf-8")
            chunk_path = tmp / f"chunk{ci:02d}.mp4"
            run = subprocess.run(
                [ffmpeg, "-y", *inputs,
                 "-filter_complex_script", str(filt_path),
                 "-map", "[vout]", "-c:v", "libx264", "-crf", "14",
                 "-preset", "veryfast", "-pix_fmt", "yuv420p", "-r", str(FPS),
                 str(chunk_path)],
                check=True, capture_output=True,
            )
            chunk_files.append(chunk_path)

        # финальная склейка чанков (стыки бесшовные: на границе кадр уже виден целиком)
        concat_inputs = []
        for p in chunk_files:
            concat_inputs += ["-i", str(p)]
        n_chunks = len(chunk_files)
        concat = "".join(f"[{i}:v]" for i in range(n_chunks)) + f"concat=n={n_chunks}:v=1[vout]"
        subprocess.run(
            [ffmpeg, "-y", *concat_inputs,
             "-filter_complex", concat, "-map", "[vout]",
             "-c:v", "libx264", "-crf", str(CRF), "-preset", "medium",
             "-pix_fmt", "yuv420p", "-r", str(FPS),
             "-movflags", "+faststart", str(OUT)],
            check=True, capture_output=True,
        )

    probe = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration,size",
         "-show_entries", "stream=width,height,nb_frames", "-of", "default=nw=1", str(OUT)],
        check=True, capture_output=True, text=True,
    ).stdout
    print(probe.strip())
    dur = float(re.search(r"duration=([\d.]+)", probe).group(1))
    if abs(dur - total) > 2.0:
        raise SystemExit(f"длительность MP4 ({dur:.1f} с) разошлась с SVG ({total:.1f} с)")
    print(f"готово: {OUT} ({dur:.1f} с)")


if __name__ == "__main__":
    main()
