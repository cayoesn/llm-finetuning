"""Generate a crisp animated GIF illustrating the llm-finetuning architecture and data flow."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1200, 680
FPS = 12
TOTAL_FRAMES = 64  # ~5.3s smooth seamless loop

# GitHub Dark Dimmed / Modern Slate Palette
BG = (13, 17, 23)
DOT_GRID = (26, 33, 46)
CARD_BG = (22, 27, 34)
SUB_BG = (17, 22, 30)
BORDER_DIM = (48, 54, 61)
TEXT_MAIN = (240, 246, 252)
TEXT_MUTED = (139, 148, 158)
TEXT_DIM = (110, 118, 129)

CYAN = (56, 189, 248)
VIOLET = (168, 85, 247)
AMBER = (245, 158, 11)
EMERALD = (16, 185, 129)
ROSE = (244, 63, 94)
SLATE = (100, 116, 139)

FONT_SANS_BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
FONT_SANS_REG = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
FONT_MONO_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=size)


def _blend(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, t))
    return (
        int(c1[0] + (c2[0] - c1[0]) * t),
        int(c1[1] + (c2[1] - c1[1]) * t),
        int(c1[2] + (c2[2] - c1[2]) * t),
    )


def _draw_glow_card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    accent: tuple[int, int, int],
    intensity: float,
    radius: int = 14,
) -> None:
    x0, y0, x1, y1 = box
    if intensity > 0.05:
        for expand, alpha_scale in ((6, 0.18), (3, 0.35)):
            glow_color = _blend(BG, accent, intensity * alpha_scale)
            draw.rounded_rectangle(
                (x0 - expand, y0 - expand, x1 + expand, y1 + expand),
                radius=radius + expand,
                outline=glow_color,
                width=2,
            )
    border = _blend(BORDER_DIM, accent, 0.25 + 0.75 * intensity)
    draw.rounded_rectangle(box, radius=radius, fill=CARD_BG, outline=border, width=2)


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    accent: tuple[int, int, int],
    active: float,
    text_color: tuple[int, int, int] = TEXT_MAIN,
) -> None:
    x0, y0, x1, y1 = box
    bg = _blend(SUB_BG, accent, 0.08 + 0.10 * active)
    border = _blend(BORDER_DIM, accent, 0.20 + 0.55 * active)
    draw.rounded_rectangle(box, radius=8, fill=bg, outline=border, width=1)
    # Left status dot
    cy = (y0 + y1) // 2
    dot_c = _blend(TEXT_DIM, accent, 0.4 + 0.6 * active)
    draw.ellipse((x0 + 10, cy - 4, x0 + 18, cy + 4), fill=dot_c)
    draw.text((x0 + 26, y0 + 7), text, font=font, fill=text_color)


def _draw_animated_arrow_h(
    draw: ImageDraw.ImageDraw,
    x_start: int,
    x_end: int,
    y: int,
    c_start: tuple[int, int, int],
    c_end: tuple[int, int, int],
    progress: float,
    active: bool,
    label: str,
    font_label: ImageFont.FreeTypeFont,
) -> None:
    base_line = _blend(BORDER_DIM, c_start, 0.65 if active else 0.2)
    draw.line((x_start, y, x_end - 8, y), fill=base_line, width=3)
    # Arrowhead
    draw.polygon(
        [(x_end, y), (x_end - 11, y - 6), (x_end - 11, y + 6)],
        fill=_blend(BORDER_DIM, c_end, 0.85 if active else 0.3),
    )
    # Label above arrow
    tw = draw.textlength(label, font=font_label)
    draw.text(
        ((x_start + x_end - tw) / 2, y - 24),
        label,
        font=font_label,
        fill=_blend(TEXT_MUTED, c_end, 0.7 if active else 0.0),
    )
    # Animated luminous packets
    num_packets = 3 if active else 1
    for p in range(num_packets):
        t = (progress + p / num_packets) % 1.0
        px = x_start + t * (x_end - 12 - x_start)
        pkt_col = _blend(c_start, c_end, t)
        if active:
            draw.ellipse((px - 8, y - 8, px + 8, y + 8), fill=_blend(BG, pkt_col, 0.45))
            draw.ellipse((px - 4, y - 4, px + 4, y + 4), fill=TEXT_MAIN)
        else:
            draw.ellipse((px - 3, y - 3, px + 3, y + 3), fill=_blend(BG, pkt_col, 0.55))


def _draw_animated_arrow_v(
    draw: ImageDraw.ImageDraw,
    x: int,
    y_start: int,
    y_end: int,
    c_start: tuple[int, int, int],
    c_end: tuple[int, int, int],
    progress: float,
    active: bool,
    label: str,
    font_label: ImageFont.FreeTypeFont,
) -> None:
    base_line = _blend(BORDER_DIM, c_start, 0.7 if active else 0.25)
    draw.line((x, y_start, x, y_end - 8), fill=base_line, width=3)
    draw.polygon(
        [(x, y_end), (x - 6, y_end - 11), (x + 6, y_end - 11)],
        fill=_blend(BORDER_DIM, c_end, 0.9 if active else 0.3),
    )
    draw.text(
        (x + 12, (y_start + y_end) // 2 - 8),
        label,
        font=font_label,
        fill=_blend(TEXT_MUTED, c_end, 0.75 if active else 0.0),
    )
    for p in range(2 if active else 1):
        t = (progress + p * 0.5) % 1.0
        py = y_start + t * (y_end - 12 - y_start)
        pkt_col = _blend(c_start, c_end, t)
        if active:
            draw.ellipse((x - 7, py - 7, x + 7, py + 7), fill=_blend(BG, pkt_col, 0.45))
            draw.ellipse((x - 4, py - 4, x + 4, py + 4), fill=TEXT_MAIN)
        else:
            draw.ellipse((x - 3, py - 3, x + 3, py + 3), fill=_blend(BG, pkt_col, 0.5))


def _stage_activation(frame_idx: int, stage_idx: int) -> float:
    """Smooth activation envelope in [0, 1] for each of the 4 pipeline stages."""
    phase = (frame_idx / TOTAL_FRAMES) * 4.0  # 0..4
    center = stage_idx + 0.5
    # Wrap-around circular distance
    dist = min(abs(phase - center), 4.0 - abs(phase - center))
    if dist >= 0.75:
        return 0.0
    return 0.5 * (1.0 + math.cos(math.pi * dist / 0.75))


def render_frame(frame_idx: int) -> Image.Image:
    """Render one frame of the architecture and live data-flow animation."""
    img = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(img)

    # Fonts
    f_title = _font(FONT_SANS_BOLD, 21)
    f_sub = _font(FONT_SANS_REG, 13)
    f_stage = _font(FONT_SANS_BOLD, 15)
    f_badge = _font(FONT_MONO_BOLD, 12)
    f_pill = _font(FONT_SANS_REG, 13)
    f_mono = _font(FONT_MONO_REG, 12)
    f_mono_b = _font(FONT_MONO_BOLD, 13)
    f_big = _font(FONT_MONO_BOLD, 20)

    # Subtle background dot grid
    for gx in range(20, WIDTH, 28):
        for gy in range(20, HEIGHT, 28):
            draw.point((gx, gy), fill=DOT_GRID)

    # Stage activations
    a1 = _stage_activation(frame_idx, 0)
    a2 = _stage_activation(frame_idx, 1)
    a3 = _stage_activation(frame_idx, 2)
    a4 = _stage_activation(frame_idx, 3)

    active_stage = int((frame_idx / TOTAL_FRAMES) * 4) % 4
    stage_labels = [
        ("STAGE 1/4  DATA FACTORY & CURATION", CYAN),
        ("STAGE 2/4  SFT (DoRA/rsLoRA) -> RPO-DPO", VIOLET),
        ("STAGE 3/4  MERGE -> GGUF Q8_0 -> OLLAMA", AMBER),
        ("STAGE 4/4  3-ARM AGENTIC EVAL & FINOPS", EMERALD),
    ]
    cur_label, cur_color = stage_labels[active_stage]

    # Top Header
    draw.text((36, 20), "llm-finetuning", font=f_title, fill=TEXT_MAIN)
    draw.text(
        (206, 25),
        "Gold-Standard Post-Training & FinOps Cost-Reduction Pipeline (Qwen2.5-0.5B Local Ollama)",
        font=f_sub,
        fill=TEXT_MUTED,
    )
    # Active stage pill (top right)
    badge_w = int(draw.textlength(cur_label, font=f_badge)) + 34
    bx0 = WIDTH - 36 - badge_w
    draw.rounded_rectangle(
        (bx0, 18, WIDTH - 36, 46),
        radius=14,
        fill=_blend(CARD_BG, cur_color, 0.18),
        outline=cur_color,
        width=1,
    )
    pulse = 0.5 + 0.5 * math.sin(frame_idx * 0.4)
    draw.ellipse(
        (bx0 + 12, 28, bx0 + 20, 36),
        fill=_blend(cur_color, TEXT_MAIN, 0.4 * pulse),
    )
    draw.text((bx0 + 26, 25), cur_label, font=f_badge, fill=TEXT_MAIN)
    draw.line((36, 58, WIDTH - 36, 58), fill=BORDER_DIM, width=1)

    # =========================================================================
    # ROW 1: STAGES 1, 2, 3
    # =========================================================================
    c1_box = (36, 80, 366, 294)
    c2_box = (434, 80, 766, 294)
    c3_box = (834, 80, 1164, 294)

    # --- Stage 1 Card ---
    _draw_glow_card(draw, c1_box, CYAN, a1)
    draw.text((54, 94), "1. Fictitious Data Factory", font=f_stage, fill=CYAN)
    draw.text((284, 96), "app/data/", font=f_mono, fill=TEXT_DIM)
    _draw_pill(draw, (52, 126, 350, 158), "NovaGear 6-SKU Catalog & Policies", f_pill, CYAN, a1)
    _draw_pill(draw, (52, 166, 350, 198), "SFT (178/24) + DPO Pairs (142/17)", f_pill, CYAN, a1)
    _draw_pill(draw, (52, 206, 350, 238), "MinHash LSH O(N*K) + Anti-Loop", f_pill, CYAN, a1)
    _draw_pill(draw, (52, 246, 350, 278), "Zero-Leakage Gate + SHA-256 Hash", f_pill, CYAN, a1)

    # --- Stage 2 Card ---
    _draw_glow_card(draw, c2_box, VIOLET, a2)
    draw.text((452, 94), "2. SOTA Post-Training", font=f_stage, fill=VIOLET)
    draw.text((662, 96), "app/training/", font=f_mono, fill=TEXT_DIM)
    _draw_pill(draw, (450, 126, 750, 158), "DoRA + rsLoRA All-Linear (1.81%)", f_pill, VIOLET, a2)
    _draw_pill(draw, (450, 166, 750, 198), "SFT: NEFTune + Completion-Only", f_pill, VIOLET, a2)
    _draw_pill(draw, (450, 206, 750, 238), "DPO: Ref-Free + RPO SFT-NLL Fix", f_pill, VIOLET, a2)
    _draw_pill(
        draw,
        (450, 246, 750, 278),
        "SFT 2.42->0.18 | DPO Acc 100%",
        f_mono_b,
        VIOLET,
        a2,
        text_color=_blend(TEXT_MAIN, (233, 213, 255), a2),
    )

    # --- Stage 3 Card ---
    _draw_glow_card(draw, c3_box, AMBER, a3)
    draw.text((852, 94), "3. Merge, GGUF & Ollama", font=f_stage, fill=AMBER)
    draw.text((1074, 96), "app/export/", font=f_mono, fill=TEXT_DIM)
    _draw_pill(draw, (850, 126, 1148, 158), "merge_and_unload() SafeTensors", f_pill, AMBER, a3)
    _draw_pill(draw, (850, 166, 1148, 198), "llama.cpp b4800 -> GGUF Q8_0", f_pill, AMBER, a3)
    _draw_pill(draw, (850, 206, 1148, 238), "Dockerized Ollama (531 MB Parity)", f_pill, AMBER, a3)
    _draw_pill(
        draw,
        (850, 246, 1148, 278),
        "novagear-seller-ft vs qwen2.5",
        f_mono_b,
        AMBER,
        a3,
        text_color=_blend(TEXT_MAIN, (254, 243, 199), a3),
    )

    # Horizontal connectors between Stage 1 -> 2 and Stage 2 -> 3
    pkt_prog = (frame_idx / 24.0) % 1.0
    _draw_animated_arrow_h(
        draw, 368, 432, 187, CYAN, VIOLET, pkt_prog, (a1 > 0.25 or a2 > 0.25), "JSONL", f_mono
    )
    _draw_animated_arrow_h(
        draw, 768, 832, 187, VIOLET, AMBER, pkt_prog, (a2 > 0.25 or a3 > 0.25), "PEFT", f_mono
    )

    # Vertical connector from Stage 3 down into Stage 4
    _draw_animated_arrow_v(
        draw,
        999,
        296,
        348,
        AMBER,
        EMERALD,
        pkt_prog,
        (a3 > 0.25 or a4 > 0.25),
        "Q8_0 Live Eval",
        f_mono,
    )
    # Clean left-aligned hardware & observability ribbon with generous spacing from vertical arrow
    draw.text(
        (46, 314),
        "Auto-Hardware: CUDA 4-bit NF4 QLoRA  |  CPU AVX2 FP32 (261x vs. BF16)  |  MLflow 3.x  |  GRPO-Ready",
        font=f_mono,
        fill=TEXT_DIM,
    )

    # =========================================================================
    # ROW 2: STAGE 4 — LIVE 3-ARM AGENTIC EVAL & FINOPS COST ARBITRAGE
    # =========================================================================
    c4_box = (36, 350, 1164, 646)
    _draw_glow_card(draw, c4_box, EMERALD, a4)
    draw.text(
        (56, 364),
        "4. Live 3-Arm Multi-Turn Agentic Evaluation & FinOps Arbitrage",
        font=f_stage,
        fill=EMERALD,
    )
    s4_meta = "18 Held-Out Scenarios | 36 Turns/Arm | temp=0.0"
    s4_meta_w = draw.textlength(s4_meta, font=f_mono)
    draw.text(
        (1144 - s4_meta_w, 366),
        s4_meta,
        font=f_mono,
        fill=TEXT_DIM,
    )

    # Vertical divider inside Stage 4
    draw.line((628, 396, 628, 630), fill=BORDER_DIM, width=1)

    # --- LEFT PANEL: 3-Arm Overall Sales Score Bars ---
    draw.text((56, 398), "Overall Sales Score (Q8_0 vs. Q8_0 Parity)", font=f_mono_b, fill=TEXT_MAIN)

    # Smooth bar animation factor (reaches 100% during stage 4, gentle shimmer otherwise)
    bar_fill = 0.88 + 0.12 * a4

    arms = [
        ("Arm 1: Base + Fat Prompt", "1,647 tok/turn", 7.18, SLATE),
        ("Arm 2: Base + Lean Prompt", "  125 tok/turn", 0.00, ROSE),
        ("Arm 3: Fine-Tuned + Lean", "  167 tok/turn", 84.34, EMERALD),
    ]
    bar_x0, bar_w = 56, 480
    for idx, (name, tok_str, score, col) in enumerate(arms):
        by = 428 + idx * 50
        draw.text((bar_x0, by), name, font=f_pill, fill=TEXT_MAIN if idx == 2 else TEXT_MUTED)
        draw.text((bar_x0 + 365, by + 1), tok_str, font=f_mono, fill=TEXT_DIM)

        track = (bar_x0, by + 22, bar_x0 + bar_w, by + 38)
        draw.rounded_rectangle(track, radius=6, fill=SUB_BG, outline=BORDER_DIM, width=1)
        fill_px = max(6 if score > 0 else 0, int(bar_w * (score / 100.0) * bar_fill))
        if fill_px > 0:
            draw.rounded_rectangle(
                (bar_x0, by + 22, bar_x0 + fill_px, by + 38),
                radius=6,
                fill=_blend(col, TEXT_MAIN, 0.15 * a4) if idx == 2 else col,
            )
        score_str = f"{score:5.2f}%"
        draw.text(
            (bar_x0 + bar_w + 10, by + 21),
            score_str,
            font=f_mono_b,
            fill=EMERALD if idx == 2 else TEXT_MUTED,
        )

    # Bottom 4 KPI mini-cards on Left Panel
    kpis = [
        ("JSON Valid", "100.0%", EMERALD),
        ("Adv. Policy", "100.0%", EMERALD),
        ("Bundle Upsell", "100.0%", CYAN),
        ("TTFT Speedup", "3.69x", AMBER),
    ]
    for k_idx, (k_label, k_val, k_col) in enumerate(kpis):
        kx0 = 56 + k_idx * 139
        kbox = (kx0, 580, kx0 + 129, 630)
        draw.rounded_rectangle(
            kbox,
            radius=8,
            fill=_blend(SUB_BG, k_col, 0.08 + 0.08 * a4),
            outline=_blend(BORDER_DIM, k_col, 0.35 + 0.45 * a4),
            width=1,
        )
        draw.text((kx0 + 10, 586), k_label, font=f_mono, fill=TEXT_MUTED)
        draw.text((kx0 + 10, 604), k_val, font=f_mono_b, fill=k_col)

    # --- RIGHT PANEL: FinOps Prompt Compression & $/10k Conversations ---
    rx0 = 650
    draw.text((rx0, 398), "FinOps Cost Arbitrage (10k Multi-Turn Convs)", font=f_mono_b, fill=TEXT_MAIN)

    # Visual Prompt Token Compression strip
    draw.rounded_rectangle(
        (rx0, 424, 1144, 496),
        radius=10,
        fill=_blend(SUB_BG, EMERALD, 0.06 + 0.08 * a4),
        outline=_blend(BORDER_DIM, EMERALD, 0.35 + 0.5 * a4),
        width=1,
    )
    draw.text((rx0 + 14, 432), "Prompt Token Compression (Baked into Weights)", font=f_mono, fill=TEXT_MUTED)
    # Fat bar vs Lean bar
    draw.rounded_rectangle((rx0 + 14, 454, rx0 + 300, 468), radius=4, fill=ROSE)
    draw.text((rx0 + 308, 453), "1,647 tok (Fat)", font=f_mono, fill=TEXT_MUTED)
    draw.rounded_rectangle((rx0 + 14, 474, rx0 + 44, 488), radius=4, fill=EMERALD)
    draw.text((rx0 + 52, 473), "167 tok (Fine-Tuned Lean)", font=f_mono_b, fill=EMERALD)
    draw.text((1026, 465), "-89.87%", font=f_big, fill=EMERALD)

    # Cost Table rows
    cost_rows = [
        ("Frontier API (GPT-4o / Sonnet) + Fat Prompt", "$120.40", TEXT_MUTED, False),
        ("Mid-Tier API (4o-mini / Flash) + Fat Prompt", "  $7.22", TEXT_MUTED, False),
        ("Local Base 0.5B (Q8_0) + Fat Prompt", "  $0.67", TEXT_MUTED, False),
        ("Local Fine-Tuned 0.5B (Q8_0) + Lean Prompt", "  $0.17  (-99.86%)", EMERALD, True),
    ]
    for r_idx, (label, cost_str, col, highlight) in enumerate(cost_rows):
        ry = 510 + r_idx * 30
        if highlight:
            draw.rounded_rectangle(
                (rx0, ry - 4, 1144, ry + 23),
                radius=6,
                fill=_blend(SUB_BG, EMERALD, 0.16 + 0.10 * a4),
                outline=EMERALD,
                width=1,
            )
        draw.text((rx0 + 10, ry), label, font=f_pill if not highlight else f_mono_b, fill=TEXT_MAIN if highlight else TEXT_MUTED)
        cw = draw.textlength(cost_str, font=f_mono_b)
        draw.text((1134 - cw, ry), cost_str, font=f_mono_b, fill=col)

    # Bottom Timeline Progress Bar
    prog_w = int((WIDTH - 72) * (frame_idx / TOTAL_FRAMES))
    draw.rounded_rectangle((36, 660, WIDTH - 36, 666), radius=3, fill=SUB_BG)
    if prog_w > 6:
        draw.rounded_rectangle((36, 660, 36 + prog_w, 666), radius=3, fill=cur_color)

    return img


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    assets_dir = repo_root / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    out_gif = assets_dir / "architecture-flow.gif"

    frames = [render_frame(i) for i in range(TOTAL_FRAMES)]
    # Quantize with a shared adaptive palette for sharp text and compact GitHub-friendly file size
    quantized = [f.quantize(colors=96, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) for f in frames]
    quantized[0].save(
        out_gif,
        save_all=True,
        append_images=quantized[1:],
        duration=int(1000 / FPS),
        loop=0,
        optimize=True,
    )
    size_kb = out_gif.stat().st_size / 1024.0
    print(f"Generated {out_gif} ({len(frames)} frames, {WIDTH}x{HEIGHT}, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
