"""Contact sheets: many card thumbnails on one image, each labelled with its card id."""

from __future__ import annotations

import io
from typing import Sequence

from PIL import Image, ImageDraw, ImageFont

from document_variant_discovery.data import load_thumb


def show(img: Image.Image, quality: int = 80) -> None:
    """Display an image in the notebook as JPEG (PNG contact sheets bloat the notebook file)."""
    from IPython.display import Image as IPyImage, display

    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=quality)
    display(IPyImage(data=buf.getvalue(), format="jpeg"))


def contact_sheet(
    card_ids: Sequence[str],
    cols: int = 6,
    cell_width: int = 320,
    captions: Sequence[str] | None = None,
    background: str = "white",
) -> Image.Image:
    """Lay thumbnails out on a grid. Cells keep each card's aspect ratio; captions default to card ids."""
    captions = list(captions) if captions is not None else list(card_ids)
    thumbs = [load_thumb(c) for c in card_ids]
    cell_h_img = int(cell_width * 0.72)  # most cards are landscape, about 3:2
    caption_h = 18
    rows = (len(thumbs) + cols - 1) // cols
    pad = 6
    sheet = Image.new(
        "RGB",
        (cols * (cell_width + pad) + pad, rows * (cell_h_img + caption_h + pad) + pad),
        background,
    )
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 13)
    except OSError:
        font = ImageFont.load_default()
    for i, (im, cap) in enumerate(zip(thumbs, captions)):
        r, c = divmod(i, cols)
        x0 = pad + c * (cell_width + pad)
        y0 = pad + r * (cell_h_img + caption_h + pad)
        im = im.copy()
        im.thumbnail((cell_width, cell_h_img))
        sheet.paste(im, (x0 + (cell_width - im.width) // 2, y0 + (cell_h_img - im.height) // 2))
        draw.text((x0 + 2, y0 + cell_h_img + 2), str(cap), fill="black", font=font)
    return sheet


def group_sheet(
    title: str, groups: Sequence[tuple[str, str, Sequence[str]]], cols: int = 8, cell_width: int = 230
) -> Image.Image:
    """Contact sheets stacked under one title, each inside a coloured frame. groups: (heading, frame colour, card ids)."""
    from matplotlib import font_manager

    path = font_manager.findfont("DejaVu Sans")
    big, small = ImageFont.truetype(path, 32), ImageFont.truetype(path, 25)
    frame, gap, title_h, head_h = 7, 14, 58, 44
    blocks = [(heading, color, contact_sheet(ids, cols, cell_width)) for heading, color, ids in groups]
    width = max(b.width for *_, b in blocks) + 2 * (frame + gap)
    height = title_h + sum(b.height + head_h + 2 * frame + gap for *_, b in blocks)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 10), title, fill="#111111", font=big)
    y = title_h
    for heading, color, block in blocks:
        box = (gap, y, width - gap, y + head_h + block.height + 2 * frame)
        draw.rounded_rectangle(box, radius=12, outline=color, width=frame)
        draw.text((gap + 2 * frame, y + frame + 7), heading, fill="#111111", font=small)
        sheet.paste(block, (gap + frame, y + frame + head_h))
        draw.rounded_rectangle(box, radius=12, outline=color, width=frame)
        y = box[3] + gap
    return sheet
