"""Video filter chain assembly: chat handling, crop, scale, aspect normalisation."""

from __future__ import annotations

from dataclasses import dataclass

from .. import chat


@dataclass
class Geom:
    width: int
    height: int


def build(source: Geom, region: list[int] | None, action: str,
          pad: int, blur_sigma: int, target_height: int) -> tuple[str, Geom]:
    """Return (filter chain, resulting geometry).

    `action` is only meaningful when a region is present; `keep` leaves the band in.
    """
    width, height = source.width, source.height
    chain: list[str] = []

    applied = False
    if region and action != "keep":
        x, y, w, h = chat.pad_region(region, pad, width, height)
        if action == "crop":
            cropped = chat.crop_target([x, y, w, h], width, height)
            if cropped:
                width, height = cropped
                if w >= source.width:
                    # horizontal band: drop top or bottom strip
                    chain.append(f"crop={width}:{height}:0:{y if y > 0 else h}")
                else:
                    # vertical column: drop left or right strip
                    chain.append(f"crop={width}:{height}:{x if x > 0 else w}:0")
                applied = True
        elif action == "blur":
            chain.append(
                f"split=2[bg][fg];[fg]crop={w}:{h}:{x}:{y},boxblur={blur_sigma}[bb];"
                f"[bg][bb]overlay={x}:{y}"
            )
            applied = True
        elif action == "mask":
            chain.append(f"drawbox=x={x}:y={y}:w={w}:h={h}:color=black@1:t=fill")
            applied = True

    if height != target_height and target_height > 0:
        chain.append(f"scale=-2:{target_height}")

    # even dimensions keep every encoder happy
    chain.append("crop=trunc(iw/2)*2:trunc(ih/2)*2")
    chain.append("setsar=1")

    del applied
    return ",".join(chain), Geom(width, height)
