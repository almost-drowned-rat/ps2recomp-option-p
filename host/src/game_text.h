// Lines of text drawn into the game's picture (a port's own menu page in the game's look): Liberation Sans Bold
// (SIL Open Font License 1.1, engine/data/fonts, LICENSES/LiberationFonts-OFL.txt) built into the executable and
// rasterised by stb_truetype (MIT or public domain) - the same letters on every system.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "ps2host/run.h"

namespace ps2host {

// The texts drawn into a `width` x `height` RGBA picture (0xAARRGGBB, transparent where nothing is), each at its
// place in fractions of the picture: its capitals `height` tall, their top at y; its left edge at x (or its right
// edge, `right`), with a dark edge a twelfth of the capitals' height down and right - as the game's own menu
// lettering. The picture's pixels are taken as square. False when the font cannot be read.
// `box` (x0, y0, x1, y1; x1/y1 past the end), when given: in - where *out (already width x height) may hold
// something from before, the rest clear: only that cleared, not the whole picture; out - where this drawing may
// have put something (empty: x1 <= x0). Without it the whole picture is cleared. (P1 2026-12-10: a pulsing prompt
// icon redrawn every frame - the whole 2048 x 1152 layer cleared and scanned, 34 % of God of War II's EE thread.)
bool DrawGameTexts(const std::vector<GameText>& texts, std::uint32_t width, std::uint32_t height,
                   std::vector<std::uint32_t>* out, int* box = nullptr);

// A text's width in fractions of the picture's width (the same picture size and capitals' height).
float GameTextWidth(const std::string& text, float height, std::uint32_t width, std::uint32_t picture_height,
                    float stretch = 1.0f);

}  // namespace ps2host
