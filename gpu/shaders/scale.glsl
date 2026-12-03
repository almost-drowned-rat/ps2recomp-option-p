// The internal resolution as gs_renderer.h's GsScale has it: an image's
// pixels to a GS pixel, each way, in 1/1024ths (1024: the PS2's own). Image
// pixel i samples the GS at s(i) = (i + 0.5) / k - 0.5 (gs.vert's half-pixel
// move); GS pixel x owns the image pixels whose s(i) lies in [x, x + 1),
// ScaleEdge(x) to ScaleEdge(x + 1) (clamped to the image), and ScaleMid(x),
// the first of them, is the one taken to memory - x * k + k / 2 at a whole
// factor k. The same integer sums as the C++ (gs_renderer.h), so both sides
// agree to the pixel.

uint ScaleSize(uint size, uint q) { return (size * q + 1023u) >> 10; }
uint ScaleMid(uint at, uint q) { return ((2u * at + 1u) * q + 1023u) >> 11; }
uint ScaleEdge(uint at, uint q) { return at == 0u ? 0u : ScaleMid(at, q); }
// The GS pixel owning an image pixel (ScaleEdge inverted): 0 for those sampling left of it.
uint ScaleBack(uint pixel, uint q) {
    const uint twice = (2u * pixel + 1u) * 1024u;
    return twice <= q ? 0u : (twice - q) / (2u * q);
}

uvec2 ScaleSize(uvec2 size, uvec2 q) { return uvec2(ScaleSize(size.x, q.x), ScaleSize(size.y, q.y)); }
uvec2 ScaleEdge(uvec2 at, uvec2 q) { return uvec2(ScaleEdge(at.x, q.x), ScaleEdge(at.y, q.y)); }
uvec2 ScaleMid(uvec2 at, uvec2 q) { return uvec2(ScaleMid(at.x, q.x), ScaleMid(at.y, q.y)); }
uvec2 ScaleBack(uvec2 pixel, uvec2 q) { return uvec2(ScaleBack(pixel.x, q.x), ScaleBack(pixel.y, q.y)); }

// A GS pixel's core square, [ScaleMid(x), ScaleEdge(x + 1)): the image pixels sampling inside it. GS pixel 0's
// whole square also holds the image's first pixels, which sample left of it (k / 2 of them at a whole factor k):
// no primitive starting at 0 draws them, so they keep whatever was there. A view conversion mapping square to square
// read them for the first rows of every pixel converted from row or column 0 - God of War II's comb at 4x left an
// image row of stale alpha in every eighth GS row of its shadow mask (streaks; P 2026-12-01). For a pixel of the
// image being written, `into` its place in its core square (0 for those first pixels) and `span` the core's size.
void ScaleCore(uvec2 i, uvec2 pixel, uvec2 q, out uvec2 into, out uvec2 span) {
    const uvec2 lo = ScaleMid(pixel, q);
    const uvec2 hi = max(ScaleEdge(pixel + 1u, q), lo + 1u);
    into = uvec2(max(ivec2(i) - ivec2(lo), ivec2(0)));
    span = hi - lo;
}
// The image pixel `into` (of a core square `span` large) stands for in GS pixel s's core square, at the same place
// proportionally (squares differ by an image pixel at a factor that is no whole multiple).
uvec2 ScaleCoreAt(uvec2 s, uvec2 into, uvec2 span, uvec2 q) {
    const uvec2 lo = ScaleMid(s, q);
    const uvec2 other = max(ScaleEdge(s + 1u, q), lo + 1u) - lo;
    return lo + min((2u * into + 1u) * other / (2u * max(span, uvec2(1u))), other - 1u);
}
