// A 32-bit pixel's word in GS local memory and back, in the colour formats' block order (CT32, CT24) or the Z
// formats' (Z32, Z24: the same pages and columns, the block number XOR 24) - convert.comp's Word32 / Pixel32,
// shuffle.comp's PixelZ32. For a depth buffer read as a colour target and back (zconvert.comp, zload.frag).
// Needs scale.glsl.

const uint PSMZ32 = 0x30u, PSMZ24 = 0x31u;

bool IsZ(uint psm) { return psm == PSMZ32 || psm == PSMZ24; }

uint ZBit(uint v, uint i) { return (v >> i) & 1u; }

uint WordOf(uint bp, uint bw, uint psm, uvec2 q) {
    const uint bx = (q.x >> 3u) & 7u, by = (q.y >> 3u) & 3u;
    uint b = (bx & 1u) | ((bx & 2u) << 1u) | ((bx & 4u) << 2u) | ((by & 1u) << 1u) | ((by & 2u) << 2u);
    if (IsZ(psm)) b ^= 24u;
    const uint block = bp + 32u * ((q.y / 32u) * max(bw, 1u) + q.x / 64u) + b;
    const uint column = (q.x & 1u) | ((q.x & 6u) << 1u) | ((q.y & 1u) << 1u) | ((q.y & 6u) << 3u);
    return (block * 64u + column) & ((1u << 20u) - 1u);
}

uvec2 PixelOf(uint word, uint bp, uint bw, uint psm) {
    const uint rel = (word - bp * 64u) & ((1u << 20u) - 1u);
    const uint page = rel / 2048u, inside = rel % 2048u;
    const uint b = (inside / 64u) ^ (IsZ(psm) ? 24u : 0u), c = inside % 64u;
    const uint bx = ZBit(b, 0u) | (ZBit(b, 2u) << 1u) | (ZBit(b, 4u) << 2u);
    const uint by = ZBit(b, 1u) | (ZBit(b, 3u) << 1u);
    const uint x = ZBit(c, 0u) | (ZBit(c, 2u) << 1u) | (ZBit(c, 3u) << 2u);
    const uint y = ZBit(c, 1u) | (ZBit(c, 4u) << 1u) | (ZBit(c, 5u) << 2u);
    const uint w = max(bw, 1u);
    return uvec2((page % w) * 64u + bx * 8u + x, (page / w) * 32u + by * 8u + y);
}

// The other image's pixel for GS pixel `s` at `sub` into the visiting image's core square `span` (scale.glsl's
// ScaleCore / ScaleCoreAt, as convert.comp's SourceAt), clamped to `size`; false where `s` lies outside `limit`.
bool SquareAt(uvec2 s, uvec2 sub, uvec2 span, uvec2 q, uvec2 limit, ivec2 size, out ivec2 at) {
    at = ivec2(0);
    if (s.x >= limit.x || s.y >= limit.y) return false;
    at = min(ivec2(ScaleCoreAt(s, sub, span, q)), size - 1);
    return true;
}
