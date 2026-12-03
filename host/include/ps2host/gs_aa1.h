/*
 * AA1 (PRIM bit 7) on a triangle: the pixels along its edges and their coverage - for the software GS
 * (Gs::DrawTriangleEdges) and the GPU bridge (its edge pixels as points) alike.
 *
 * The PS2's rule as PCSX2's software GS has it (GSRasterizer::DrawEdgeTriangle, GPL-3, by hardware tests): along
 * each edge's longer axis one pixel a step - the one beside the edge on the side its fraction says - inside the
 * other two edges' half planes (with the top-left bias), its coverage the distance to the edge. God of War II's
 * button icons are outlines of triangles under a pixel wide: without it a red corner (2026-11-26).
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <utility>

namespace ps2host {
namespace gs {

/* `pixel(x, y, px, py, cov)` for each edge pixel: (px, py) the edge's point it stands for (its attributes'),
   cov 0-127. Positions in pixels after XYOFFSET (12.4 fixed point exactly); the scissor inclusive. */
template <typename Pixel>
void AaTriangleEdges(const float (&vx)[3], const float (&vy)[3], int sx0, int sy0, int sx1, int sy1,
                     const Pixel& pixel) {
    struct P { double x, y; };
    P v[3] = {{vx[0], vy[0]}, {vx[1], vy[1]}, {vx[2], vy[2]}};
    // Sorted by y, ties in order (PCSX2's s_ysort).
    if (v[1].y < v[0].y) std::swap(v[0], v[1]);
    if (v[2].y < v[1].y) std::swap(v[1], v[2]);
    if (v[1].y < v[0].y) std::swap(v[0], v[1]);
    const P d0{v[1].x - v[0].x, v[1].y - v[0].y}, d1{v[2].x - v[0].x, v[2].y - v[0].y};
    if (d0.y * d1.x - d0.x * d1.y == 0) return;        // no area
    const bool clockwise = d0.y * d1.x - d0.x * d1.y < 0;
    const bool tl0 = v[0].y == v[1].y || !clockwise, tl1 = clockwise, tl2 = v[1].y != v[2].y && !clockwise;
    // Edge functions in 12.4 fixed point, at whole pixels: x * fx + y * fy + fz.
    struct F { long long x, y, z; };
    long long xy[3][2];
    for (int i = 0; i < 3; ++i) xy[i][0] = std::llround(v[i].x * 16.0), xy[i][1] = std::llround(v[i].y * 16.0);
    const auto fun = [&](int i, int j, bool tl) {
        // (PCSX2's f0 from vertices 0 and 1: x 16 * (y1 - y0), y 16 * (x0 - x1), z x1 * y0 - x0 * y1.)
        F f{16 * (xy[j][1] - xy[i][1]), 16 * (xy[i][0] - xy[j][0]), xy[j][0] * xy[i][1] - xy[i][0] * xy[j][1]};
        if (clockwise) f = {-f.x, -f.y, -f.z};
        f.z += tl ? 1 : 0;
        return f;
    };
    const F f0 = fun(0, 1, tl0), f1 = fun(2, 0, tl1), f2 = fun(1, 2, tl2);
    const auto edge = [&](const P& p0, const P& p1, const F& fa, const F& fb, bool tl) {
        const double dx = p1.x - p0.x, dy = p1.y - p0.y;
        if (dx == 0 && dy == 0) return;
        const bool step_x = std::fabs(dx) >= std::fabs(dy), pos_x = dx >= 0, pos_y = dy >= 0;
        // side: the outside towards the top or left (true), or the bottom or right.
        const bool side = tl ^ (step_x && dy != 0 && pos_x == pos_y);
        const int dxi = pos_x ? 1 : -1, dyi = pos_y ? 1 : -1;
        const float x0 = float(p0.x), y0 = float(p0.y), x1 = float(p1.x), y1 = float(p1.y);
        const float rx0 = pos_x ? std::ceil(x0 - 1.0f) : std::floor(x0 + 1.0f);
        const float ry0 = pos_y ? std::ceil(y0 - 1.0f) : std::floor(y0 + 1.0f);
        const float rx1 = pos_x ? std::floor(x1 + 1.0f) : std::ceil(x1 - 1.0f);
        const float ry1 = pos_y ? std::floor(y1 + 1.0f) : std::ceil(y1 - 1.0f);
        const int rxi1 = int(rx1), ryi1 = int(ry1);
        const int bx0 = std::max(int(std::floor(std::min(x0, x1))), sx0);
        const int by0 = std::max(int(std::ceil(std::min(y0, y1) - 1.0f)), sy0);
        const int bx1 = std::min(int(std::ceil(std::max(x0, x1))), sx1);
        const int by1 = std::min(int(std::floor(std::max(y0, y1) + 1.0f)), sy1);
        const float delta = float(std::fabs(step_x ? dx : dy));
        // d: the dependent coordinate's fraction, scaled by scale_d.
        const bool pos_d = step_x ? pos_y : pos_x;
        const int scale_d = int(2 * 16 * 16 * delta);
        const int d_d = int(2 * 16 * 16 * float(step_x ? dy : dx));
        int d = int(float(scale_d) * (step_x ? (y0 - ry0) : (x0 - rx0)));
        int xi = int(rx0), yi = int(ry0);
        long long e1 = fa.x * xi + fa.y * yi + fa.z, e2 = fb.x * xi + fb.y * yi + fb.z;
        const auto step_dependent = [&](int s) {
            d -= scale_d * s;
            (step_x ? yi : xi) += s;
            e1 += (step_x ? fa.y : fa.x) * s;
            e2 += (step_x ? fb.y : fb.x) * s;
        };
        const float prestep = step_x ? float(dxi) * (rx0 - x0) : float(dyi) * (ry0 - y0);
        float along = prestep;                  // how far along the driving axis from p0 (the edge's point)
        d += int(float(d_d) * prestep);
        while (d >= scale_d / 2) step_dependent(1);
        while (d < -scale_d / 2) step_dependent(-1);
        for (int guard = 0; guard < 8192; ++guard) {
            const float frac = float(d) / float(scale_d);
            int cov, offset;
            if (frac > 0.0f) {
                cov = int(65535.0f * (side ? 1.0f - frac : frac));
                offset = side ? 0 : 1;
            } else if (frac < 0.0f) {
                cov = int(65535.0f * (side ? -frac : 1.0f + frac));
                offset = side ? -1 : 0;
            } else {    // on the pixel centre: no coverage on a top-left edge, full on a bottom-right one
                cov = tl ? 0 : 65535;
                offset = tl ? (side ? -1 : 1) : 0;
            }
            const int xi2 = xi + (step_x ? 0 : offset), yi2 = yi + (step_x ? offset : 0);
            const long long e12 = e1 + (step_x ? fa.y : fa.x) * offset, e22 = e2 + (step_x ? fb.y : fb.x) * offset;
            if (e12 > 0 && e22 > 0 && bx0 <= xi2 && xi2 <= bx1 && by0 <= yi2 && yi2 <= by1) {
                const double t = delta > 0 ? std::clamp(double(along) / double(delta), 0.0, 1.0) : 0.0;
                pixel(xi2, yi2, p0.x + dx * t, p0.y + dy * t, std::clamp(cov, 0, 65535) >> 9);
            }
            if (step_x ? xi == rxi1 : yi == ryi1) break;
            along += 1.0f;
            d += d_d;
            if (step_x) xi += dxi; else yi += dyi;
            e1 += step_x ? dxi * fa.x : dyi * fa.y;
            e2 += step_x ? dxi * fb.x : dyi * fb.y;
            if (pos_d) {
                if (d >= scale_d / 2) step_dependent(1);
            } else if (d < -scale_d / 2) {
                step_dependent(-1);
            }
        }
    };
    // PCSX2's order and pairing: edge 0-1 inside f1 and f2, 0-2 inside f2 and f0, 1-2 inside f0 and f1.
    edge(v[0], v[1], f1, f2, tl0);
    edge(v[0], v[2], f2, f0, tl1);
    edge(v[1], v[2], f0, f1, tl2);
}

}  // namespace gs
}  // namespace ps2host
