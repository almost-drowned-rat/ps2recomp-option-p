/*
 * A game's matrix surround out as 5.1 (ps2host/surround.h).
 */

#include "ps2host/surround.h"

#include <algorithm>
#include <cmath>

namespace ps2host {
namespace surround {

namespace {

// Olli Niemitalo's 90-degree pair (the coefficients squared): y = a (x + y[n-2]) - x[n-2], four in a chain each.
constexpr float kI[4] = {0.6923878f * 0.6923878f, 0.9360654322959f * 0.9360654322959f,
                         0.9882295226860f * 0.9882295226860f, 0.9987488452737f * 0.9987488452737f};
constexpr float kQ[4] = {0.4021921162426f * 0.4021921162426f, 0.8561710882420f * 0.8561710882420f,
                         0.9722909545651f * 0.9722909545651f, 0.9952884791278f * 0.9952884791278f};
constexpr float kNear = 0.8718f, kFar = 0.4899f;   // a surround's share in its own side and in the other
constexpr float kHalf = 0.70710678f;
constexpr float kRate = 48000.0f;

}  // namespace

float QuarterPair::Chain::Step(const float* c, float x) {
    for (int k = 0; k < 4; ++k) {
        float y = c[k] * (x + y2[k]) - x2[k];
        if (std::fabs(y) < 1e-20f) y = 0.0f;        // (silence decaying into denormals: slow on x86)
        x2[k] = x1[k];
        x1[k] = x;
        y2[k] = y1[k];
        y1[k] = y;
        x = y;
    }
    return x;
}

void QuarterPair::Step(float x, float* i, float* q) {
    const float now = i_.Step(kI, x);
    *i = late_;
    late_ = now;
    *q = q_.Step(kQ, x);
}

void QuarterPair::Reset() { *this = QuarterPair(); }

void Decoder::Reset() { *this = Decoder(); }

void Decoder::Process(const float* stereo, float* six, unsigned frames) {
    static const float k = std::exp(-1.0f / (0.010f * kRate));    // the energies' 10 ms
    for (unsigned n = 0; n < frames; ++n) {
        float il, ql, ir, qr;
        left_.Step(stereo[2 * n], &il, &ql);
        right_.Step(stereo[2 * n + 1], &ir, &qr);
        const float sum = il + ir, diff = il - ir;
        el_ = k * el_ + (1.0f - k) * il * il;
        er_ = k * er_ + (1.0f - k) * ir * ir;
        ec_ = k * ec_ + (1.0f - k) * sum * sum;
        es_ = k * es_ + (1.0f - k) * diff * diff;
        // Where the sound is: +1 centre .. -1 surround, +1 left .. -1 right.
        const float cs = (ec_ - es_) / (ec_ + es_ + 1e-20f);
        const float lr = (el_ - er_) / (el_ + er_ + 1e-20f);
        const float gc = std::max(0.0f, cs), gs = std::max(0.0f, -cs), side = std::fabs(lr);
        // The surrounds turned back (Q a quarter ahead of I: the encoder's -90 degrees in the left, +90 in the
        // right undone), each side's own share against the other's.
        const float y = ql, z = -qr;
        const float ls = kNear * y - kFar * z, rs = kNear * z - kFar * y;
        // Steered: a centre-heavy sound into C, out of the fronts; a surround-heavy one out of the fronts and C; a
        // sound panned hard to one side in front alone; neither (ambience) shared, as a passive decoder would.
        const float centre = kHalf * sum * std::max(gc, 0.5f * (1.0f - gs)) * (1.0f - side);
        const float keep = 1.0f - gs;
        const float s = std::max(gs, 0.5f * (1.0f - side) * (1.0f - gc));
        float* o = six + 6 * std::size_t(n);
        o[0] = (il - kHalf * centre) * keep;
        o[1] = (ir - kHalf * centre) * keep;
        o[2] = centre;
        o[3] = 0.0f;
        o[4] = ls * s;
        o[5] = rs * s;
    }
}

}  // namespace surround
}  // namespace ps2host
