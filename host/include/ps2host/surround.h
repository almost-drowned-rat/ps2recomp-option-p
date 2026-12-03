/*
 * A game's own matrix surround out as 5.1 (the maintainer 2026-11-26: use what the game offers, so that every modern
 * device can play it - nothing the game did not offer, the old standard joined to the new one).
 *
 * A PS2 game's surround mode (God of War II's "Sound Mode: Surround") encodes five channels into its two, as Dolby
 * Pro Logic II does: the centre in both at -3 dB, the surrounds in both turned a quarter period (90 degrees), the left
 * one mostly in the left (0.8718 / 0.4899) and the other way round. On the console a receiver with such a decoder
 * took them apart; a PC's 5.1 device, a soundbar or a pair of headphones with virtual surround takes channels, not a
 * matrix. The decoder here takes the two apart again: the 90-degree turn undone by a pair of all-pass chains (Olli
 * Niemitalo's, a quarter period apart within a degree from 100 Hz to 15 kHz), then steered by the sound's direction
 * (the sum's energy against the difference's: centre or surround; left's against right's: a sound panned hard to one
 * side stays in front) - each source back on its own speaker, about 11 dB above the others at worst (host test).
 * No LFE of its own (the game gave none): the device's bass management, as for the fronts.
 *
 * Out: FL FR FC LFE BL BR, as WAVEFORMATEXTENSIBLE's KSAUDIO_SPEAKER_5POINT1 and SDL's six channels have them.
 */
#pragma once

namespace ps2host {
namespace surround {

/* Two all-pass chains a quarter period apart: I (one sample late) the reference, Q 90 degrees ahead of it. */
class QuarterPair {
public:
    void Step(float x, float* i, float* q);
    void Reset();

private:
    struct Chain {
        float x1[4] = {}, x2[4] = {}, y1[4] = {}, y2[4] = {};
        float Step(const float* c, float x);
    };
    Chain i_, q_;
    float late_ = 0.0f;
};

class Decoder {
public:
    /* `frames` stereo frames (interleaved) into as many six-channel ones. */
    void Process(const float* stereo, float* six, unsigned frames);
    void Reset();

private:
    QuarterPair left_, right_;
    float el_ = 1e-9f, er_ = 1e-9f, ec_ = 1e-9f, es_ = 1e-9f;     // 10 ms energies: left, right, sum, difference
};

}  // namespace surround
}  // namespace ps2host
