#version 450
// PS2HOST_GPU_WHATIF=minfrag (diagnosis only - WRONG pictures): in place of gs.frag in every draw pipeline, the least a
// fragment shader can be - the vertex colour out, the blender's factor a constant, no texture, no discard, no depth
// written - with the pipelines, their state (blending, depth test, attachments) and the passes as they are: what the
// draws cost in rasterising, depth testing and blending alone (P1's draw split, 12-04). Compiled as gs.frag is: two
// outputs (dual-source blending) and, with SINGLE_OUTPUT, one.

layout(location = 0) in vec4 shade;

#ifdef SINGLE_OUTPUT
layout(location = 0) out vec4 colour;
#else
layout(location = 0, index = 0) out vec4 colour;
layout(location = 0, index = 1) out vec4 factor;
#endif

void main() {
    colour = shade;
#ifndef SINGLE_OUTPUT
    factor = vec4(0.5);
#endif
}
