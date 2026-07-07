// Shared GPU/CPU scene functions for the raymarcher — lives in a header to
// demonstrate that helpers don't have to sit in the scanned .cpp: any
// function defined in your own headers transpiles the same way.
#pragma once

#include <sisome.hpp>

inline float scene(sm::float3 p) {
    float ball = sm::length(p - sm::float3{0.0f, 0.35f, 0.0f}) - 0.85f;
    float ground = p.y + 0.5f;
    return sm::min(ball, ground);
}

inline sm::float3 scene_normal(sm::float3 p) {
    float e = 5e-4f;
    return sm::normalize(sm::float3{
        scene(p + sm::float3{e, 0.0f, 0.0f}) - scene(p - sm::float3{e, 0.0f, 0.0f}),
        scene(p + sm::float3{0.0f, e, 0.0f}) - scene(p - sm::float3{0.0f, e, 0.0f}),
        scene(p + sm::float3{0.0f, 0.0f, e}) - scene(p - sm::float3{0.0f, 0.0f, e})});
}
