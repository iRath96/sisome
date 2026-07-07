// Sampling helpers for the path tracer — GPU-transpiled from this header,
// and hot-reloadable: edit while ./pathtrace runs.
#pragma once

#include <sisome.hpp>

#include <cmath>

// PCG-ish integer hash: identical bits on CPU and GPU, so both processors
// generate the same sample sequences.
inline sm::uint pcg(sm::uint v) {
    v = v * 747796405u + 2891336453u;
    sm::uint w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}

inline float to01(sm::uint v) {
    return float(v >> 8u) * (1.0f / 16777216.0f);
}

// Cosine-weighted hemisphere direction around n.
inline sm::float3 cosine_dir(sm::float3 n, float r1, float r2) {
    sm::float3 up = std::fabs(n.y) < 0.9f ? sm::float3{0.0f, 1.0f, 0.0f}
                                          : sm::float3{1.0f, 0.0f, 0.0f};
    sm::float3 t = sm::normalize(sm::cross(up, n));
    sm::float3 b = sm::cross(n, t);
    float a = r1 * 6.2831853f;
    float sr = std::sqrt(r2);
    return sm::normalize(t * (std::cos(a) * sr) + b * (std::sin(a) * sr) +
                         n * std::sqrt(1.0f - r2));
}
