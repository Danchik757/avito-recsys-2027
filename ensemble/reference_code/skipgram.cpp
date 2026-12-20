#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__FMA__)
#include <immintrin.h>
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

constexpr int dimensions = 64;
constexpr int window = 10;
constexpr int negatives = 5;

static uint64_t random_word(uint64_t &state) {
    uint64_t value = (state += 0x9e3779b97f4a7c15ULL);
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
    return value ^ (value >> 31);
}

extern "C" void skipgram_alias(
    const uint64_t *counts, uint32_t size, float *probability, uint32_t *alias
) {
    if (size == 0) return;
    std::vector<double> scaled(size);
    std::vector<uint32_t> low, high;
    double sum = 0;
    for (uint32_t i = 0; i < size; ++i) {
        scaled[i] = std::pow(static_cast<double>(counts[i]), 0.75);
        sum += scaled[i];
    }
    for (uint32_t i = 0; i < size; ++i) {
        scaled[i] *= size / sum;
        (scaled[i] < 1 ? low : high).push_back(i);
        probability[i] = 1;
        alias[i] = i;
    }
    while (!low.empty() && !high.empty()) {
        const auto a = low.back();
        const auto b = high.back();
        low.pop_back();
        high.pop_back();
        probability[a] = static_cast<float>(scaled[a]);
        alias[a] = b;
        scaled[b] -= 1 - scaled[a];
        (scaled[b] < 1 ? low : high).push_back(b);
    }
}

static float sigmoid(float value) {
    constexpr int bins = 4096;
    static const auto table = [] {
        std::array<float, bins + 1> values{};
        for (int i = 0; i <= bins; ++i) {
            const float x = 16.0f * i / bins - 8.0f;
            values[i] = 1.0f / (1.0f + std::exp(-x));
        }
        return values;
    }();
    if (value <= -8) return 0;
    if (value >= 8) return 1;
    return table[static_cast<int>((value + 8.0f) * (bins / 16.0f))];
}

static void sample_update(
    const float *input, float *output, float *delta, float label, float rate
) {
#if defined(__aarch64__)
    auto accum = vdupq_n_f32(0);
    for (int j = 0; j < dimensions; j += 4) {
        accum = vfmaq_f32(accum, vld1q_f32(input + j), vld1q_f32(output + j));
    }
    const float step = rate * (label - sigmoid(vaddvq_f32(accum)));
    for (int j = 0; j < dimensions; j += 4) {
        const auto old_output = vld1q_f32(output + j);
        vst1q_f32(delta + j, vfmaq_n_f32(vld1q_f32(delta + j), old_output, step));
        vst1q_f32(output + j, vfmaq_n_f32(old_output, vld1q_f32(input + j), step));
    }
#elif defined(__FMA__)
    auto accum = _mm_setzero_ps();
    for (int j = 0; j < dimensions; j += 4) {
        accum = _mm_fmadd_ps(_mm_loadu_ps(input + j), _mm_loadu_ps(output + j), accum);
    }
    alignas(16) float lanes[4];
    _mm_store_ps(lanes, accum);
    const float dot = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    const auto step = _mm_set1_ps(rate * (label - sigmoid(dot)));
    for (int j = 0; j < dimensions; j += 4) {
        const auto old_output = _mm_loadu_ps(output + j);
        _mm_storeu_ps(delta + j, _mm_fmadd_ps(old_output, step, _mm_loadu_ps(delta + j)));
        _mm_storeu_ps(output + j, _mm_fmadd_ps(_mm_loadu_ps(input + j), step, old_output));
    }
#else
    std::array<float, 4> accum{};
    for (int j = 0; j < dimensions; j += 4) {
        for (int lane = 0; lane < 4; ++lane) {
            accum[lane] = std::fma(input[j + lane], output[j + lane], accum[lane]);
        }
    }
    const float dot = (accum[0] + accum[1]) + (accum[2] + accum[3]);
    const float step = rate * (label - sigmoid(dot));
    for (int j = 0; j < dimensions; ++j) {
        const float old_output = output[j];
        delta[j] = std::fma(old_output, step, delta[j]);
        output[j] = std::fma(input[j], step, old_output);
    }
#endif
}

extern "C" void skipgram_train(
    const uint32_t *tokens, const uint32_t *offsets, uint32_t sentences,
    float *inputs, float *outputs, uint32_t size, const float *probability,
    const uint32_t *alias, uint64_t *state, uint64_t processed, uint64_t total
) {
    if (size < 2 || total == 0) return;
    for (uint32_t s = 0; s < sentences; ++s) {
        const auto start = offsets[s];
        const auto end = offsets[s + 1];
        for (uint32_t center = start; center < end; ++center) {
            auto *input = inputs + static_cast<size_t>(tokens[center]) * dimensions;
            const auto radius = 1u + static_cast<uint32_t>(random_word(*state) % window);
            const auto first = center - std::min(radius, center - start);
            const auto last = center + 1 + std::min(radius, end - 1 - center);
            const float progress = static_cast<float>(processed + center) / total;
            const float rate = std::max(0.0001f, 0.025f * (1.0f - progress));
            for (uint32_t neighbor = first; neighbor < last; ++neighbor) {
                if (center == neighbor) continue;
                const auto positive = tokens[neighbor];
                float delta[dimensions]{};
                sample_update(input, outputs + static_cast<size_t>(positive) * dimensions, delta, 1, rate);
                for (int k = 0; k < negatives; ++k) {
                    uint32_t negative;
                    if (size == 2) {
                        negative = 1 - positive;
                    } else {
                        do {
                            const auto word = random_word(*state);
                            const auto column = (static_cast<uint64_t>(static_cast<uint32_t>(word)) * size) >> 32;
                            const float coin = static_cast<float>(word >> 40) / (1u << 24);
                            negative = coin < probability[column] ? column : alias[column];
                        } while (negative == positive);
                    }
                    sample_update(input, outputs + static_cast<size_t>(negative) * dimensions, delta, 0, rate);
                }
                for (int j = 0; j < dimensions; ++j) {
                    input[j] += delta[j];
                }
            }
        }
    }
}
