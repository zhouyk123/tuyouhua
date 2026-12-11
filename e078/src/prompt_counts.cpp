// Exact all-vocabulary continuations for each configured order at one prompt position.
// 'left' holds up to max_order - 1 tokens from the preceding part of this rank's stream.
#include <cstdint>
#include <cstddef>
#ifdef __AVX2__
#include <immintrin.h>
#endif
extern "C" void histogram(const uint16_t* tokens, size_t size, const uint16_t* left,
                          int left_size, int following, const uint16_t* prompt, int length,
                          int max_order, int64_t* totals, int64_t* counts) {
    if (!size || length < 1) return;
    constexpr int vocab = 50304;
    const int orders = length > max_order ? max_order : length;
    const auto visit = [&](size_t i) {
        const int next = i + 1 < size ? tokens[i + 1] : following;
        if (next < 0) return;  // no continuation at a virtual corpus partition end
        for (int k = 1; k <= orders; ++k) {
            const auto pos = static_cast<int64_t>(i) - k + 1;
            if (pos < -left_size) break;
            const auto word = pos >= 0 ? tokens[pos] : left[left_size + pos];
            if (word != prompt[length - k]) break;
            ++totals[k - 1];
            ++counts[(k - 1) * vocab + next];
        }
    };
    size_t i = 0;
#ifdef __AVX2__
    const auto needle = _mm256_set1_epi16(static_cast<int16_t>(prompt[length - 1]));

    if (tokens[i] == prompt[length - 1]) visit(i);
    for (++i; i + 16 <= size; i += 16) {
        const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tokens + i));
        unsigned hits = static_cast<unsigned>(_mm256_movemask_epi8(_mm256_cmpeq_epi16(x, needle))) & 0x55555555u;
        while (hits) {
            visit(i + __builtin_ctz(hits) / 2);
            hits &= hits - 1;
        }
    }
#endif
    for (; i < size; ++i)
        if (tokens[i] == prompt[length - 1]) visit(i);
}
