#include <cstddef>
#include <cstdint>

// The course hash uses wrapped int32 products followed by a positive remainder.
static inline int32_t row(uint32_t hash) {
    const int32_t rem = static_cast<int32_t>(hash) % (CHANNEL_ROWS - 1);
    return rem < 0 ? rem + CHANNEL_ROWS - 1 : rem;
}

// Striping keeps both context lengths on every owner, as in the public run-1281 layout.
static inline int32_t physical_row(int32_t row_id, bool trigram) {
    if constexpr (STRIPED_ROWS) {
        constexpr int32_t rows_per_channel_per_rank = CHANNEL_ROWS / 4;
        const int32_t rank = row_id % 4;
        const int32_t channel_offset = trigram ? rows_per_channel_per_rank : 0;
        return rank * (2 * rows_per_channel_per_rank) + channel_offset + row_id / 4;
    }
    return row_id + (trigram ? CHANNEL_ROWS : 0);
}

extern "C" int fill_rows(const int32_t* tokens, const int32_t* classes,
                         std::size_t class_count, std::size_t count, int32_t* rows) {
    uint32_t previous = 0;
    uint32_t older = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto token = static_cast<uint32_t>(tokens[i]);
        if (token >= class_count) return -1;
        const auto current = static_cast<uint32_t>(classes[token]);
        // The published row layout reserves a synthetic predecessor at position one.
        const auto bigram_previous = i == 1 ? CHANNEL_ROWS - 1u : previous;
        const int32_t bigram = i ? row((36313u * current) ^ (27191u * bigram_previous)) : CHANNEL_ROWS - 1;
        const int32_t trigram = i >= 2
            ? row((17351u * current) ^ (60961u * previous) ^ (45259u * older))
            : CHANNEL_ROWS - 1;
        rows[i] = physical_row(bigram, false);
        rows[count + i] = physical_row(trigram, true);
        older = previous;
        previous = current;
    }
    return 0;
}
