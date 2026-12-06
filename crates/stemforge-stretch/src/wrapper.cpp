#include "signalsmith-stretch.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <new>

#ifdef STEMFORGE_STRETCH_AUDIT_CPP_ALLOCS
namespace {
thread_local bool g_cpp_track_allocs = false;
thread_local uint64_t g_cpp_alloc_count = 0;
thread_local uint64_t g_cpp_dealloc_count = 0;
} // namespace

void* operator new(std::size_t size) {
    if (g_cpp_track_allocs) {
        ++g_cpp_alloc_count;
    }
    void* ptr = std::malloc(size == 0 ? 1 : size);
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

void* operator new(std::size_t size, const std::nothrow_t&) noexcept {
    if (g_cpp_track_allocs) {
        ++g_cpp_alloc_count;
    }
    return std::malloc(size == 0 ? 1 : size);
}

void operator delete(void* ptr) noexcept {
    if (ptr && g_cpp_track_allocs) {
        ++g_cpp_dealloc_count;
    }
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    if (ptr && g_cpp_track_allocs) {
        ++g_cpp_dealloc_count;
    }
    std::free(ptr);
}

void operator delete(void* ptr, const std::nothrow_t&) noexcept {
    if (ptr && g_cpp_track_allocs) {
        ++g_cpp_dealloc_count;
    }
    std::free(ptr);
}
#endif

namespace {

constexpr int kMaxChannels = 16;
constexpr int kMinBlockSamples = 4;
constexpr int kMaxBlockSamples = 131072;
constexpr int kMaxCallFrames = 1 << 20; // 1,048,576 frames (< 2^24 f32 exact int limit)
constexpr float kMinSampleRate = 1000.0f;
constexpr float kMaxSampleRate = 768000.0f;
constexpr float kMinMultiplier = 0.0625f; // -4 octaves (-48 st)
constexpr float kMaxMultiplier = 16.0f;   // +4 octaves (+48 st)
constexpr float kMaxSemitones = 48.0f;
constexpr float kMaxTonalityLimit = 0.5f;
constexpr float kMaxFormantBaseRatio = 0.49f;
constexpr float kMaxPlaybackRate = 16.0f;

template <typename T>
inline T clamp_val(T v, T lo, T hi) noexcept {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

struct InterleavedConstView {
    const float* data;
    int channels;

    struct ChannelView {
        const float* data;
        int channels;
        int channel;

        float operator[](int index) const noexcept {
            return data[static_cast<size_t>(index) * static_cast<size_t>(channels) +
                        static_cast<size_t>(channel)];
        }
    };

    ChannelView operator[](int channel) const noexcept {
        return ChannelView{data, channels, channel};
    }
};

struct InterleavedMutView {
    float* data;
    int channels;

    struct ChannelView {
        float* data;
        int channels;
        int channel;

        float& operator[](int index) noexcept {
            return data[static_cast<size_t>(index) * static_cast<size_t>(channels) +
                        static_cast<size_t>(channel)];
        }
    };

    ChannelView operator[](int channel) noexcept {
        return ChannelView{data, channels, channel};
    }
};

} // namespace

struct StemforgeStretch {
    signalsmith::stretch::SignalsmithStretch<float> inner;
    int channels;

    StemforgeStretch() : inner(), channels(0) {}
    explicit StemforgeStretch(long seed) : inner(seed), channels(0) {}
};

extern "C" {

#ifdef STEMFORGE_STRETCH_AUDIT_CPP_ALLOCS
void stemforge_stretch_cpp_alloc_reset(bool enabled) noexcept {
    g_cpp_alloc_count = 0;
    g_cpp_dealloc_count = 0;
    g_cpp_track_allocs = enabled;
}

uint64_t stemforge_stretch_cpp_alloc_count() noexcept {
    return g_cpp_alloc_count;
}

uint64_t stemforge_stretch_cpp_dealloc_count() noexcept {
    return g_cpp_dealloc_count;
}

static volatile std::uintptr_t g_canary_sink = 0;

void stemforge_stretch_cpp_alloc_canary() noexcept {
    // Exercise the throwing `operator new(size_t)` used by `std::vector`, defeating -O3 heap elision.
    try {
        std::vector<int> v;
        v.reserve(64);
        v.push_back(42);
        g_canary_sink = reinterpret_cast<std::uintptr_t>(v.data());
    } catch (...) {
    }
}
#endif

StemforgeStretch* stemforge_stretch_new(bool has_seed, uint32_t seed) noexcept {
    try {
        if (has_seed) {
            // Mask to 31 bits so conversion to `long` is lossless on both LP64 and Windows LLP64.
            long safe_seed = static_cast<long>(seed & 0x7FFFFFFFu);
            return new StemforgeStretch(safe_seed);
        }
        return new StemforgeStretch();
    } catch (...) {
        return nullptr;
    }
}

void stemforge_stretch_free(StemforgeStretch* handle) noexcept {
    delete handle;
}

bool stemforge_stretch_preset_default(
    StemforgeStretch* handle,
    int channels,
    float sample_rate,
    bool split_computation
) noexcept {
    if (!handle || channels <= 0 || channels > kMaxChannels || !std::isfinite(sample_rate) ||
        sample_rate < kMinSampleRate || sample_rate > kMaxSampleRate) {
        return false;
    }
    try {
        handle->inner.presetDefault(channels, sample_rate, split_computation);
        handle->channels = channels;
        return true;
    } catch (...) {
        return false;
    }
}

bool stemforge_stretch_preset_cheaper(
    StemforgeStretch* handle,
    int channels,
    float sample_rate,
    bool split_computation
) noexcept {
    if (!handle || channels <= 0 || channels > kMaxChannels || !std::isfinite(sample_rate) ||
        sample_rate < kMinSampleRate || sample_rate > kMaxSampleRate) {
        return false;
    }
    try {
        handle->inner.presetCheaper(channels, sample_rate, split_computation);
        handle->channels = channels;
        return true;
    } catch (...) {
        return false;
    }
}

bool stemforge_stretch_configure(
    StemforgeStretch* handle,
    int channels,
    int block_samples,
    int interval_samples,
    bool split_computation
) noexcept {
    if (!handle || channels <= 0 || channels > kMaxChannels ||
        block_samples < kMinBlockSamples || block_samples > kMaxBlockSamples ||
        interval_samples <= 0 || interval_samples > block_samples) {
        return false;
    }
    try {
        handle->inner.configure(channels, block_samples, interval_samples, split_computation);
        handle->channels = channels;
        return true;
    } catch (...) {
        return false;
    }
}

void stemforge_stretch_reset(StemforgeStretch* handle) noexcept {
    if (!handle || handle->channels <= 0) {
        return;
    }
    handle->inner.reset();
}

int stemforge_stretch_input_latency(const StemforgeStretch* handle) noexcept {
    return handle ? handle->inner.inputLatency() : 0;
}

int stemforge_stretch_output_latency(const StemforgeStretch* handle) noexcept {
    return handle ? handle->inner.outputLatency() : 0;
}

int stemforge_stretch_seek_length(const StemforgeStretch* handle) noexcept {
    return handle ? handle->inner.seekLength() : 0;
}

int stemforge_stretch_block_samples(const StemforgeStretch* handle) noexcept {
    return handle ? handle->inner.blockSamples() : 0;
}

int stemforge_stretch_interval_samples(const StemforgeStretch* handle) noexcept {
    return handle ? handle->inner.intervalSamples() : 0;
}

void stemforge_stretch_set_transpose_factor(
    StemforgeStretch* handle,
    float multiplier,
    float tonality_limit
) noexcept {
    if (!handle || !std::isfinite(multiplier) || !std::isfinite(tonality_limit)) {
        return;
    }
    float safe_mult = clamp_val(multiplier, kMinMultiplier, kMaxMultiplier);
    float safe_limit = clamp_val(tonality_limit, 0.0f, kMaxTonalityLimit);
    handle->inner.setTransposeFactor(safe_mult, safe_limit);
}

void stemforge_stretch_set_transpose_semitones(
    StemforgeStretch* handle,
    float semitones,
    float tonality_limit
) noexcept {
    if (!handle || !std::isfinite(semitones) || !std::isfinite(tonality_limit)) {
        return;
    }
    float safe_st = clamp_val(semitones, -kMaxSemitones, kMaxSemitones);
    float safe_limit = clamp_val(tonality_limit, 0.0f, kMaxTonalityLimit);
    handle->inner.setTransposeSemitones(safe_st, safe_limit);
}

void stemforge_stretch_set_formant_factor(
    StemforgeStretch* handle,
    float multiplier,
    bool compensate_pitch
) noexcept {
    if (!handle || !std::isfinite(multiplier)) {
        return;
    }
    float safe_mult = clamp_val(multiplier, kMinMultiplier, kMaxMultiplier);
    handle->inner.setFormantFactor(safe_mult, compensate_pitch);
}

void stemforge_stretch_set_formant_semitones(
    StemforgeStretch* handle,
    float semitones,
    bool compensate_pitch
) noexcept {
    if (!handle || !std::isfinite(semitones)) {
        return;
    }
    float safe_st = clamp_val(semitones, -kMaxSemitones, kMaxSemitones);
    handle->inner.setFormantSemitones(safe_st, compensate_pitch);
}

void stemforge_stretch_set_formant_base_ratio(
    StemforgeStretch* handle,
    float normalized_freq
) noexcept {
    if (!handle || !std::isfinite(normalized_freq)) {
        return;
    }
    float safe_ratio = clamp_val(normalized_freq, 0.0f, kMaxFormantBaseRatio);
    handle->inner.setFormantBase(safe_ratio);
}

void stemforge_stretch_seek_planar(
    StemforgeStretch* handle,
    const float* const* inputs,
    int input_samples,
    double playback_rate
) noexcept {
    if (!handle || !inputs || input_samples <= 0 || input_samples > kMaxCallFrames ||
        handle->channels <= 0 || !std::isfinite(playback_rate) || playback_rate <= 0.0 ||
        playback_rate > static_cast<double>(kMaxPlaybackRate)) {
        return;
    }
    handle->inner.seek(inputs, input_samples, playback_rate);
}

void stemforge_stretch_process_planar(
    StemforgeStretch* handle,
    const float* const* inputs,
    int input_samples,
    float* const* outputs,
    int output_samples
) noexcept {
    if (!handle || !inputs || !outputs || input_samples < 0 || input_samples > kMaxCallFrames ||
        output_samples <= 0 || output_samples > kMaxCallFrames || handle->channels <= 0) {
        return;
    }
    handle->inner.process(inputs, input_samples, outputs, output_samples);
}

void stemforge_stretch_process_interleaved(
    StemforgeStretch* handle,
    const float* input,
    int input_samples,
    float* output,
    int output_samples
) noexcept {
    if (!handle || !input || !output || input_samples < 0 || input_samples > kMaxCallFrames ||
        output_samples <= 0 || output_samples > kMaxCallFrames || handle->channels <= 0) {
        return;
    }
    InterleavedConstView in_view{input, handle->channels};
    InterleavedMutView out_view{output, handle->channels};
    handle->inner.process(in_view, input_samples, out_view, output_samples);
}

void stemforge_stretch_flush_planar(
    StemforgeStretch* handle,
    float* const* outputs,
    int output_samples,
    float playback_rate
) noexcept {
    if (!handle || !outputs || output_samples <= 0 || output_samples > kMaxCallFrames ||
        handle->channels <= 0 || !std::isfinite(playback_rate) || playback_rate < 0.0f ||
        playback_rate > kMaxPlaybackRate) {
        return;
    }
    handle->inner.flush(outputs, output_samples, playback_rate);
}

void stemforge_stretch_flush_interleaved(
    StemforgeStretch* handle,
    float* output,
    int output_samples,
    float playback_rate
) noexcept {
    if (!handle || !output || output_samples <= 0 || output_samples > kMaxCallFrames ||
        handle->channels <= 0 || !std::isfinite(playback_rate) || playback_rate < 0.0f ||
        playback_rate > kMaxPlaybackRate) {
        return;
    }
    InterleavedMutView out_view{output, handle->channels};
    handle->inner.flush(out_view, output_samples, playback_rate);
}

} // extern "C"
