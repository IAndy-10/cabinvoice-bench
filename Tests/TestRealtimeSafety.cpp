/// Real-time safety test.
/// Runs the plugin's real processBlock() (CabinVoiceBenchAudioProcessor, with
/// the Silero VAD worker running) in every mode and counts heap operations and
/// mutex locks made on the calling (audio) thread. Every block must make zero,
/// including the block that switches mode.
///
/// Counted:
///   - every replaceable operator new / delete (all platforms);
///   - every malloc / calloc / realloc / free, via libmalloc's malloc_logger
///     hook (macOS);
///   - every pthread_mutex_lock / trylock made from code linked into this
///     binary (JUCE, RNNoise, the plugin). juce::CriticalSection is a pthread
///     mutex. std::mutex lives in libc++.dylib and is not seen here; Source/
///     does not use it (checked by grep in the README).
/// Each hook is self-checked with a canary; a hook that does not fire is
/// reported, and the test fails if the operator new or mutex hook is missing.
/// Work on other threads (ONNX Runtime inference in the VAD worker) is not
/// counted: it is off the audio thread by design.
/// Returns 0 on pass, 1 on fail.

#include "../Source/Plugin/PluginProcessor.h"
#include "../Source/Parameters/ParameterIDs.h"

#include <atomic>
#include <dlfcn.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <new>
#include <pthread.h>
#include <random>
#include <vector>

// ---------------------------------------------------------------------------
// Heap-operation counter, armed for one thread at a time
// ---------------------------------------------------------------------------
namespace rt {

std::atomic<uintptr_t> armedThread{ 0 };   // 0 = disarmed
std::atomic<long> newCount{ 0 }, deleteCount{ 0 }, mallocCount{ 0 }, freeCount{ 0 }, lockCount{ 0 };

inline uintptr_t self() noexcept { return reinterpret_cast<uintptr_t>(pthread_self()); }
inline bool armedHere() noexcept
{
    const auto t = armedThread.load(std::memory_order_relaxed);
    return t != 0 && t == self();
}

void arm()    { newCount = deleteCount = mallocCount = freeCount = lockCount = 0; armedThread = self(); }
void disarm() { armedThread = 0; }
long heapOps() { return newCount + deleteCount + mallocCount + freeCount; }

} // namespace rt

#if defined(__APPLE__)
// libmalloc calls this for every allocation and free when it is non-null
// (the hook behind MallocStackLogging). Type bits from <malloc/malloc.h>'s
// private stack_logging.h: 2 = allocate, 4 = deallocate.
extern "C" {
typedef void(malloc_logger_t)(uint32_t type, uintptr_t arg1, uintptr_t arg2, uintptr_t arg3,
                              uintptr_t result, uint32_t numHotFramesToSkip);
extern malloc_logger_t* malloc_logger;
}

static void countingMallocLogger(uint32_t type, uintptr_t, uintptr_t, uintptr_t, uintptr_t, uint32_t)
{
    if (!rt::armedHere())
        return;
    if (type & 2u) rt::mallocCount.fetch_add(1, std::memory_order_relaxed);
    if (type & 4u) rt::freeCount.fetch_add(1, std::memory_order_relaxed);
}
#endif

// Mutex locks: references from this binary bind to these definitions; they
// count, then forward to the system implementation.
using MutexFn = int (*)(pthread_mutex_t*);
static MutexFn realLock = nullptr, realTryLock = nullptr;

extern "C" int pthread_mutex_lock(pthread_mutex_t* m)
{
    if (realLock == nullptr) realLock = reinterpret_cast<MutexFn>(dlsym(RTLD_NEXT, "pthread_mutex_lock"));
    if (rt::armedHere()) rt::lockCount.fetch_add(1, std::memory_order_relaxed);
    return realLock(m);
}
extern "C" int pthread_mutex_trylock(pthread_mutex_t* m)
{
    if (realTryLock == nullptr) realTryLock = reinterpret_cast<MutexFn>(dlsym(RTLD_NEXT, "pthread_mutex_trylock"));
    if (rt::armedHere()) rt::lockCount.fetch_add(1, std::memory_order_relaxed);
    return realTryLock(m);
}

static void* countedNew(std::size_t n)
{
    if (rt::armedHere()) rt::newCount.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n == 0 ? 1 : n)) return p;
    throw std::bad_alloc();
}
static void* countedNewAligned(std::size_t n, std::align_val_t a)
{
    if (rt::armedHere()) rt::newCount.fetch_add(1, std::memory_order_relaxed);
    void* p = nullptr;
    const auto al = std::max(static_cast<std::size_t>(a), sizeof(void*));
    if (posix_memalign(&p, al, n == 0 ? 1 : n) == 0) return p;
    throw std::bad_alloc();
}
static void countedDelete(void* p) noexcept
{
    if (p == nullptr) return;
    if (rt::armedHere()) rt::deleteCount.fetch_add(1, std::memory_order_relaxed);
    std::free(p);
}

void* operator new(std::size_t n)                                        { return countedNew(n); }
void* operator new[](std::size_t n)                                      { return countedNew(n); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept        { try { return countedNew(n); } catch (...) { return nullptr; } }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept      { try { return countedNew(n); } catch (...) { return nullptr; } }
void* operator new(std::size_t n, std::align_val_t a)                    { return countedNewAligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a)                  { return countedNewAligned(n, a); }
void operator delete(void* p) noexcept                                   { countedDelete(p); }
void operator delete[](void* p) noexcept                                 { countedDelete(p); }
void operator delete(void* p, std::size_t) noexcept                      { countedDelete(p); }
void operator delete[](void* p, std::size_t) noexcept                    { countedDelete(p); }
void operator delete(void* p, std::align_val_t) noexcept                 { countedDelete(p); }
void operator delete[](void* p, std::align_val_t) noexcept               { countedDelete(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept    { countedDelete(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept  { countedDelete(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept            { countedDelete(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept          { countedDelete(p); }

// ---------------------------------------------------------------------------
namespace {

constexpr double kFs = 48000.0;
constexpr int kMaxBlock = 1024;
constexpr int kBlocks[] = { 64, 128, 256, 512, 1024, 480, 333, 17 };   // irregular host blocks
constexpr double kSecondsPerMode = 10.0;

using Mode = CabinVoiceBenchAudioProcessor::SuppressorMode;

/// Speech-like voiced signal (120 Hz pulses, two formants, 4 Hz syllables)
/// over low-frequency noise, so the VAD and both suppressors do real work.
std::vector<float> makeInput(size_t len)
{
    std::vector<float> x(len);
    std::mt19937 rng(7);
    std::normal_distribution<float> g(0.0f, 1.0f);
    const int period = static_cast<int>(kFs / 120.0);
    double y1 = 0, y2 = 0, lp = 0;
    const double r = std::exp(-M_PI * 120.0 / kFs);
    const double a1 = 2.0 * r * std::cos(2.0 * M_PI * 700.0 / kFs), a2 = -r * r;
    for (size_t n = 0; n < len; ++n) {
        const double f = ((n % period) == 0 ? 1.0 : 0.0) + a1 * y1 + a2 * y2;
        y2 = y1; y1 = f;
        const double env = 0.5 * (1.0 - std::cos(2.0 * M_PI * 4.0 * n / kFs));
        lp += 0.02 * (g(rng) - lp);                                   // ~150 Hz rumble
        x[n] = static_cast<float>(0.03 * f * env + 0.05 * lp);
    }
    return x;
}

void setParam(CabinVoiceBenchAudioProcessor& p, const juce::ParameterID& id, float plainValue)
{
    auto* param = p.apvts.getParameter(id.getParamID());
    param->setValueNotifyingHost(param->convertTo0to1(plainValue));
}

struct Runner {
    CabinVoiceBenchAudioProcessor& proc;
    const std::vector<float>& input;
    juce::AudioBuffer<float> buffer{ 1, kMaxBlock };
    juce::MidiBuffer midi;
    size_t pos = 0, blockIdx = 0;

    void block()
    {
        const int n = kBlocks[blockIdx++ % std::size(kBlocks)];
        if (pos + static_cast<size_t>(n) > input.size()) pos = 0;
        buffer.setSize(1, n, false, false, true);                    // no realloc: n <= kMaxBlock
        buffer.copyFrom(0, 0, input.data() + pos, n);
        proc.processBlock(buffer, midi);
        pos += static_cast<size_t>(n);
    }
};

} // namespace

int main()
{
    juce::ScopedJuceInitialiser_GUI juceInit;   // message manager: the processor's AsyncUpdater posts to it

#if defined(__APPLE__)
    malloc_logger = &countingMallocLogger;
    {   // canary: confirm the hook sees malloc on this libmalloc
        rt::arm();
        void* volatile p = std::malloc(64);
        std::free(p);
        rt::disarm();
    }
    const bool mallocHooked = rt::mallocCount > 0 && rt::freeCount > 0;
#else
    const bool mallocHooked = false;
#endif
    {   // canary: operator new
        rt::arm();
        auto* volatile p = new int(1);
        delete p;
        rt::disarm();
    }
    const bool newHooked = rt::newCount > 0 && rt::deleteCount > 0;
    {   // canary: a JUCE lock
        juce::CriticalSection cs;
        rt::arm();
        { const juce::ScopedLock sl(cs); }
        rt::disarm();
    }
    const bool lockHooked = rt::lockCount > 0;

    std::printf("Real-time safety test (processBlock, 48 kHz, irregular blocks 17-1024)\n");
    std::printf("  counting: operator new/delete %s, malloc/free %s, mutex locks %s\n",
                newHooked ? "yes" : "NO", mallocHooked ? "yes (malloc_logger)" : "no (hook unavailable)",
                lockHooked ? "yes" : "NO");
    if (!newHooked || !lockHooked) { std::printf("FAIL: a required hook is not active\n"); return 1; }

    auto proc = std::make_unique<CabinVoiceBenchAudioProcessor>();
    proc->setPlayConfigDetails(1, 1, kFs, kMaxBlock);
    proc->prepareToPlay(kFs, kMaxBlock);
    std::printf("  VAD model loaded: %s, RNNoise active: %s\n",
                proc->isVadModelLoaded() ? "yes" : "no", proc->isRNNoiseAvailable() ? "yes" : "no");

    const auto input = makeInput(static_cast<size_t>(kFs * 4));
    Runner run{ *proc, input };

    bool ok = proc->isVadModelLoaded() && proc->isRNNoiseAvailable();
    if (!ok) std::printf("  FAIL: VAD model or RNNoise not active, so the test would not exercise them\n");

    const struct { Mode mode; const char* name; } modes[] = {
        { Mode::Bypass, "bypass" }, { Mode::Wiener, "wiener" }, { Mode::RNNoise, "rnnoise" },
    };

    for (const auto& m : modes) {
        setParam(*proc, PluginParamIDs::mode, static_cast<float>(m.mode));

        rt::arm();
        run.block();                                   // first block: picks up the mode change
        rt::disarm();
        const long switchOps = rt::heapOps(), switchLocks = rt::lockCount;

        long steadyOps = 0, steadyLocks = 0, blocks = 0;
        const int segments = 4;                        // strength and gains move between segments
        size_t samples = 0;
        for (int s = 0; s < segments; ++s) {
            setParam(*proc, PluginParamIDs::strength, s % 2 == 0 ? 1.0f : 0.25f);
            setParam(*proc, PluginParamIDs::inputGain, s % 2 == 0 ? 0.0f : -6.0f);
            rt::arm();
            const size_t target = static_cast<size_t>(kFs * kSecondsPerMode / segments);
            for (size_t done = 0; done < target; ++blocks) {
                run.block();
                done += static_cast<size_t>(run.buffer.getNumSamples());
            }
            rt::disarm();
            steadyOps += rt::heapOps();
            steadyLocks += rt::lockCount;
            samples += target;
        }

        const bool pass = steadyOps == 0 && steadyLocks == 0 && switchOps == 0 && switchLocks == 0;
        ok &= pass;
        std::printf("  %-8s mode switch: %ld heap ops, %ld locks | steady: %ld heap ops, %ld locks in %ld blocks (%.0f s)  %s\n",
                    m.name, switchOps, switchLocks, steadyOps, steadyLocks, blocks, samples / kFs,
                    pass ? "PASS" : "FAIL");
    }

    proc->releaseResources();
#if defined(__APPLE__)
    malloc_logger = nullptr;
#endif
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
