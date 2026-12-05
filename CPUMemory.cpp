#include "CPUMemory.h"
#include <stdio.h>
#include <algorithm>

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

// One reservation for both arenas: [0, persistentBudget) is the persistent arena, [persistentBudget, reservationBytes) is the scratch stack.
// Handles are byte offsets from [base], so both arenas share one handle space
static char* base = nullptr;

// Pages are committed in chunks as each arena grows past what's committed; nothing is ever decommitted before DeInit
// (the scratch stack's high-water mark stays committed, so re-entering a big scope doesn't fault the pages back in)
static constexpr uint64_t commitGranularity = 2ull * 1024 * 1024;

struct Arena
{
	uint64_t start = 0; // Offset of the arena's first byte from [base]
	uint64_t budget = 0; // Bytes reserved for the arena
	uint64_t top = 0; // Bytes in use (next allocation starts at start + top, before alignment)
	uint64_t committed = 0; // Bytes committed, from [start]
	uint64_t highWater = 0; // Most bytes ever in use
};

static Arena persistentArena;
static Arena scratchArena;
static uint32_t scratchDepth = 0; // Live scratch objects

static uint64_t AlignUp(uint64_t value, uint64_t alignment)
{
	assert((alignment & (alignment - 1)) == 0 && "Alignments must be powers of two");
	return (value + (alignment - 1)) & ~(alignment - 1);
}

static void CommitUpTo(Arena& arena, uint64_t bytesNeeded)
{
	if (bytesNeeded <= arena.committed)
	{
		return;
	}

	const uint64_t newCommitted = std::min(AlignUp(bytesNeeded, commitGranularity), arena.budget);
	void* committed = VirtualAlloc(base + arena.start + arena.committed, static_cast<SIZE_T>(newCommitted - arena.committed), MEM_COMMIT, PAGE_READWRITE);
	assert(committed != nullptr && "Failed to commit CPU memory (system out of memory?)");
	arena.committed = newCommitted;
}

void CPUMemory::Init()
{
	assert(base == nullptr && "CPUMemory::Init() called twice");

	// Reserve address space only; pages are committed as the arenas grow
	base = static_cast<char*>(VirtualAlloc(nullptr, static_cast<SIZE_T>(reservationBytes), MEM_RESERVE, PAGE_NOACCESS));
	assert(base != nullptr && "Failed to reserve CPU memory");

	persistentArena = {};
	persistentArena.start = 0;
	persistentArena.budget = persistentBudget;

	scratchArena = {};
	scratchArena.start = persistentBudget;
	scratchArena.budget = scratchBudget;

	scratchDepth = 0;
}

void CPUMemory::DeInit()
{
	assert(scratchDepth == 0 && "CPUMemory::DeInit() with scratch objects still alive");
	assert(scratchArena.top == 0 && "Scratch memory still in use at DeInit");

#ifdef _DEBUG
	char report[256] = {};
	snprintf(report, sizeof(report), "CPUMemory: persistent high-water %.2f MiB, scratch high-water %.2f MiB\n",
		persistentArena.highWater / (1024.0 * 1024.0), scratchArena.highWater / (1024.0 * 1024.0));
	OutputDebugStringA(report);
#endif

	VirtualFree(base, 0, MEM_RELEASE);
	base = nullptr;
	persistentArena = {};
	scratchArena = {};
}

char* CPUMemory::GetHandlePtr(AllocHandle handle)
{
	assert(base != nullptr && "CPUMemory used before Init()");
	assert(handle != emptyAllocHandle && "Dereferencing an empty CPUMemory handle");
	assert(handle < reservationBytes);
	return base + handle;
}

static CPUMemory::AllocHandle Bump(Arena& arena, uint64_t rangeBytes, uint64_t alignment)
{
	assert(base != nullptr && "CPUMemory used before Init()");

	// Offsets are aligned relative to [base], which VirtualAlloc places on a 64KB boundary
	const uint64_t offset = AlignUp(arena.top, alignment);
	const uint64_t newTop = offset + rangeBytes;
	assert(newTop <= arena.budget && "CPUMemory arena out of space; raise persistentBudget/scratchBudget");

	CommitUpTo(arena, newTop);
	arena.top = newTop;
	arena.highWater = std::max(arena.highWater, newTop);

	return static_cast<CPUMemory::AllocHandle>(arena.start + offset);
}

CPUMemory::AllocHandle CPUMemory::AllocateRange(MemSize rangeBytes, uint64_t alignment)
{
	return Bump(persistentArena, rangeBytes, alignment);
}

CPUMemory::AllocHandle CPUMemory::ScratchPush(MemSize rangeBytes, uint64_t alignment, MemOffset& markerOut, uint32_t& depthOut)
{
	// The marker is taken before alignment padding, so popping releases the padding too
	markerOut = static_cast<MemOffset>(scratchArena.top);
	depthOut = ++scratchDepth;
	return Bump(scratchArena, rangeBytes, alignment);
}

void CPUMemory::ScratchPop(MemOffset marker, uint32_t depth)
{
	assert(depth == scratchDepth && "Scratch objects must be destroyed in the reverse order they were made");
	assert(scratchArena.top >= marker);

#ifdef _DEBUG
	// Poison released memory, so reads through stale handles are obvious
	memset(base + scratchArena.start + marker, 0xCD, static_cast<size_t>(scratchArena.top - marker));
#endif

	scratchArena.top = marker;
	scratchDepth--;
}

CPUMemory::ArenaStats CPUMemory::PersistentStats()
{
	return { persistentArena.top, persistentArena.highWater, persistentArena.committed };
}

CPUMemory::ArenaStats CPUMemory::ScratchStats()
{
	return { scratchArena.top, scratchArena.highWater, scratchArena.committed };
}

void CPUMemory::ZeroData(AllocHandle handle, uint64_t size)
{
	memset(CPUMemory::GetHandlePtr<void>(handle), 0, size);
}

void CPUMemory::FlushData(AllocHandle handle, uint64_t size)
{
	memset(CPUMemory::GetHandlePtr<void>(handle), 0xff, size);
}
