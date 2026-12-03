#include "CPUMemory.h"
#include <stdio.h>
#include <stdlib.h>
#include <algorithm>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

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
static uint32_t scratchScopeDepth = 0;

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
#ifdef _WIN32
	void* committed = VirtualAlloc(base + arena.start + arena.committed, static_cast<SIZE_T>(newCommitted - arena.committed), MEM_COMMIT, PAGE_READWRITE);
	assert(committed != nullptr && "Failed to commit CPU memory (system out of memory?)");
#endif
	arena.committed = newCommitted;
}

void CPUMemory::Init()
{
	assert(base == nullptr && "CPUMemory::Init() called twice");

#ifdef _WIN32
	// Reserve address space only; pages are committed as the arenas grow
	base = static_cast<char*>(VirtualAlloc(nullptr, static_cast<SIZE_T>(reservationBytes), MEM_RESERVE, PAGE_NOACCESS));
#else
	base = static_cast<char*>(malloc(reservationBytes)); // Fallback; most platforms overcommit lazily anyway
#endif
	assert(base != nullptr && "Failed to reserve CPU memory");

	persistentArena = {};
	persistentArena.start = 0;
	persistentArena.budget = persistentBudget;

	scratchArena = {};
	scratchArena.start = persistentBudget;
	scratchArena.budget = scratchBudget;

	scratchScopeDepth = 0;
}

void CPUMemory::DeInit()
{
	assert(scratchScopeDepth == 0 && "CPUMemory::DeInit() with a ScratchScope still open");
	assert(scratchArena.top == 0 && "Scratch memory still in use at DeInit");

#ifdef _DEBUG
	char report[256] = {};
	snprintf(report, sizeof(report), "CPUMemory: persistent high-water %.2f MiB, scratch high-water %.2f MiB\n",
		persistentArena.highWater / (1024.0 * 1024.0), scratchArena.highWater / (1024.0 * 1024.0));
#ifdef _WIN32
	OutputDebugStringA(report);
#else
	printf("%s", report);
#endif
#endif

#ifdef _WIN32
	VirtualFree(base, 0, MEM_RELEASE);
#else
	free(base);
#endif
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

CPUMemory::AllocHandle CPUMemory::AllocateRange(ARENA arenaID, MemSize rangeBytes, uint64_t alignment)
{
	assert(base != nullptr && "CPUMemory used before Init()");

	Arena& arena = (arenaID == ARENA::PERSISTENT) ? persistentArena : scratchArena;
	if (arenaID == ARENA::SCRATCH)
	{
		assert(scratchScopeDepth > 0 && "Scratch allocations need an open CPUMemory::ScratchScope");
	}

	// Offsets are aligned relative to [base], which VirtualAlloc places on a 64KB boundary
	const uint64_t offset = AlignUp(arena.top, alignment);
	const uint64_t newTop = offset + rangeBytes;
	assert(newTop <= arena.budget && "CPUMemory arena out of space; raise persistentBudget/scratchBudget");

	CommitUpTo(arena, newTop);
	arena.top = newTop;
	arena.highWater = std::max(arena.highWater, newTop);

	return static_cast<AllocHandle>(arena.start + offset);
}

CPUMemory::ScratchScope::ScratchScope()
{
	marker = static_cast<MemOffset>(scratchArena.top);
	depth = ++scratchScopeDepth;
}

CPUMemory::ScratchScope::~ScratchScope()
{
	assert(depth == scratchScopeDepth && "ScratchScopes must end in the reverse order they started");
	assert(scratchArena.top >= marker);

#ifdef _DEBUG
	// Poison released memory, so reads through stale handles are obvious
	memset(base + scratchArena.start + marker, 0xCD, static_cast<size_t>(scratchArena.top - marker));
#endif

	scratchArena.top = marker;
	scratchScopeDepth--;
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
