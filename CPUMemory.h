#pragma once

#include <stdint.h>
#include <string.h>
#include <type_traits>
#include <concepts>
#include <assert.h>
#include <limits>
#include <cstddef>

#undef min
#undef max

// CPU memory for DXRSandbox: two linear allocators carved out of one address-space reservation made at Init().
//
// - The persistent arena holds anything that lives for the rest of the app (scene data, pipeline bundles, render state).
//   Allocations only ever bump a pointer forward, and are never freed individually; everything goes at DeInit().
// - The scratch stack holds short-lived working memory (file contents, loader temporaries, setup streams). Scratch memory is
//   owned by ScratchArray/ScratchSingle objects: each one allocates when it's constructed and rewinds the stack to where it was
//   when it's destroyed. As locals (or members), they're destroyed in reverse order, which is exactly the order a stack needs.
//
// Memory never moves, so handles are plain byte offsets from the reservation's base and pointers taken from them stay valid
// for the allocation's lifetime. (The old allocator compacted memory on every free, which needed two handle tables, half its
// budget as copy scratch, and invalidated every raw pointer whenever anything was freed.)
//
// Pages are reserved up front and committed as each arena grows, so the budgets below cost address space, not memory,
// until they're used.
class CPUMemory
{
	public:
		static constexpr uint64_t persistentBudget = 1024ull * 1024 * 1024; // 1GiB
		static constexpr uint64_t scratchBudget = 1024ull * 1024 * 1024; // 1GiB; the OBJ loader's temporaries are sized from the file and can be large
		static constexpr uint64_t reservationBytes = persistentBudget + scratchBudget;

		// Default alignment for every allocation; enough for SIMD types (float4/vec4) and anything with natural alignment
		static constexpr uint64_t defaultAlignment = alignof(std::max_align_t);

	private:
		using allocHandleMetaT0 = std::conditional_t<(reservationBytes > UINT8_MAX), uint16_t, uint8_t>;
		using allocHandleMetaT1 = std::conditional_t<(reservationBytes > UINT16_MAX), uint32_t, allocHandleMetaT0>;
		using allocHandleMetaT2 = std::conditional_t<(reservationBytes >= UINT32_MAX), uint64_t, allocHandleMetaT1>; // >= keeps UINT32_MAX free for emptyAllocHandle
		using sizeType = allocHandleMetaT2;

	public:
		using MemSize = sizeType;
		using MemOffset = sizeType;
		using AllocHandle = sizeType;

		static constexpr MemSize memSizeLimit = std::numeric_limits<sizeType>().max();
		static constexpr AllocHandle emptyAllocHandle = memSizeLimit;
		static constexpr MemOffset invalidMemOffset = static_cast<MemOffset>(emptyAllocHandle);

	private:
		static char* GetHandlePtr(AllocHandle handle); // Base address + offset; asserts on empty handles

		template<typename ptrType>
		static ptrType* GetHandlePtr(AllocHandle handle)
		{
			// There's probably a better way to implement this
			// Maybe something in C++23ish?
			return reinterpret_cast<ptrType*>(GetHandlePtr(handle));
		}

	public:
		struct ByteSpan
		{
			private:
				AllocHandle owningHandle = emptyAllocHandle;
				MemOffset offset = 0;
				MemSize length = 0;

				ByteSpan(AllocHandle _handle, MemOffset _offset, MemSize _length) : owningHandle(_handle), offset(_offset), length(_length) {}
			
			public:
				template<std::integral sizeTagType>
				void* Bytes(sizeTagType& lengthOut)
				{
					lengthOut = length;
					return GetHandlePtr(owningHandle) + offset;
				}

				bool HasDefinedElements()
				{
					return owningHandle != emptyAllocHandle && length != 0; // Used to also require offset < length, which rejected valid sub-spans
				}

				ByteSpan() : owningHandle(emptyAllocHandle), offset(0), length(0) {};

			friend CPUMemory;
		};

		static ByteSpan EmptyByteSpan()
		{
			return ByteSpan(emptyAllocHandle, 0, 0);
		}

		template<typename type>
		struct SingleAllocHandle
		{
			using innerType = type;
			AllocHandle handle = emptyAllocHandle;
			SingleAllocHandle(AllocHandle _handle) : handle(_handle) {};

			innerType* operator->() const noexcept
			{
				return CPUMemory::GetHandlePtr<innerType>(handle);
			}

			innerType& operator*() const noexcept
			{
				return *CPUMemory::GetHandlePtr<innerType>(handle);
			}

			friend struct ByteSpan;
			ByteSpan GetByteSpan()
			{
				return ByteSpan(handle, 0, sizeof(innerType));
			}

			SingleAllocHandle() { handle = emptyAllocHandle; }
		};

		template<typename type>
		struct ArrayAllocHandle
		{
			using innerType = type;

			MemSize arrayLen = 0;
			AllocHandle handle = emptyAllocHandle;

			ArrayAllocHandle() : arrayLen(0), handle(emptyAllocHandle) {}
			ArrayAllocHandle(MemSize numElts, AllocHandle _handle) : arrayLen(numElts), handle(_handle) {}

			innerType& operator[](size_t elt) const
			{
				return CPUMemory::GetHandlePtr<innerType>(handle)[elt];
			}

			ByteSpan GetByteSpan()
			{
				return ByteSpan(handle, 0, arrayLen * sizeof(innerType));
			}
		};

	private:
		static void ZeroData(AllocHandle handle, uint64_t size);
		static void FlushData(AllocHandle handle, uint64_t size);
	public:

		// Data helpers
		// (ScratchArray/ScratchSingle are handles too, so they can be passed to any of these)
		//////////////////////////////////////////////////////////////////////////////////////

		template<typename type>
		static void ZeroData(ArrayAllocHandle<type> arrayHandle)
		{
			ZeroData(arrayHandle.handle, arrayHandle.arrayLen * sizeof(type));
		}

		// Inverse of [ZeroData]; set every byte in the given block
		template<typename type>
		static void FlushData(ArrayAllocHandle<type> arrayHandle)
		{
			FlushData(arrayHandle.handle, arrayHandle.arrayLen * sizeof(type));
		}

		template<typename type>
		static void CopyData(ArrayAllocHandle<type> src, ArrayAllocHandle<type> dst)
		{
			assert(src.arrayLen <= dst.arrayLen);
			memcpy(CPUMemory::GetHandlePtr<type>(dst.handle), CPUMemory::GetHandlePtr<type>(src.handle), src.arrayLen * sizeof(type));
		}

		// Fills all of [dst] from [src]
		template<typename type>
		static void CopyData(const void* src, ArrayAllocHandle<type> dst)
		{
			assert(src != nullptr);
			memcpy(CPUMemory::GetHandlePtr<type>(dst.handle), src, dst.arrayLen * sizeof(type));
		}

		static void CopyData(ByteSpan src, void* dst)
		{
			assert(dst != nullptr);
			memcpy(dst, GetHandlePtr(src.owningHandle) + src.offset, src.length);
		}

		template<typename type>
		static int CompareData(ArrayAllocHandle<type> a, ArrayAllocHandle<type> b)
		{
			assert(a.arrayLen == b.arrayLen);
			return memcmp(CPUMemory::GetHandlePtr<type>(a.handle), CPUMemory::GetHandlePtr<type>(b.handle), a.arrayLen * sizeof(type));
		}

		// Persistent allocations (live until DeInit)
		/////////////////////////////////////////////

		template<typename type>
		static SingleAllocHandle<type> AllocateSingle()
		{
			return SingleAllocHandle<type>(AllocateRange(sizeof(type), AlignmentFor<type>()));
		}

		template<typename arrayType>
		static ArrayAllocHandle<arrayType> AllocateArray(MemSize num)
		{
			return ArrayAllocHandle<arrayType>(num, AllocateRange(ArrayBytes<arrayType>(num), AlignmentFor<arrayType>()));
		}

		// Scratch allocations
		//////////////////////

		// An array on the scratch stack. Allocated when constructed; when destroyed, the stack rewinds to where it was before this
		// array was allocated. Scratch objects must be destroyed in the reverse order they were made, which locals and members do
		// automatically (it's asserted, for anything stranger). They can't be copied or moved, but they're handles, so they pass to
		// anything taking an ArrayAllocHandle; a handle copied that way must not outlive the ScratchArray it came from.
		// In debug builds, rewound memory is filled with 0xCD so use-after-release reads stand out
		template<typename type>
		class ScratchArray : public ArrayAllocHandle<type>
		{
			public:
				explicit ScratchArray(MemSize num)
				{
					this->arrayLen = num;
					this->handle = ScratchPush(ArrayBytes<type>(num), AlignmentFor<type>(), marker, depth);
				}

				~ScratchArray()
				{
					ScratchPop(marker, depth);
				}

				ScratchArray(const ScratchArray&) = delete;
				ScratchArray& operator=(const ScratchArray&) = delete;

			private:
				MemOffset marker;
				uint32_t depth;
		};

		// One [type] on the scratch stack; same lifetime rules as ScratchArray
		template<typename type>
		class ScratchSingle : public SingleAllocHandle<type>
		{
			public:
				ScratchSingle()
				{
					this->handle = ScratchPush(sizeof(type), AlignmentFor<type>(), marker, depth);
				}

				~ScratchSingle()
				{
					ScratchPop(marker, depth);
				}

				ScratchSingle(const ScratchSingle&) = delete;
				ScratchSingle& operator=(const ScratchSingle&) = delete;

			private:
				MemOffset marker;
				uint32_t depth;
		};

		static void Init();
		static void DeInit(); // Asserts if any scratch memory is still alive

		// Diagnostics: bytes in use + the most ever used, per arena
		struct ArenaStats
		{
			uint64_t usedBytes;
			uint64_t highWaterBytes;
			uint64_t committedBytes;
		};
		static ArenaStats PersistentStats();
		static ArenaStats ScratchStats();

	private:
		template<typename type>
		static constexpr uint64_t AlignmentFor()
		{
			return alignof(type) > defaultAlignment ? alignof(type) : defaultAlignment;
		}

		template<typename type>
		static MemSize ArrayBytes(MemSize num)
		{
			const uint64_t bytes = static_cast<uint64_t>(sizeof(type)) * num;
			assert(bytes < memSizeLimit);
			return static_cast<MemSize>(bytes);
		}

		static AllocHandle AllocateRange(MemSize rangeBytes, uint64_t alignment); // Persistent arena

		// Scratch stack: Push returns the new allocation plus the marker/depth Pop needs to release it
		static AllocHandle ScratchPush(MemSize rangeBytes, uint64_t alignment, MemOffset& markerOut, uint32_t& depthOut);
		static void ScratchPop(MemOffset marker, uint32_t depth);
};
