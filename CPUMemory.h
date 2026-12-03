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
// - The scratch stack holds short-lived working memory (file contents, loader temporaries, setup streams). Scratch allocations
//   are only legal inside a ScratchScope, and every scratch allocation made inside a scope is released when the scope ends.
//   Scopes nest like a stack.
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

			// For data atlassing, nested buffers, etc
			struct ArraySubsetHandle
			{
				public:
					using ownerElementType = type;

				private:
					MemSize lengthInElements = 0;
					MemOffset offsetInElements = 0;
					AllocHandle owningHandle = emptyAllocHandle;

				public:
					ownerElementType& operator[](size_t elt) const
					{
						assert(elt < static_cast<size_t>(lengthInElements));
						assert(owningHandle != emptyAllocHandle);

						return CPUMemory::GetHandlePtr<ownerElementType>(owningHandle)[offsetInElements + elt];
					}

					void ZeroData()
					{
						memset(CPUMemory::GetHandlePtr<ownerElementType>(owningHandle) + offsetInElements, 0x0, lengthInElements * sizeof(ownerElementType));
					}

					void FlushData()
					{
						memset(CPUMemory::GetHandlePtr<ownerElementType>(owningHandle) + offsetInElements, 0xff, lengthInElements * sizeof(ownerElementType));
					}

					void CopyDataFrom(void* src)
					{
						assert(owningHandle != emptyAllocHandle);
						assert(src != nullptr);
						memcpy(CPUMemory::GetHandlePtr<ownerElementType>(owningHandle) + offsetInElements, src, lengthInElements * sizeof(ownerElementType));
					}

					void CopyDataTo(void* dst)
					{
						assert(owningHandle != emptyAllocHandle);
						assert(dst != nullptr);
						memcpy(dst, CPUMemory::GetHandlePtr<ownerElementType>(owningHandle) + offsetInElements, lengthInElements * sizeof(ownerElementType));
					}

					int CompareData(void* other)
					{
						assert(owningHandle != emptyAllocHandle);
						assert(other != nullptr);
						return memcmp(CPUMemory::GetHandlePtr<ownerElementType>(owningHandle) + offsetInElements, other, lengthInElements * sizeof(ownerElementType));
					}

					ByteSpan GetByteSpan()
					{
						return ByteSpan(owningHandle, offsetInElements * sizeof(ownerElementType), lengthInElements * sizeof(ownerElementType)); // ByteSpan offsets are in bytes
					}

					template<typename otherType>
					void CopyDataFrom(ArrayAllocHandle<otherType> src)
					{
						assert(owningHandle != emptyAllocHandle);
						assert(src.handle != emptyAllocHandle);
						assert(src.arrayLen <= lengthInElements);

						CopyDataFrom(GetHandlePtr(src.handle));
					}

					template<typename otherType>
					void CopyDataTo(ArrayAllocHandle<otherType> dst)
					{
						assert(owningHandle != emptyAllocHandle);
						assert(dst.handle != emptyAllocHandle);
						assert(dst.arrayLen <= lengthInElements);

						CopyDataTo(GetHandlePtr(dst.handle));
					}

				friend ArrayAllocHandle<ownerElementType>;
			};

			void SubsetHandle(ArraySubsetHandle& subset, MemSize elementOffset, MemSize elementCount) const
			{
				assert((elementOffset + elementCount) <= arrayLen);

				subset.offsetInElements = elementOffset;
				subset.lengthInElements = elementCount;
				subset.owningHandle = handle;
			}

			ArraySubsetHandle operator+(MemOffset offset) const
			{
				assert(offset < arrayLen);
				assert(handle != emptyAllocHandle);

				ArraySubsetHandle subrange = {};
				SubsetHandle(subrange, offset, arrayLen - offset);

				return subrange;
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

		template<typename type>
		static void ZeroData(ArrayAllocHandle<type> arrayHandle)
		{
			ZeroData(arrayHandle.handle, arrayHandle.arrayLen * sizeof(type));
		}

		template<typename type>
		static void ZeroData(SingleAllocHandle<type> singleHandle)
		{
			ZeroData(singleHandle.handle, sizeof(type));
		}

		// Inverse of [ZeroData]; set every byte in the given block
		template<typename type>
		static void FlushData(ArrayAllocHandle<type> arrayHandle)
		{
			FlushData(arrayHandle.handle, arrayHandle.arrayLen * sizeof(type));
		}

		template<typename type>
		static void FlushData(SingleAllocHandle<type> singleHandle)
		{
			FlushData(singleHandle.handle, sizeof(type));
		}

		template<typename type>
		static void CopyData(ArrayAllocHandle<type> src, ArrayAllocHandle<type> dst)
		{
			const type* ptrSrc = CPUMemory::GetHandlePtr<type>(src.handle);
			type* ptrDst = CPUMemory::GetHandlePtr<type>(dst.handle);

			assert(src.arrayLen <= dst.arrayLen);

			memcpy(ptrDst, ptrSrc, src.arrayLen * sizeof(type));
		}

		template<typename type>
		static void CopyData(ArrayAllocHandle<type> src, void* dst)
		{
			assert(dst != nullptr);

			const type* ptrSrc = CPUMemory::GetHandlePtr<type>(src.handle);
			memcpy(dst, ptrSrc, src.arrayLen * sizeof(type));
		}

		template<typename type>
		static void CopyData(void* src, ArrayAllocHandle<type> dst)
		{
			assert(src != nullptr);
			assert(dst.handle != emptyAllocHandle);
			
			type* ptrDst = CPUMemory::GetHandlePtr<type>(dst.handle);
			memcpy(ptrDst, src, dst.arrayLen * sizeof(type));
		}

		template<typename type>
		static void CopyData(SingleAllocHandle<type> src, SingleAllocHandle<type> dst)
		{
			assert(src.handle != emptyAllocHandle);
			assert(dst.handle != emptyAllocHandle);

			const type* ptrSrc = CPUMemory::GetHandlePtr<type>(src.handle);
			type* ptrDst = CPUMemory::GetHandlePtr<type>(dst.handle);

			memcpy(ptrDst, ptrSrc, sizeof(type));
		}

		template<typename type>
		static void CopyData(SingleAllocHandle<type> src, void* dst)
		{
			assert(dst != nullptr);
			assert(src.handle != emptyAllocHandle);

			const type* ptrSrc = CPUMemory::GetHandlePtr<type>(src.handle);
			memcpy(dst, ptrSrc, sizeof(type));
		}

		template<typename type>
		static void CopyData(void* src, SingleAllocHandle<type> dst)
		{
			assert(src != nullptr);
			assert(dst.handle != emptyAllocHandle);

			type* ptrDst = CPUMemory::GetHandlePtr<type>(dst.handle);
			memcpy(ptrDst, src, sizeof(type));
		}

		static void CopyData(ByteSpan src, void* dst)
		{
			assert(dst != nullptr);
			assert(src.owningHandle != emptyAllocHandle);

			memcpy(dst, GetHandlePtr(src.owningHandle) + src.offset, src.length);
		}

		template<typename type>
		static void CopyData(ArrayAllocHandle<type> src, ArrayAllocHandle<type>::ArraySubsetHandle dst)
		{
			dst.CopyDataFrom(src);
		}

		template<typename type>
		static void CopyData(ArrayAllocHandle<type>::ArraySubsetHandle src, ArrayAllocHandle<type> dst)
		{
			src.CopyDataTo(dst);
		}

		template<typename type>
		static void CopyData(ByteSpan src, ArrayAllocHandle<type> dst)
		{
			assert(src.owningHandle != emptyAllocHandle);
			assert(dst.handle != emptyAllocHandle);
			assert(src.length <= dst.arrayLen * sizeof(type));

			memcpy(GetHandlePtr(dst.handle), GetHandlePtr(src.owningHandle) + src.offset, src.length);
		}

		template<typename type>
		static void CopyData(ArrayAllocHandle<type> src, ByteSpan dst)
		{
			assert(src.handle != emptyAllocHandle);
			assert(dst.owningHandle != emptyAllocHandle);
			assert(src.arrayLen * sizeof(type) <= dst.length);

			memcpy(GetHandlePtr(dst.owningHandle) + dst.offset, GetHandlePtr(src.handle), src.arrayLen * sizeof(type)); // Used to forward to CopyData(dst, src), copying the wrong way
		}

		template<typename type>
		static int CompareData(ArrayAllocHandle<type> a, ArrayAllocHandle<type> b)
		{
			const type* ptrA = CPUMemory::GetHandlePtr<type>(a.handle);
			const type* ptrB = CPUMemory::GetHandlePtr<type>(b.handle);

			assert(a.arrayLen == b.arrayLen);
			return memcmp(ptrA, ptrB, a.arrayLen * sizeof(type));
		}

		template<typename type>
		static int CompareData(SingleAllocHandle<type> a, SingleAllocHandle<type> b)
		{
			const type* ptrA = CPUMemory::GetHandlePtr<type>(a.handle);
			const type* ptrB = CPUMemory::GetHandlePtr<type>(b.handle);
			return memcmp(ptrA, ptrB, sizeof(type));
		}

		template<typename type>
		static int CompareData(ArrayAllocHandle<type> a, void* b)
		{
			assert(b != nullptr);

			type* ptrA = CPUMemory::GetHandlePtr<type>(a.handle);
			return memcmp(ptrA, b, a.arrayLen * sizeof(type));
		}

		template<typename type>
		static int CompareData(void* a, ArrayAllocHandle<type> b)
		{
			return CompareData(b, a);
		}

		// Persistent allocations (live until DeInit)
		/////////////////////////////////////////////

		template<typename type>
		static SingleAllocHandle<type> AllocateSingle()
		{
			return SingleAllocHandle<type>(AllocateRange(ARENA::PERSISTENT, sizeof(type), AlignmentFor<type>()));
		}

		template<typename arrayType, MemSize num>
		static ArrayAllocHandle<arrayType> AllocateArrayStatic()
		{
			static_assert((sizeof(arrayType) * num) < persistentBudget, "Static array is larger than the persistent arena");
			return ArrayAllocHandle<arrayType>(num, AllocateRange(ARENA::PERSISTENT, ArrayBytes<arrayType>(num), AlignmentFor<arrayType>()));
		}

		template<typename arrayType>
		static ArrayAllocHandle<arrayType> AllocateArray(MemSize num)
		{
			return ArrayAllocHandle<arrayType>(num, AllocateRange(ARENA::PERSISTENT, ArrayBytes<arrayType>(num), AlignmentFor<arrayType>()));
		}

		// Scratch allocations (released when the innermost ScratchScope ends; only legal inside one)
		/////////////////////////////////////////////////////////////////////////////////////////////

		template<typename type>
		static SingleAllocHandle<type> AllocateScratchSingle()
		{
			return SingleAllocHandle<type>(AllocateRange(ARENA::SCRATCH, sizeof(type), AlignmentFor<type>()));
		}

		template<typename arrayType, MemSize num>
		static ArrayAllocHandle<arrayType> AllocateScratchArrayStatic()
		{
			static_assert((sizeof(arrayType) * num) < scratchBudget, "Static array is larger than the scratch stack");
			return ArrayAllocHandle<arrayType>(num, AllocateRange(ARENA::SCRATCH, ArrayBytes<arrayType>(num), AlignmentFor<arrayType>()));
		}

		template<typename arrayType>
		static ArrayAllocHandle<arrayType> AllocateScratchArray(MemSize num)
		{
			return ArrayAllocHandle<arrayType>(num, AllocateRange(ARENA::SCRATCH, ArrayBytes<arrayType>(num), AlignmentFor<arrayType>()));
		}

		// Marks the scratch stack on construction and rewinds it on destruction, releasing every scratch allocation made inside.
		// Scopes must end in the reverse order they started (automatic for locals and members); handles to scratch memory must not outlive their scope.
		// In debug builds, rewound memory is filled with 0xCD so use-after-scope reads stand out
		class ScratchScope
		{
			public:
				ScratchScope();
				~ScratchScope();

				ScratchScope(const ScratchScope&) = delete;
				ScratchScope& operator=(const ScratchScope&) = delete;

			private:
				MemOffset marker;
				uint32_t depth;
		};

		static void Init();
		static void DeInit(); // Asserts if a ScratchScope is still open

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
		enum class ARENA
		{
			PERSISTENT,
			SCRATCH
		};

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

		static AllocHandle AllocateRange(ARENA arena, MemSize rangeBytes, uint64_t alignment);
};
