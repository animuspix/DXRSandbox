#pragma once

#include "DXWrapper.h"
#include "ResourceEnums.h"
#include "RasterSettings.h"
#include "CPUMemory.h"
#include "CoreUtilities.h"

// Resource descriptions: what you fill in to create each kind of GPUResource.
// One struct per kind of resource, then a table mapping each ResourceView to its description (ResourceDesc<view>), in the same
// spirit as ResourceTraits. GPUResource<view>::resrc_desc reads from the table, so call sites don't need to name these directly.

// Shared by every description; textures have two dimensions, everything else one
template<uint32_t numDimensions>
struct ResourceDescBase
{
	LPCWSTR resrcName = L"unnamed";
	uint32_t stride = 0;
	uint32_t dimensions[numDimensions] = {}; // Resource width/heights in number of elements, not bytes (mesh "dimensions" are vertex/index counts)
	CPUMemory::ByteSpan srcData = {}; // Imported resource data, either procedural or loaded from disk

	size_t footprint() const
	{
		size_t bytes = stride;
		for (uint32_t i = 0; i < numDimensions; i++)
		{
			bytes *= dimensions[i];
		}
		return bytes;
	}
};

// Constant buffers + structured buffers: a stride and an element count
struct TypedBufferDesc : public ResourceDescBase<1>
{
	template<typename bufferType>
	void initForCBuffer(LPCWSTR name, CPUMemory::SingleAllocHandle<bufferType> _srcData)
	{
		stride = sizeof(bufferType);
		dimensions[0] = 1;
		srcData = _srcData.GetByteSpan();
		resrcName = name;
	}

	template<typename v>
	void initForStructBuffer(uint32_t numElts, LPCWSTR name, CPUMemory::ArrayAllocHandle<v> _srcData)
	{
		stride = sizeof(v);
		dimensions[0] = numElts;
		srcData = _srcData.GetByteSpan();
		resrcName = name;
	}

	void initForStructBuffer(uint32_t numElts, uint32_t eltStride, LPCWSTR name, CPUMemory::ByteSpan _srcData)
	{
		stride = eltStride;
		dimensions[0] = numElts;
		srcData = _srcData;
		resrcName = name;
	}
};

// Sampled/read-write textures + render-targets
struct TextureDesc : public ResourceDescBase<2>
{
	StandardResrcFmts fmt;
	RasterSettings::MSAASettings msaa;
};

struct DepthStencilDesc : public ResourceDescBase<2>
{
	StandardDepthStencilFormats fmt;
	RasterSettings::MSAASettings msaa;
};

struct VBufferDesc : public ResourceDescBase<1>
{
	StandardResrcFmts eltFmts[CoreConstants::maxEltsPerVertex];
	VertexEltSemantics eltSemantics[CoreConstants::maxEltsPerVertex];
	uint32_t numEltsPerVert = 0;

	template<typename v>
	void init(StandardResrcFmts _eltFmts[sizeof(v) / CoreConstants::eltSizeInBytes],
		VertexEltSemantics _eltSemantics[sizeof(v) / CoreConstants::eltSizeInBytes],
		CPUMemory::ByteSpan _srcData,
		uint32_t numVerts,
		LPCWSTR name) // Semantic formats are expected to increase from the first to the last vertex element (so no POSITION4 then POSITION0 or w/e)
	{
		stride = sizeof(v);

		numEltsPerVert = sizeof(v) / CoreConstants::eltSizeInBytes;
		memcpy(eltFmts, _eltFmts, numEltsPerVert * sizeof(StandardResrcFmts));
		memcpy(eltSemantics, _eltSemantics, numEltsPerVert * sizeof(VertexEltSemantics));

		srcData = _srcData;
		dimensions[0] = numVerts;
		resrcName = name;
	}
};

struct IBufferDesc : public ResourceDescBase<1>
{
	StandardIBufferFmts fmt;
};

namespace CoreUtils
{
	// A vertex buffer + index buffer pair, as uploaded for rasterization
	struct BakedGeoBuffers
	{
		VBufferDesc vbufferDesc;
		IBufferDesc ibufferDesc;
	};

	// Acceleration structures
	// //////////////////////
	//
	// From the application's side, an acceleration structure (AS) is built from an array of instances of models. Each model is
	// a vertex buffer (+ optional index buffer); each instance places one model in the scene with its own transform and settings.
	// The same model can be instanced any number of times.
	//
	// Under the hood (DXWrapper), every distinct model becomes a bottom-level AS (BLAS): the model's triangles in a driver-built BVH.
	// The instances become one top-level AS (TLAS): a BVH over the instances' world-space bounds, where each leaf points at a BLAS.
	// Only the TLAS is ever bound; rays traverse it, then follow each instance's BLAS address into the model's triangles. BLASes
	// are an RHI detail, so applications never see them.

	// A model to instance. Models are matched by their buffers + config, so instancing the same buffers twice shares one BLAS
	struct ASModelDesc
	{
		DXWrapper::DataHandle<D3D_VBUFFER> vBuffer;
		DXWrapper::DataHandle<D3D_IBUFFER> iBuffer;
		bool indexed = true; // Without an index buffer, vertices are read as a plain triangle list (0-1-2, 3-4-5, ...)

		// Opaque geometry never runs any-hit shaders, which lets the traversal hardware commit hits by itself. Mark geometry
		// non-opaque only when it needs any-hit (e.g. alpha-tested cutouts like foliage or fences). Instances can override this
		bool opaque = true;

		ASBuildConfig config;
	};

	// One placement of a model in an acceleration structure. Mirrors D3D12_RAYTRACING_INSTANCE_DESC, with a model where D3D has
	// a BLAS address
	struct ASInstanceDesc
	{
		ASModelDesc model;

		// Object->world transform for this instance; lets meshes stay in local space
		Transform transform = {};

		// Free value for the application (24 bits); D3D doesn't interpret it. Shaders read it back on a hit, through InstanceID()
		// (or RayQuery::CommittedInstanceID()), and can use it to look up per-instance data like materials or attribute buffers.
		// Not to be confused with InstanceIndex(), which is just this instance's position in the array
		uint32_t instanceID = 0;

		// Visibility filter (8 bits). TraceRay()/TraceRayInline() take an InstanceInclusionMask, and an instance is only tested if
		// (instanceMask & InstanceInclusionMask) != 0. E.g. bit 0 = camera-visible, bit 1 = casts shadows; shadow rays passing 0x2
		// skip instances that only set bit 0. 0 hides the instance from every ray
		uint8_t instanceMask = 0xff;

		// Offset into the hit-group table for this instance (24 bits; D3D's InstanceContributionToHitGroupIndex). Only used with
		// shader tables (DispatchRays); inline RayQuery ignores it. The hit-group record that runs on a hit is
		//   RayContributionToHitGroupIndex + MultiplierForGeometryContributionToHitGroupIndex * GeometryIndex + hitGroupIndex
		// where the first two come from TraceRay() (usually: ray type, and the number of ray types). A hit group bundles the
		// closest-hit, any-hit and intersection shaders for one material, so this is how two instances of the same model get
		// different materials/shaders: each points at its own block of hit-group records.
		// DXRSandbox has one hit group so far, so 0 for every instance
		uint32_t hitGroupIndex = 0;

		// Overrides the model's opacity for this instance (D3D12_RAYTRACING_INSTANCE_FLAG_FORCE_OPAQUE/FORCE_NON_OPAQUE)
		enum class OPACITY
		{
			FROM_MODEL,
			FORCE_OPAQUE,
			FORCE_NON_OPAQUE
		};
		OPACITY opacity = OPACITY::FROM_MODEL;

		// Triangle-facing flags (D3D12_RAYTRACING_INSTANCE_FLAG_TRIANGLE_CULL_DISABLE/TRIANGLE_FRONT_COUNTERCLOCKWISE). Combine with |.
		// Facing only matters for rays that ask for culling (RAY_FLAG_CULL_BACK_FACING_TRIANGLES etc.)
		enum TRIANGLE_FLAGS : uint32_t
		{
			TRIANGLES_DEFAULT = 0,
			TRIANGLES_CULL_DISABLE = 1 << 0, // Ignore ray culling flags for this instance (e.g. double-sided foliage)
			TRIANGLES_FRONT_CCW = 1 << 1 // Counter-clockwise triangles (in object space) are front-facing; clockwise by default
		};
		uint32_t triangleFlags = TRIANGLES_DEFAULT;
	};
}

// Acceleration structures: an array of instances, plus build settings for the AS as a whole.
// [instances] only needs to live until the AS is created (registration, or Frame::Finalize for persistent registrations); the
// instance data is copied out then. A ScratchArray works, if it's still in scope at that point
struct AccelStructDesc : public ResourceDescBase<1>
{
	CPUMemory::ArrayAllocHandle<CoreUtils::ASInstanceDesc> instances;
	CoreUtils::ASBuildConfig config;

	void init(LPCWSTR name, CPUMemory::ArrayAllocHandle<CoreUtils::ASInstanceDesc> _instances, CoreUtils::ASBuildConfig _config = {})
	{
		resrcName = name;
		instances = _instances;
		config = _config;
		stride = sizeof(CoreUtils::ASInstanceDesc);
		dimensions[0] = static_cast<uint32_t>(_instances.arrayLen);
	}
};

// View -> description table
// Views without an entry here can't be created (using them is a compile error)
template<ResourceViews view> struct ResourceDesc;
template<> struct ResourceDesc<ResourceViews::CBUFFER> { using type = TypedBufferDesc; };
template<> struct ResourceDesc<ResourceViews::STRUCTBUFFER_RW> { using type = TypedBufferDesc; };
template<> struct ResourceDesc<ResourceViews::TEXTURE_DIRECT_WRITE> { using type = TextureDesc; };
template<> struct ResourceDesc<ResourceViews::TEXTURE_SUPPORTS_SAMPLING> { using type = TextureDesc; };
template<> struct ResourceDesc<ResourceViews::TEXTURE_RENDER_TARGET> { using type = TextureDesc; };
template<> struct ResourceDesc<ResourceViews::TEXTURE_DEPTH_STENCIL> { using type = DepthStencilDesc; };
template<> struct ResourceDesc<ResourceViews::VBUFFER> { using type = VBufferDesc; };
template<> struct ResourceDesc<ResourceViews::IBUFFER> { using type = IBufferDesc; };
template<> struct ResourceDesc<ResourceViews::RT_SCENE_ACCEL_STRUCTURE> { using type = AccelStructDesc; };

template<ResourceViews view>
using ResourceDescFor = typename ResourceDesc<view>::type;
