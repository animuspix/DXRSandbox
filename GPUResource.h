#pragma once

#include "DXWrapper.h"
#include <type_traits>
#include <tuple>
#include <stdint.h>
#include <cassert>
#include <typeinfo>
#include "ResourceEnums.h"
#include "ResourceTraits.h"
#include "RasterSettings.h"

#include "CPUMemory.h"

template<ResourceViews variant>
struct GPUResource
{
	// For these purposes mesh "dimensions" refer to the length of a vertex/index buffer in vertices/indices, not the  volume of its bounding box/rect/line
	using traits = ResourceTraits<variant>;
	static constexpr uint32_t numDimensions = traits::numDimensions;

	// Dynamically selected constructor argument layouts, depending on resource type
	struct resrc_descs_shared
	{
		LPCWSTR resrcName;

	public:
		uint32_t stride;
		uint32_t dimensions[numDimensions]; // Resource width/heights in number of elements, not bytes
		CPUMemory::ByteSpan srcData = {}; // Imported resource data, either procedural or loaded from disk

		const size_t footprint() const
		{
			uint32_t footprint = 0;
			for (uint32_t i = 0; i < numDimensions; i++)
			{
				footprint += desc.stride * desc.dimensions[i];
			}

			return footprint;
		}
	};

	struct resrc_desc_custom_fmt : public resrc_descs_shared
	{
		// Regular old zero-initialization constructor
		resrc_desc_custom_fmt()
		{
			this->stride = 0;
			for (uint32_t i = 0; i < numDimensions; i++)
			{
				this->dimensions[i] = 0;
			}
			this->resrcName = L"unnamed";
		}
		template<typename bufferType>
		void initForCBuffer(LPCWSTR name, CPUMemory::SingleAllocHandle<bufferType> _srcData)
		{
			this->stride = sizeof(bufferType);
			this->dimensions[0] = 1;

			this->srcData = _srcData.GetByteSpan();
			this->resrcName = name;
		}

		template<typename v>
		void initForStructBuffer(uint32_t numElts, LPCWSTR name, CPUMemory::ArrayAllocHandle<v> _srcData)
		{
			this->stride = sizeof(v);
			this->dimensions[0] = numElts;

			this->srcData = _srcData.GetByteSpan();
			this->resrcName = name;
		}

		void initForStructBuffer(uint32_t numElts, uint32_t eltStride, LPCWSTR name, CPUMemory::ByteSpan _srcData)
		{
			this->stride = eltStride;
			this->dimensions[0] = numElts;
			this->srcData = _srcData;
			this->resrcName = name;
		}
	};
	struct resrc_desc_texture_fmt : public resrc_descs_shared
	{
		using fmtType = typename std::conditional<variant == ResourceViews::TEXTURE_DEPTH_STENCIL, StandardDepthStencilFormats, StandardResrcFmts>::type;
		fmtType fmt;
		RasterSettings::MSAASettings msaa;
	};
	struct resrc_desc_vbuffer_fmt : public resrc_descs_shared
	{
		StandardResrcFmts eltFmts[XPlatConstants::maxVBufferStride / XPlatConstants::eltSizeInBytes];
		VertexEltSemantics eltSemantics[XPlatConstants::maxVBufferStride / XPlatConstants::eltSizeInBytes];
		uint32_t numEltsPerVert;

		template<typename v>
		void init(StandardResrcFmts _eltFmts[sizeof(v) / XPlatConstants::eltSizeInBytes],
			VertexEltSemantics _eltSemantics[sizeof(v) / XPlatConstants::eltSizeInBytes],
			CPUMemory::ByteSpan _srcData,
			uint32_t numVerts,
			LPCWSTR name) // Semantic formats are expected to increase from the first to the last vertex element (so no POSITION4 then POSITION0 or w/e)
		{
			this->stride = sizeof(v);

			numEltsPerVert = sizeof(v) / XPlatConstants::eltSizeInBytes;
			memcpy(eltFmts, _eltFmts, numEltsPerVert * sizeof(StandardResrcFmts));
			memcpy(eltSemantics, _eltSemantics, numEltsPerVert * sizeof(VertexEltSemantics));

			this->srcData = _srcData;
			this->dimensions[0] = numVerts;
			this->resrcName = name;
		}
	};
	struct resrc_desc_ibuffer_fmt : public resrc_descs_shared
	{
		StandardIBufferFmts fmt;
	};
	struct resrc_desc_accelStruct_fmt : public resrc_descs_shared
	{
		DXWrapper::DataHandle<D3D_VBUFFER> src_vbuf;
		DXWrapper::DataHandle<D3D_IBUFFER>* src_ibuf;
		XPlatUtils::AccelStructConfig config;
	};

	// The type of description associated with a specific resource
	static constexpr bool typedBuffer = traits::isTypedBuffer;
	static constexpr bool texture = traits::isTexture;
	static constexpr bool stdTexture = traits::isStdTexture;
	static constexpr bool depthStencil = traits::isDepthStencil;
	static constexpr bool ibuffer = traits::isIBuffer;
	static constexpr bool vbuffer = traits::isVBuffer;

	using vbufferSelector = typename std::conditional<vbuffer, resrc_desc_vbuffer_fmt, resrc_desc_accelStruct_fmt>::type;
	using ibufferSelector = typename std::conditional<ibuffer, resrc_desc_ibuffer_fmt, vbufferSelector>::type;
	using textureSelector = typename std::conditional<texture, resrc_desc_texture_fmt, ibufferSelector>::type;
	using resrc_desc = typename std::conditional<typedBuffer, resrc_desc_custom_fmt, textureSelector>::type;

	using AccessPermissions = typename traits::Permissions;
private:
	// Expecting to expand parameter structs here once I've generated each interface in DXWrapper
	/////////////////////////////////////////////////////////////////////////////////////////////

	struct TypedBufferGenerator
	{
		void operator()(resrc_desc_custom_fmt desc, DXWrapper::DataHandle<variant == ResourceViews::CBUFFER ? D3D_CBUFFER : D3D_STRUCTBUFFER>* buffer_out, AccessPermissions accessSettings, uint32_t pipelineID)
		{
			if constexpr (variant == ResourceViews::CBUFFER)
			{
				*buffer_out = DXWrapper::GenerateConstantBuffer(desc.stride, accessSettings, desc.srcData, pipelineID);
			}
			else if constexpr (variant == ResourceViews::STRUCTBUFFER_RW)
			{
				*buffer_out = DXWrapper::GenerateStructuredBuffer(desc.stride * desc.dimensions[0], desc.stride, desc.dimensions[0], accessSettings, desc.srcData, pipelineID);
			}

			DXWrapper::NameResource(*buffer_out, desc.resrcName);
		}
	};

	struct StdTextureGenerator
	{
		void operator()(resrc_desc_texture_fmt desc, DXWrapper::DataHandle<D3D_TEXTURE>* texture_out, AccessPermissions accessSettings, uint32_t pipelineID)
		{
			// Should maybe use a switch here
			const TextureViews textureView = variant == ResourceViews::TEXTURE_DIRECT_WRITE ? TextureViews::DIRECT_WRITE :
				variant == ResourceViews::TEXTURE_SUPPORTS_SAMPLING ? TextureViews::SUPPORTS_SAMPLING :
				variant == ResourceViews::TEXTURE_RENDER_TARGET ? TextureViews::RENDER_TARGET :
				TextureViews::DEPTH_STENCIL;

			*texture_out = DXWrapper::GenerateStandardTexture(desc.dimensions[0], desc.dimensions[1], desc.fmt, desc.msaa, accessSettings, textureView, desc.srcData, pipelineID);
			DXWrapper::NameResource(*texture_out, desc.resrcName);
		}
	};

	struct DepthTextureGenerator
	{
		void operator()(resrc_desc_texture_fmt desc, DXWrapper::DataHandle<D3D_TEXTURE>* texture_out, AccessPermissions accessSettings, uint32_t pipelineID)
		{
			*texture_out = DXWrapper::GenerateDepthStencilTexture(desc.dimensions[0], desc.dimensions[1], desc.fmt, desc.msaa, accessSettings, desc.srcData, pipelineID);
			DXWrapper::NameResource(*texture_out, desc.resrcName);
		}
	};

	struct IBufferGenerator
	{
		void operator()(resrc_desc_ibuffer_fmt desc, DXWrapper::DataHandle<D3D_IBUFFER>* ibuffer_out, AccessPermissions accessSettings, uint32_t pipelineID)
		{
			*ibuffer_out = DXWrapper::GenerateIndexBuffer(desc.stride * desc.dimensions[0], desc.fmt, accessSettings, desc.srcData, pipelineID);
			DXWrapper::NameResource(*ibuffer_out, desc.resrcName);
		}
	};

	struct VBufferGenerator
	{
		void operator()(resrc_desc_vbuffer_fmt desc, DXWrapper::DataHandle<D3D_VBUFFER>* vbuffer_out, AccessPermissions accessSettings, uint32_t pipelineID)
		{
			*vbuffer_out = DXWrapper::GenerateVertexBuffer(desc.stride * desc.dimensions[0], desc.stride, desc.numEltsPerVert, desc.eltFmts, accessSettings, desc.srcData, pipelineID);
			DXWrapper::NameResource(*vbuffer_out, desc.resrcName);
		}
	};

	struct AccelStructGenerator
	{
		void operator()(resrc_desc_accelStruct_fmt desc, std::pair<DXWrapper::DataHandle<D3D_ACCELSTRUCT_BLAS>, DXWrapper::DataHandle<D3D_ACCELSTRUCT_TLAS>>* accelStruct_out, AccessPermissions accessSettings, uint32_t pipelineID)
		{
			DXWrapper::GenerateAccelStructForGeometry(desc.src_vbuf, desc.src_ibuf, &accelStruct_out->first, &accelStruct_out->second, accessSettings, desc.config, pipelineID);

			// Resolve specific tlas/blas names; assume our resource names are much shorter than 64 chars, hopefully they are...^_^'
			wchar_t blasName[64] = {};
			wchar_t tlasName[64] = {};
			wsprintf(blasName, L"%s_blas", desc.resrcName);
			wsprintf(tlasName, L"%s_tlas", desc.resrcName);

			// Name blas/tlas resources
			DXWrapper::NameResource(accelStruct_out->first, blasName);
			DXWrapper::NameResource(accelStruct_out->second, tlasName);
		}
	};

	using vbufferGen = typename std::conditional<vbuffer, VBufferGenerator, AccelStructGenerator>::type;
	using ibufferGen = typename std::conditional<ibuffer, IBufferGenerator, vbufferGen>::type;
	using stdTextureGen = typename std::conditional<stdTexture, StdTextureGenerator, ibufferGen>::type;
	using depthTextureGen = typename std::conditional<depthStencil, DepthTextureGenerator, stdTextureGen>::type;
	using resrc_gen = typename std::conditional<typedBuffer, TypedBufferGenerator, depthTextureGen>::type;

	static constexpr D3D_OBJ_FMT d3dClassicResrcFinder()
	{
		return traits::isAccelStruct ? D3D_TEXTURE : traits::handleFormat; // Accel structures use a BLAS/TLAS pair instead (see resrc_ty); D3D_TEXTURE keeps the unused generator signature valid
	}

public:

	// Small default constructor to allow for arrays of uninitialized resources; just zeroes everything and returns
	GPUResource<variant>() { memset(this, 0, sizeof(GPUResource<variant>)); }

	// Interfaces
	void InitFromScratch(resrc_desc _desc, AccessPermissions accessSettings, uint32_t pipelineID)
	{
		desc = _desc;
		resrc_gen()(_desc, &resrc, accessSettings, pipelineID);
		gpuAccessSettings = accessSettings;
	}

	// Resource properties
	// We don't really want to modify these after setup
	///////////////////////////////////////////////////

	const resrc_desc GetDesc() const { return desc; }
	const auto GetResrcHandle() const { return resrc; }
	const AccessPermissions GetGPUAccessSettings() const { return gpuAccessSettings; }

private:
	resrc_desc desc; // Resource summary (element type, stride, width/height, etc)
	using resrc_ty = typename std::conditional<variant != ResourceViews::RT_ACCEL_STRUCTURE,
		DXWrapper::DataHandle<d3dClassicResrcFinder()>,
		std::pair<DXWrapper::DataHandle<D3D_ACCELSTRUCT_BLAS>, DXWrapper::DataHandle<D3D_ACCELSTRUCT_TLAS>>>::type;

	resrc_ty resrc; // A handle to the actual API resource each "GPUResource" represents
	// Conditional std::pair allows us to sneakily use two resources behind-the-scenes here
	AccessPermissions gpuAccessSettings;
};

namespace XPlatUtils
{
	struct BakedGeoBuffers
	{
		GPUResource<ResourceViews::VBUFFER>::resrc_desc_vbuffer_fmt vbufferDesc;
		GPUResource<ResourceViews::IBUFFER>::resrc_desc_ibuffer_fmt ibufferDesc;
	};
}
