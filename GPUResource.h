#pragma once

#include "DXWrapper.h"
#include <type_traits>
#include <stdint.h>
#include <cassert>
#include "ResourceEnums.h"
#include "ResourceTraits.h"
#include "ResourceDesc.h"

#include "CPUMemory.h"

// Dependent false, for static_asserts in discarded `if constexpr` branches (a plain `false` fires on every instantiation pre-C++23)
template<ResourceViews> inline constexpr bool unhandledView = false;

template<ResourceViews variant>
struct GPUResource
{
	using traits = ResourceTraits<variant>;
	static constexpr uint32_t numDimensions = traits::numDimensions;

	using resrc_desc = ResourceDescFor<variant>; // See ResourceDesc.h
	using AccessPermissions = typename traits::Permissions;
	using resrc_ty = DXWrapper::DataHandle<traits::handleFormat>;

	// Small default constructor to allow for arrays of uninitialized resources; just zeroes everything and returns
	GPUResource() { memset(this, 0, sizeof(GPUResource<variant>)); }

	// Create the API resource behind this GPUResource.
	// One branch per kind of resource; only the branch matching [variant] is compiled for each GPUResource<variant>
	void InitFromScratch(resrc_desc _desc, AccessPermissions accessSettings, uint32_t pipelineID)
	{
		desc = _desc;
		gpuAccessSettings = accessSettings;

		if constexpr (variant == ResourceViews::CBUFFER)
		{
			resrc = DXWrapper::GenerateConstantBuffer(desc.stride, accessSettings, desc.srcData, pipelineID);
		}
		else if constexpr (variant == ResourceViews::STRUCTBUFFER_RW)
		{
			resrc = DXWrapper::GenerateStructuredBuffer(desc.stride * desc.dimensions[0], desc.stride, desc.dimensions[0], accessSettings, desc.srcData, pipelineID);
		}
		else if constexpr (traits::isStdTexture)
		{
			constexpr TextureViews textureView = variant == ResourceViews::TEXTURE_DIRECT_WRITE ? TextureViews::DIRECT_WRITE :
				variant == ResourceViews::TEXTURE_SUPPORTS_SAMPLING ? TextureViews::SUPPORTS_SAMPLING :
				TextureViews::RENDER_TARGET;
			resrc = DXWrapper::GenerateStandardTexture(desc.dimensions[0], desc.dimensions[1], desc.fmt, desc.msaa, accessSettings, textureView, desc.srcData, pipelineID);
		}
		else if constexpr (traits::isDepthStencil)
		{
			resrc = DXWrapper::GenerateDepthStencilTexture(desc.dimensions[0], desc.dimensions[1], desc.fmt, desc.msaa, accessSettings, desc.srcData, pipelineID);
		}
		else if constexpr (traits::isIBuffer)
		{
			resrc = DXWrapper::GenerateIndexBuffer(desc.stride * desc.dimensions[0], desc.fmt, accessSettings, desc.srcData, pipelineID);
		}
		else if constexpr (traits::isVBuffer)
		{
			resrc = DXWrapper::GenerateVertexBuffer(desc.stride * desc.dimensions[0], desc.stride, desc.numEltsPerVert, desc.eltFmts, accessSettings, desc.srcData, pipelineID);
		}
		else if constexpr (traits::isAS)
		{
			resrc = DXWrapper::GenerateAccelStruct(desc.instances, desc.config, accessSettings, pipelineID);
		}
		else
		{
			static_assert(unhandledView<variant>, "No generator for this resource view");
		}

		DXWrapper::NameResource(resrc, desc.resrcName);
	}

	// Resource properties
	// We don't really want to modify these after setup
	///////////////////////////////////////////////////

	const resrc_desc GetDesc() const { return desc; }
	const resrc_ty GetResrcHandle() const { return resrc; }
	const AccessPermissions GetGPUAccessSettings() const { return gpuAccessSettings; }

private:
	resrc_desc desc; // Resource summary (element type, stride, width/height, etc)
	resrc_ty resrc; // A handle to the actual API resource each "GPUResource" represents
	AccessPermissions gpuAccessSettings;
};
