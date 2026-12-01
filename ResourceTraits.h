#pragma once

#include "DXWrapper.h"
#include "ResourceEnums.h"

// Compile-time facts about each resource view, in one place.
// GPUResource, Pipeline and Frame used to re-derive these with their own chains of std::conditional / ternaries;
// they all read from here now, so adding or changing a view means editing one table.
template<ResourceViews view>
struct ResourceTraits
{
	// Categories
	static constexpr bool isCBuffer = view == ResourceViews::CBUFFER;
	static constexpr bool isStructBuffer = view == ResourceViews::STRUCTBUFFER_RW;
	static constexpr bool isTypedBuffer = isCBuffer || isStructBuffer; // Buffers described by a stride + element count
	static constexpr bool isVBuffer = view == ResourceViews::VBUFFER;
	static constexpr bool isIBuffer = view == ResourceViews::IBUFFER;
	static constexpr bool isBuffer = isTypedBuffer || isVBuffer || isIBuffer;

	static constexpr bool isDepthStencil = view == ResourceViews::TEXTURE_DEPTH_STENCIL;
	static constexpr bool isTexture = view == ResourceViews::TEXTURE_DIRECT_WRITE || view == ResourceViews::TEXTURE_SUPPORTS_SAMPLING ||
		view == ResourceViews::TEXTURE_RENDER_TARGET || isDepthStencil;
	static constexpr bool isStdTexture = isTexture && !isDepthStencil; // Textures created through DXWrapper::GenerateStandardTexture

	static constexpr bool isAccelStruct = view == ResourceViews::RT_ACCEL_STRUCTURE;

	// Only textures can be shared across passes under a different view (e.g. written as a UAV, then sampled);
	// everything else must be shared under the view it was created with
	static constexpr bool canChangeView = isTexture;

	// Mesh "dimensions" are the length of a vertex/index buffer in vertices/indices, not the volume of its bounds
	static constexpr uint32_t numDimensions = isTexture ? 2 : 1;

	// Access permissions
	using PermissionFlags = std::conditional_t<isTexture, GPU_RESRC_ACCESS_PERMISSIONS_TEXTURES, GPU_RESRC_ACCESS_PERMISSIONS_GENERIC>;
	using Permissions = std::conditional_t<isTexture, GPUResrcPermSetTextures, GPUResrcPermSetGeneric>;

	// The DXWrapper handle type behind the view (acceleration structures carry a BLAS + TLAS pair instead, see GPUResource)
	static constexpr D3D_OBJ_FMT handleFormat = isVBuffer ? D3D_VBUFFER :
		isIBuffer ? D3D_IBUFFER :
		isStructBuffer ? D3D_STRUCTBUFFER :
		isCBuffer ? D3D_CBUFFER :
		isAccelStruct ? D3D_ACCELSTRUCT_TLAS :
		D3D_TEXTURE;
};
