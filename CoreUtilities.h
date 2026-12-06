#pragma once

#include <stdint.h>
#include <DirectXMath.h>
#include "CPUMemory.h"

namespace CoreConstants
{
	static constexpr uint32_t maxNumPipelines = 16;
	static constexpr uint32_t maxNumFrames = 4; // Each Frame (render mode) owns one bindless descriptor heap + root signature, shared by all of its pipelines
	static constexpr uint32_t maxResourcesPerPipeline = 32;
	static constexpr uint32_t maxVBufferStride = 1024;
	static constexpr uint32_t eltSizeInBytes = 16; // Assumes all vertex elements are vec4 (smaller elements & per-vertex matrices are unsupported by DXRSandbox)
	static constexpr uint32_t maxEltsPerVertex = maxVBufferStride / eltSizeInBytes;
	static constexpr uint32_t maxNumGfxShaders = 32; // Random arbitrary number, could be anything
	static constexpr uint32_t maxNumRaytracingShaders = 32; // Random arbitrary number, could be anything
	static constexpr uint32_t maxNumComputeShaders = 32; // Random arbitrary number, could be anything
	static constexpr uint32_t numBackBuffers = 2;
	static constexpr uint32_t numFramesInFlight = numBackBuffers; // How many frames the CPU can record ahead of the GPU; CPU-written data (cbuffers, staging, descriptor heaps) is versioned this many times.

	// Tied to numBackBuffers so each frame version always draws to the same back-buffer, which lets every version's command list be baked once (see Frame::Bake)
	static constexpr uint32_t maxNumRootConstants = maxResourcesPerPipeline;
	static constexpr uint32_t maxNumRenderTargetsPerPipeline() // Additional render-targets beyond this can be bound as read/write textures
	{
		return 8; // Fixed by the D3D12_GRAPHICS_PIPELINE_STATE_DESC definition (see: https://docs.microsoft.com/en-us/windows/win32/api/d3d12/ns-d3d12-d3d12_graphics_pipeline_state_desc)
	}
};

namespace CoreUtils
{
	// Build settings for an acceleration structure. Given once per model (applies to that model's internal BLAS) and once for
	// the AS as a whole (applies to the TLAS over the instances); both map onto D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS
	struct ASBuildConfig
	{
		bool updatable = false; // ALLOW_UPDATE: lets the structure be refit in place later (cheaper than a rebuild when only positions/transforms move). Unimplemented atm
		bool minimal_footprint = false; // MINIMIZE_MEMORY: smaller result buffer, at some cost to build and/or trace speed

		// PREFER_FAST_TRACE builds a better tree (slower to build, faster to trace); PREFER_FAST_BUILD the reverse.
		// Static geometry wants FAST_TRACE; things rebuilt every frame usually want FAST_BUILD
		enum class AS_PERF_PRIORITY
		{
			FAST_TRACE,
			FAST_BUILD
		};

		AS_PERF_PRIORITY perfPriority = AS_PERF_PRIORITY::FAST_TRACE;
	};

	// Traditional SRT transform (uniform scale, then rotation, then translation)
	// Converted to the row-major 3x4 object->world matrix D3D12 instances carry, inside DXWrapper
	struct Transform
	{
		float scale = 1.0f;
		DirectX::XMFLOAT3 translation = { 0.0f, 0.0f, 0.0f };
		DirectX::XMFLOAT4 rotation = { 0.0f, 0.0f, 0.0f, 1.0f }; // Quaternion (identity)
	};
}
