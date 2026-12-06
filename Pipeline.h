#pragma once

#include "DXWrapper.h"
#include "GPUResource.h"
#include "ResourceTraits.h"
#include "Shader.h"
#include "RasterSettings.h"
#include "Math.h"

// Pipelines contain a group of shaders, a group of resources, and a command list
// Don't think writing command-lists from outside code is elegant or sensible
// Better to have a bunch of interfaces that mutate the command-list behind the scenes
// Visibility over pipeline resources is a problem - I think a simple public const summary buffer
// (private but accessed through a getter) could be an effective way to specify resources for different arguments without
// exposing their API handles to external code

enum class PIPELINE_OBJ_TYPES
{
	SHADER,
	RESRC
};

template<PIPELINE_OBJ_TYPES type>
struct PipelineObjectHandle
{
	uint32_t index;
	using objFmtType = typename std::conditional<type == PIPELINE_OBJ_TYPES::SHADER, SHADER_TYPES, ResourceViews>::type;
	objFmtType objFmt;
	uint64_t srcPipelineID;

	PipelineObjectHandle() {};
	PipelineObjectHandle(uint32_t _index, objFmtType _fmt, uint64_t _srcPipelineID)
	{
		index = _index;
		objFmt = _fmt;
		srcPipelineID = _srcPipelineID;
	}

	PIPELINE_OBJ_TYPES objType = type;
};

enum PIPELINE_DEPENDENCY_TYPES
{
	COPY_TO_WRITE, // Implies transition from COPY_DEST to UAV
	COPY_TO_READ, // Implies transition from COPY_DEST to SRV
	RASTER_TO_READ, // Implies transition from RTV to SRV (textures only)
	RASTER_TO_WRITE, // Implies transition from RTV to UAV (textures only)
	WRITE_TO_READ, // Implies transition from UAV to SRV (textures or buffers)
	READ_TO_WRITE // Implies transition from SRV to UAV (textures or buffers)
};

struct PipelineDependency
{
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> resrc;
	PIPELINE_DEPENDENCY_TYPES depType;
};

struct CopyEvent
{
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> src, dst;
	uint32_t copyWidth, copyHeight; // Height must be 1 for buffer resources
};

struct ClearEvent
{
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> resrc;
	float clearVal;
};

struct ExecEvent
{
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> shader;
	uint32_t pipelineID;
};

struct ComputeEvent : public ExecEvent
{
	uvec3 dispatchAxes;
};

struct GFX_Event : public ExecEvent
{
	uint32_t numNdces;
};

class Pipeline
{
public:
	// Pipelines are set-up piecemeal, so constructor intentionally does nothing except generating & saving an ID value to help organize API work
	Pipeline() {};
	void init(uint32_t frameID); // [frameID] selects the bindless descriptor heap + root signature this pipeline shares with the rest of its frame

	// Not sure how to implement this one, might be type issues with resources
	~Pipeline() {};

	// Get indices for all the resources bound to this pipeline
	// (only valid after ResolveBindings)
	const uint32_t GetBindingIndex(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> handle) const;

	// Resource registration
	// One entry point per direction: RegisterResource creates a resource in this pass, RegisterSharedResource reuses one from
	// another pass (under the same view, or a different view for textures). Shared textures get their barriers resolved per-pass
	// by the owning Frame (Frame::ResolvePassTransitions). Descriptors are created later, in ResolveBindings()
	////////////////////////////////////////////////////////////////////////////////////////////////////////////////

	template<ResourceViews view>
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterResource(typename GPUResource<view>::resrc_desc desc, typename ResourceTraits<view>::Permissions permissions)
	{
		if constexpr (view == ResourceViews::CBUFFER) return RegisterCBuffer(desc, permissions);
		else if constexpr (view == ResourceViews::STRUCTBUFFER_RW) return RegisterStructBuffer(desc, permissions);
		else if constexpr (view == ResourceViews::TEXTURE_DIRECT_WRITE) return RegisterTextureDirectWrite(desc, permissions);
		else if constexpr (view == ResourceViews::TEXTURE_SUPPORTS_SAMPLING) return RegisterTextureSampleable(desc, permissions);
		else if constexpr (view == ResourceViews::TEXTURE_RENDER_TARGET) return RegisterRenderTarget(desc, permissions);
		else if constexpr (view == ResourceViews::TEXTURE_DEPTH_STENCIL) return RegisterDepthStencil(desc, permissions);
		else if constexpr (view == ResourceViews::VBUFFER) return RegisterVBuffer(desc, permissions);
		else if constexpr (view == ResourceViews::IBUFFER) return RegisterIBuffer(desc, permissions);
		else
		{
			static_assert(view == ResourceViews::RT_SCENE_ACCEL_STRUCTURE, "Unhandled resource view");
			return RegisterAccelerationStructure(desc, permissions);
		}
	}

	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterSharedResource(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> handle, ResourceViews view)
	{
		switch (view)
		{
		case ResourceViews::CBUFFER:
			return RegisterCBuffer(handle);
		case ResourceViews::STRUCTBUFFER_RW:
			return RegisterStructBuffer(handle);
		case ResourceViews::TEXTURE_DIRECT_WRITE:
			return RegisterTextureDirectWrite(handle);
		case ResourceViews::TEXTURE_SUPPORTS_SAMPLING:
			return RegisterTextureSampleable(handle);
		case ResourceViews::TEXTURE_RENDER_TARGET:
			return RegisterRenderTarget(handle);
		case ResourceViews::VBUFFER:
			return RegisterVBuffer(handle);
		case ResourceViews::IBUFFER:
			return RegisterIBuffer(handle);
		case ResourceViews::TEXTURE_DEPTH_STENCIL:
			assert(false && "Depth stencils cannot currently be reused across passes/stages");
			return PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>();
		case ResourceViews::RT_SCENE_ACCEL_STRUCTURE:
			return RegisterAccelerationStructure(handle);
		default:
			assert(false && "Unsupported view (ResourceViews::NUM_VARIANTS is a counter, not a view)");
			return PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>();
		}
	}

	// Acceleration structures
	// An AS is registered like any other resource (RegisterResource<ResourceViews::RT_SCENE_ACCEL_STRUCTURE>), from an array of
	// instances of models (see AccelStructDesc/CoreUtils::ASInstanceDesc in ResourceDesc.h). Models refer to vertex/index buffers;
	// this turns vertex/index buffer handles from RegisterResource into a model, for filling in ASInstanceDesc::model.
	// Buffers can come from any pipeline. The overload without an ibuffer makes a non-indexed model (a plain triangle list)
	CoreUtils::ASModelDesc ResolveASModel(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> vbuffer, PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> ibuffer,
		bool opaque = true, CoreUtils::ASBuildConfig config = {}) const;
	CoreUtils::ASModelDesc ResolveASModel(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> vbuffer, bool opaque = true, CoreUtils::ASBuildConfig config = {}) const;

	// Write new contents into this pass's constant buffer (CPU-visible upload memory)
	void UpdateCBufferData(CPUMemory::ByteSpan bytes);

	// Enable static point/linear samplers
	void EnableStaticSamplers();

	// Generate the descriptor range for this pipeline - to be called after resource registration
	void ResolveBindings();

	// Pass state tracking (see Frame::ResolvePassTransitions)
	// List the textures this pass touches and the view it uses each one through. Buffers are left out on purpose: structured
	// buffers are only ever used as UAVs, so passes need a UAV barrier between them (Frame::Submit adds one) but never a transition.
	// Between frames, D3D12 decays buffers to COMMON after ExecuteCommandLists and implicitly promotes them on first use
	uint32_t CollectTextureAccesses(DXWrapper::PassAccess* out) const;

	// Transitions recorded at the start of the pass, and (last pass only) at its end to return resources to their home states
	void SetEntryTransitions(const DXWrapper::PassTransition* transitions, uint32_t count);
	void SetExitTransitions(const DXWrapper::PassTransition* transitions, uint32_t count);

	// Generate the input layout for this pipeline - required if a v-buffer is registered for this pipeline
	// (i.e. [RegisterVBuffer] has been called)
	void ResolveInputLayout();

	// Shader registration; expected to be invoked after resolving the descriptor layout for each pipeline
	// I believe I might be able to completely automate pipelines by registering shader dependencies here - the idea is that with fully ordered shaders + copy events I have everything I need
	// to generate commandlists (either just-in-time or on startup)
	// Very early into this work but see ShaderDependency, above
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> RegisterComputeShader(const char* dxilPath, uint16_t dispatchX, uint16_t dispatchY, uint16_t dispatchZ);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> RegisterGraphicsShader(const char* dxilPathVertex, const char* dxilPathPixel, const RasterSettings& gfxSettings);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> RegisterRaytracingShader(const char* dxilPathRTEffect, const wchar_t* raygenStageName, const wchar_t* closestHitStageName, const wchar_t* missStageName, uint32_t maxShaderAttributeByteSize, uint32_t maxRayPayloadByteSize, uint32_t recursionDepth);

	// Access a registered shader through its handle
	static Shader<SHADER_TYPES::COMPUTE>* DecodeComputeShaderHandle(PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> handle);
	static Shader<SHADER_TYPES::GRAPHICS>* DecodeGfxShaderHandle(PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> handle);
	static Shader<SHADER_TYPES::RAYTRACING>* DecodeRaytracingShaderHandle(PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> handle);

	// GPU work submission
	void AppendClear(ClearEvent clear);
	void AppendCopy(CopyEvent cpy);
	void AppendComputeExec(PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> shader);
	void AppendGFX_Exec(PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> shader);

	// Record this pass into its frame's command list: entry transitions, then each event (with UAV barriers between
	// back-to-back dispatches), then exit transitions. The Frame owns the command list and re-records every pass each frame
	void RecordPass(DXWrapper::DataHandle<D3D_CMD_LIST> frameCmdList, uint32_t* rootConstants, uint32_t numConstants);

	uint32_t GetID() const { return id; }

private:
	// Per-view registration, behind RegisterResource / RegisterSharedResource
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterCBuffer(GPUResource<ResourceViews::CBUFFER>::resrc_desc desc, GPUResrcPermSetGeneric accessSettings);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterStructBuffer(GPUResource<ResourceViews::STRUCTBUFFER_RW>::resrc_desc desc, GPUResrcPermSetGeneric accessSettings);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterTextureDirectWrite(GPUResource<ResourceViews::TEXTURE_DIRECT_WRITE>::resrc_desc desc, GPUResrcPermSetTextures accessSettings);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterTextureSampleable(GPUResource<ResourceViews::TEXTURE_SUPPORTS_SAMPLING>::resrc_desc desc, GPUResrcPermSetTextures accessSettings);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterRenderTarget(GPUResource<ResourceViews::TEXTURE_RENDER_TARGET>::resrc_desc desc, GPUResrcPermSetTextures accessSettings);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterDepthStencil(GPUResource<ResourceViews::TEXTURE_DEPTH_STENCIL>::resrc_desc desc, GPUResrcPermSetTextures accessSettings);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterVBuffer(GPUResource<ResourceViews::VBUFFER>::resrc_desc desc, GPUResrcPermSetGeneric accessSettings);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterIBuffer(GPUResource<ResourceViews::IBUFFER>::resrc_desc desc, GPUResrcPermSetGeneric accessSettings);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterAccelerationStructure(GPUResource<ResourceViews::RT_SCENE_ACCEL_STRUCTURE>::resrc_desc desc, GPUResrcPermSetGeneric accessSettings);

	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterCBuffer(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedCBufferHandle);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterStructBuffer(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedStructBufferHandle);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterTextureSampleable(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedSampleableTextureHandle);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterTextureDirectWrite(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedDirectWriteTextureHandle);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterRenderTarget(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedRenderTargetHandle);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterVBuffer(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedVbufferHandle);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterIBuffer(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedIbufferHandle);
	PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> RegisterAccelerationStructure(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedASHandle);

	PipelineDependency* dependencies = nullptr;
	uint32_t numDependencies = 0;
	static constexpr uint32_t maxNumDependencies = CoreConstants::maxResourcesPerPipeline;

	// DXRSandbox shouldn't need dynamic samplers yet
	// (+ we'll be able to add more static samplers for a while before we get to that point)
	bool pointSamplerEnabled = false;
	bool linearSamplerEnabled = false;

	DXWrapper::DataHandle<D3D_ROOTSIG> rootSig;
	bool resolvedRootSig = false; // Set after resolving the root signature for the pipeline, asserted on shader registration

	// The actual ordered pipeline to fire off each frame
	struct PipelineEvent
	{
		enum PIPELINE_EVENT_TYPE
		{
			COPY,
			COMPUTE_EXEC,
			GRAPHICS_EXEC,
			CLEAR
		};

		PipelineEvent() : evtType(COMPUTE_EXEC)
		{
			memset(&cpy, 0, sizeof(CopyEvent));
			memset(&clear, 0, sizeof(ClearEvent));
			memset(&invocableCompute, 0, sizeof(ComputeEvent));
			memset(&invocableGFX, 0, sizeof(GFX_Event));
		}

		void AssignClear(ClearEvent evt)
		{
			evtType = CLEAR;
			clear = evt;
		}

		void AssignCopy(CopyEvent evt)
		{
			evtType = COPY;
			cpy = evt;
		}

		void AssignComputeExec(ComputeEvent _invocable)
		{
			evtType = COMPUTE_EXEC;
			invocableCompute = _invocable;
		}

		void AssignGraphicsExec(GFX_Event _invocable)
		{
			evtType = GRAPHICS_EXEC;
			invocableGFX = _invocable;
		}

		const PIPELINE_EVENT_TYPE GetEvtType()
		{
			return evtType;
		}

		void IssueToCmdList(DXWrapper::DataHandle<D3D_CMD_LIST> clientCmdList, DXWrapper::DataHandle<D3D_ROOTSIG> rootSig,
			uint32_t pipelineID, uint32_t* rootConstants, uint32_t numRootConstants); // Defined separately to reduce header leakages

	private:
		PIPELINE_EVENT_TYPE evtType;
		CopyEvent cpy;
		GFX_Event invocableGFX;
		ComputeEvent invocableCompute;
		ClearEvent clear;
	};
	static constexpr uint32_t maxPipelineDepth = 32;
	PipelineEvent events[maxPipelineDepth];
	uint32_t numEvents = 0;

	// Pipeline ID, generated at construction
	uint32_t id = 0;

	// The frame (render mode) this pipeline belongs to; pipelines in the same frame share one descriptor heap + root signature
	uint32_t frameID = 0;

	// Resolved by the owning Frame, re-recorded on every bake
	static constexpr uint32_t maxPassTransitions = CoreConstants::maxResourcesPerPipeline;
	DXWrapper::PassTransition entryTransitions[maxPassTransitions] = {};
	uint32_t numEntryTransitions = 0;
	DXWrapper::PassTransition exitTransitions[maxPassTransitions] = {};
	uint32_t numExitTransitions = 0;
};

