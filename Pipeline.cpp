#include "Pipeline.h"
#include "ResourceTraits.h"
#include "CPUMemory.h"
#include <algorithm>

// Pipeline counter to automate ID generation; saves users the work of creating & managing those numbers themselves
static uint32_t idGenerator = 0;

// A pass's view of a resource
struct ResourceView
{
	uint64_t resrcNdx = 0; // DXWrapper resource index
	ResourceViews view = ResourceViews::NUM_VARIANTS; // How this pass uses the resource
	ResourceViews createdAs = ResourceViews::NUM_VARIANTS; // The view the resource was created with (its home view)
	uint32_t permissionBits = 0; // The access permissions it was created with (GPU_RESRC_ACCESS_PERMISSIONS_*)
	uint32_t bindingIndex = 0xffffffff; // Slot in the frame's bindless heap, set by ResolveBindings()
};

template<D3D_OBJ_FMT fmt>
static DXWrapper::DataHandle<fmt> MakeHandle(uint64_t resrcNdx)
{
	DXWrapper::DataHandle<fmt> h;
	h.index = resrcNdx;
	return h;
}

struct PipelineObjectBundle
{
	// Bindable resources, as views
	// A pass doesn't own copies of its resources any more, just a View of each: which resource, how this pass uses it, and its
	// descriptor slot once bindings are resolved. Sharing a resource with another pass copies the View, never the resource.
	// Descriptor heaps can theoretically be filled by just one resource type (like 32 structbuffers), so size each list to maxResourcesPerPipeline
	ResourceView cbuffer;
	bool cbufferRegistered = false;

	ResourceView structbuffers[CoreConstants::maxResourcesPerPipeline];
	uint32_t numStructBuffers = 0;

	ResourceView texturesReadOnly[CoreConstants::maxResourcesPerPipeline];
	uint32_t numTexturesReadOnly = 0;

	ResourceView texturesRW[CoreConstants::maxResourcesPerPipeline];
	uint32_t numTexturesRW = 0;

private:
	DXWrapper::ResourceBindList::DYNAMICALLY_ORDERED_BINDINGS dynamicResourceBindingOrder[CoreConstants::maxResourcesPerPipeline];
public:
	void CopyBindingOrder(DXWrapper::ResourceBindList::DYNAMICALLY_ORDERED_BINDINGS* dest) { memcpy(dest, dynamicResourceBindingOrder, sizeof(dynamicResourceBindingOrder)); }
	void UpdateBindingOrder(DXWrapper::ResourceBindList::DYNAMICALLY_ORDERED_BINDINGS bindType)
	{
		dynamicResourceBindingOrder[numStructBuffers + numTexturesReadOnly + numTexturesRW] = bindType;
	}

	// At most one vbuffer & one ibuffer per-pipeline
	// Encourages geometry batching & grouping similar types of processing together, which should be good for performance
	// (and also simplifies my shader/pso setup code)
	GPUResource<ResourceViews::VBUFFER> vbuffer;
	GPUResource<ResourceViews::IBUFFER> ibuffer;
	DXWrapper::DataHandle<D3D_RASTER_INPUT_LAYOUT> ilayout;
	uint32_t numNdces = 0;
	bool vbufferRegistered = false;
	bool iBufferRegistered = false;
	bool resolvedIlayout = false;

	GPUResource<ResourceViews::RT_SCENE_ACCEL_STRUCTURE> pipelineAS;
	uint32_t asBindingIndex;
	bool asRegistered = false;

	ResourceView renderTargets[CoreConstants::maxNumRenderTargetsPerPipeline()];
	uint32_t numRenderTargets = 0;

	// Pass-local resources (not shareable): depth-stencil and vertex/index buffers carry per-pipeline
	// state (DSV/IA views, input layouts), so these stay as full GPUResources owned by the pass that registered them
	GPUResource<ResourceViews::TEXTURE_DEPTH_STENCIL> depthStencilTex;
	bool depthStencilTexRegistered = false;

	// Required because render-targets (& depth-stencils + vertex buffers + index buffers) are bound on the input-assembler, not the root-signature,
	// so there's no easy way to cache their descriptors while also generating them just-in-time (like we do in DXWrapper::ResolveDescriptors for generic resource descriptors)
	// No need to provide a public/surface interface creating these - we already have registry functions, we just need to hook those up generating the views behind
	// the scenes
	DXWrapper::DataHandle<D3D_DESCRIPTOR_HANDLE> renderTargetViews[CoreConstants::maxNumRenderTargetsPerPipeline()];
	DXWrapper::DataHandle<D3D_DESCRIPTOR_HANDLE> depthStencilView;
	DXWrapper::DataHandle<D3D_DESCRIPTOR_HANDLE> vbufferView;
	DXWrapper::DataHandle<D3D_DESCRIPTOR_HANDLE> ibufferView;

	// Work items to process in the pipeline
	Shader<SHADER_TYPES::COMPUTE> computeShaders[CoreConstants::maxNumComputeShaders];
	uvec3 csDispatchAxes[CoreConstants::maxNumComputeShaders];
	uint32_t numComputeShaders = 0;

	Shader<SHADER_TYPES::GRAPHICS> gfxShaders[CoreConstants::maxNumGfxShaders];
	DXWrapper::RasterBindlist rasterBindingGroups[CoreConstants::maxNumGfxShaders];
	uint32_t numGfxShaders = 0;

	Shader<SHADER_TYPES::RAYTRACING> raytracingShaders[CoreConstants::maxNumRaytracingShaders];
	uint32_t numRaytracingShaders = 0;
};

CPUMemory::ArrayAllocHandle<PipelineObjectBundle> pipelineData;

void Pipeline::init(uint32_t _frameID)
{
	id = idGenerator;
	idGenerator++;
	frameID = _frameID;

	// Allocate pipeline data just once, on setting up the first pipeline
	if (id == 0)
	{
		pipelineData = CPUMemory::AllocateArray<PipelineObjectBundle>(CoreConstants::maxNumPipelines);
	}

	PipelineObjectBundle& currentPipelineBundle = pipelineData[id];

	currentPipelineBundle.cbufferRegistered = false;
	currentPipelineBundle.numStructBuffers = 0;
	currentPipelineBundle.numTexturesReadOnly = 0;
	currentPipelineBundle.numTexturesRW = 0;
	currentPipelineBundle.numRenderTargets = 0;

	currentPipelineBundle.vbufferRegistered = false;
	currentPipelineBundle.iBufferRegistered = false;
	currentPipelineBundle.resolvedIlayout = false;

	currentPipelineBundle.asRegistered = false;
	currentPipelineBundle.depthStencilTexRegistered = false;

	numDependencies = 0;
	pointSamplerEnabled = false;
	linearSamplerEnabled = false;

	resolvedRootSig = false;

	// No per-pipeline command list; passes are recorded into their Frame's command list (see RecordPass)

	currentPipelineBundle.numComputeShaders = 0;
	currentPipelineBundle.numGfxShaders = 0;
	currentPipelineBundle.numRaytracingShaders = 0;

	numEvents = 0;
	numEntryTransitions = 0;
	numExitTransitions = 0;
}

// Find the view a resource handle refers to, in the pass that issued the handle
static ResourceView& LookupView(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> handle)
{
	PipelineObjectBundle& bundle = pipelineData[handle.srcPipelineID];
	switch (handle.objFmt)
	{
	case ResourceViews::CBUFFER:
		assert(bundle.cbufferRegistered);
		return bundle.cbuffer;
	case ResourceViews::STRUCTBUFFER_RW:
		assert(handle.index < bundle.numStructBuffers);
		return bundle.structbuffers[handle.index];
	case ResourceViews::TEXTURE_DIRECT_WRITE:
		assert(handle.index < bundle.numTexturesRW);
		return bundle.texturesRW[handle.index];
	case ResourceViews::TEXTURE_SUPPORTS_SAMPLING:
		assert(handle.index < bundle.numTexturesReadOnly);
		return bundle.texturesReadOnly[handle.index];
	case ResourceViews::TEXTURE_RENDER_TARGET:
		assert(handle.index < bundle.numRenderTargets);
		return bundle.renderTargets[handle.index];
	default:
		assert(false && "Only cbuffers, structbuffers and color textures are tracked as views");
		return bundle.cbuffer;
	}
}

static bool IsTextureView(ResourceViews view)
{
	return view == ResourceViews::TEXTURE_DIRECT_WRITE || view == ResourceViews::TEXTURE_SUPPORTS_SAMPLING ||
		view == ResourceViews::TEXTURE_RENDER_TARGET || view == ResourceViews::TEXTURE_DEPTH_STENCIL;
}

// Whether a texture created with [permissionBits] may be used through [view]
static bool ViewAllowedByPermissions(ResourceViews view, uint32_t permissionBits)
{
	switch (view)
	{
	case ResourceViews::TEXTURE_DIRECT_WRITE:
		return (permissionBits & TEXTURE_ACCESS_DIRECT_WRITES) != 0;
	case ResourceViews::TEXTURE_SUPPORTS_SAMPLING:
		return (permissionBits & TEXTURE_ACCESS_DIRECT_READS) != 0;
	case ResourceViews::TEXTURE_RENDER_TARGET:
		return (permissionBits & TEXTURE_ACCESS_AS_RENDER_TARGET) != 0;
	case ResourceViews::TEXTURE_DEPTH_STENCIL:
		return (permissionBits & TEXTURE_ACCESS_AS_DEPTH_STENCIL) != 0;
	default:
		return true;
	}
}

// Create a resource through GPUResource (which picks the right DXWrapper::Generate* call) and keep only a view of it
template<ResourceViews view>
static ResourceView CreateResourceView(typename GPUResource<view>::resrc_desc desc, typename ResourceTraits<view>::Permissions permissions, uint32_t pipelineID)
{
	GPUResource<view> resource;
	resource.InitFromScratch(desc, permissions, pipelineID);

	ResourceView v;
	v.resrcNdx = resource.GetResrcHandle().index;
	v.view = view;
	v.createdAs = view;
	v.permissionBits = permissions.GetBitSet();
	v.bindingIndex = 0xffffffff;
	return v;
}

// Reuse another pass's resource in [pipelineID] through [dstView]. Only textures may change view, and only to views their
// permissions allow. Barriers are resolved later, per pass (Frame::ResolvePassTransitions)
static ResourceView ShareResourceView(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> srcHandle, ResourceViews dstView, uint32_t pipelineID)
{
	const ResourceView src = LookupView(srcHandle);

	if (!IsTextureView(src.createdAs))
	{
		assert(dstView == src.view && "Only textures can be shared under a different view");
	}
	else
	{
		assert(ViewAllowedByPermissions(dstView, src.permissionBits) && "Texture shared under a view its permissions don't allow");
	}

	if (dstView != src.view)
	{
		DXWrapper::PrepareSharedView(dstView, MakeHandle<D3D_TEXTURE>(src.resrcNdx), static_cast<uint8_t>(pipelineID)); // RTV/DSV creation, if needed
	}

	ResourceView v = src;
	v.view = dstView;
	v.bindingIndex = 0xffffffff;
	return v;
}

const uint32_t Pipeline::GetBindingIndex(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> handle) const
{
	assert(resolvedRootSig); // Resource bindings can't be retrived before they've been generated & resolved (see ResolveBindings())

	switch (handle.objFmt)
	{
	case ResourceViews::CBUFFER:
	case ResourceViews::STRUCTBUFFER_RW:
	case ResourceViews::TEXTURE_DIRECT_WRITE:
	case ResourceViews::TEXTURE_SUPPORTS_SAMPLING:
		return LookupView(handle).bindingIndex;
	case ResourceViews::RT_SCENE_ACCEL_STRUCTURE:
		assert(pipelineData[id].asRegistered);
		return pipelineData[id].asBindingIndex;
	default:
		// Other resources (vbuffer, ibuffer, RTV, DSV) are strictly bound through the input assembler/output merger;
		// it's possible to justify an interpretation of "binding indices" for them, but it wouldn't mean the same thing
		// as the concept does for bindless textures & buffers
		return 0xffffffff; // Placeholder/error code
	}
}

void Pipeline::UpdateCBufferData(CPUMemory::ByteSpan bytes)
{
	PipelineObjectBundle& currBundle = pipelineData[id];
	assert(currBundle.cbufferRegistered);
	DXWrapper::UpdateResrcData(MakeHandle<D3D_CBUFFER>(currBundle.cbuffer.resrcNdx), bytes);
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterCBuffer(GPUResource<ResourceViews::CBUFFER>::resrc_desc desc, GPUResrcPermSetGeneric accessSettings)
{
	PipelineObjectBundle& currBundle = pipelineData[id];
	assert(!currBundle.cbufferRegistered);

	currBundle.cbuffer = CreateResourceView<ResourceViews::CBUFFER>(desc, accessSettings, id);
	currBundle.cbufferRegistered = true;
	return PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(0, ResourceViews::CBUFFER, id);
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterStructBuffer(GPUResource<ResourceViews::STRUCTBUFFER_RW>::resrc_desc desc, GPUResrcPermSetGeneric accessSettings)
{
	PipelineObjectBundle& currBundle = pipelineData[id];

	currBundle.structbuffers[currBundle.numStructBuffers] = CreateResourceView<ResourceViews::STRUCTBUFFER_RW>(desc, accessSettings, id);
	auto handle = PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(currBundle.numStructBuffers, ResourceViews::STRUCTBUFFER_RW, id);
	currBundle.UpdateBindingOrder(DXWrapper::ResourceBindList::DYNAMICALLY_ORDERED_BINDINGS::STRUCTBUFFER);
	currBundle.numStructBuffers++;

	return handle;
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterTextureDirectWrite(GPUResource<ResourceViews::TEXTURE_DIRECT_WRITE>::resrc_desc desc, GPUResrcPermSetTextures accessSettings)
{
	PipelineObjectBundle& currBundle = pipelineData[id];

	currBundle.texturesRW[currBundle.numTexturesRW] = CreateResourceView<ResourceViews::TEXTURE_DIRECT_WRITE>(desc, accessSettings, id);
	auto handle = PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(currBundle.numTexturesRW, ResourceViews::TEXTURE_DIRECT_WRITE, id);
	currBundle.UpdateBindingOrder(DXWrapper::ResourceBindList::DYNAMICALLY_ORDERED_BINDINGS::TEXTURE_RW);
	currBundle.numTexturesRW++;

	return handle;
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterTextureSampleable(GPUResource<ResourceViews::TEXTURE_SUPPORTS_SAMPLING>::resrc_desc desc, GPUResrcPermSetTextures accessSettings)
{
	PipelineObjectBundle& currBundle = pipelineData[id];

	currBundle.texturesReadOnly[currBundle.numTexturesReadOnly] = CreateResourceView<ResourceViews::TEXTURE_SUPPORTS_SAMPLING>(desc, accessSettings, id);
	auto handle = PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(currBundle.numTexturesReadOnly, ResourceViews::TEXTURE_SUPPORTS_SAMPLING, id);
	currBundle.UpdateBindingOrder(DXWrapper::ResourceBindList::DYNAMICALLY_ORDERED_BINDINGS::TEXTURE_SAMPLED);
	currBundle.numTexturesReadOnly++;

	return handle;
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterRenderTarget(GPUResource<ResourceViews::TEXTURE_RENDER_TARGET>::resrc_desc desc, GPUResrcPermSetTextures accessSettings)
{
	PipelineObjectBundle& currBundle = pipelineData[id];
	assert(currBundle.numRenderTargets < CoreConstants::maxNumRenderTargetsPerPipeline());

	currBundle.renderTargets[currBundle.numRenderTargets] = CreateResourceView<ResourceViews::TEXTURE_RENDER_TARGET>(desc, accessSettings, id);
	auto handle = PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(currBundle.numRenderTargets, ResourceViews::TEXTURE_RENDER_TARGET, id);
	currBundle.numRenderTargets++;

	return handle;
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterDepthStencil(GPUResource<ResourceViews::TEXTURE_DEPTH_STENCIL>::resrc_desc desc, GPUResrcPermSetTextures accessSettings)
{
	PipelineObjectBundle& currBundle = pipelineData[id];
	assert(!currBundle.depthStencilTexRegistered); // Only one depth-stencil supported per-pipeline

	currBundle.depthStencilTex = GPUResource<ResourceViews::TEXTURE_DEPTH_STENCIL>();
	currBundle.depthStencilTex.InitFromScratch(desc, accessSettings, id);
	currBundle.depthStencilTexRegistered = true;

	return PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(0, ResourceViews::TEXTURE_DEPTH_STENCIL, id);
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterVBuffer(GPUResource<ResourceViews::VBUFFER>::resrc_desc desc, GPUResrcPermSetGeneric accessSettings)
{
	PipelineObjectBundle& currBundle = pipelineData[id];

	// Multiple v/ibuffers are unsupported!
	assert(!currBundle.vbufferRegistered);

	currBundle.vbuffer = GPUResource<ResourceViews::VBUFFER>();
	currBundle.vbuffer.InitFromScratch(desc, accessSettings, id);
	currBundle.vbufferRegistered = true;

	currBundle.ilayout = DXWrapper::ResolveInputLayout(desc.eltFmts, desc.eltSemantics, desc.numEltsPerVert);
	currBundle.resolvedIlayout = true;

	return PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(0, ResourceViews::VBUFFER, id);
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterIBuffer(GPUResource<ResourceViews::IBUFFER>::resrc_desc desc, GPUResrcPermSetGeneric accessSettings)
{
	PipelineObjectBundle& currBundle = pipelineData[id];

	// Multiple v/ibuffers are unsupported!
	assert(!currBundle.iBufferRegistered);

	currBundle.ibuffer = GPUResource<ResourceViews::IBUFFER>();
	currBundle.ibuffer.InitFromScratch(desc, accessSettings, id);
	currBundle.numNdces = desc.dimensions[0];
	currBundle.iBufferRegistered = true;

	return PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(0, ResourceViews::IBUFFER, id);
}

CoreUtils::ASModelDesc Pipeline::ResolveASModel(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> vbuffer, PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> ibuffer,
	bool opaque, CoreUtils::ASBuildConfig config) const
{
	assert(ibuffer.objFmt == ResourceViews::IBUFFER);
	const PipelineObjectBundle& ibufferOwner = pipelineData[static_cast<uint32_t>(ibuffer.srcPipelineID)];
	assert(ibufferOwner.iBufferRegistered);

	CoreUtils::ASModelDesc model = ResolveASModel(vbuffer, opaque, config);
	model.iBuffer = ibufferOwner.ibuffer.GetResrcHandle();
	model.indexed = true;
	return model;
}

CoreUtils::ASModelDesc Pipeline::ResolveASModel(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> vbuffer, bool opaque, CoreUtils::ASBuildConfig config) const
{
	assert(vbuffer.objFmt == ResourceViews::VBUFFER);
	const PipelineObjectBundle& vbufferOwner = pipelineData[static_cast<uint32_t>(vbuffer.srcPipelineID)];
	assert(vbufferOwner.vbufferRegistered);

	CoreUtils::ASModelDesc model = {};
	model.vBuffer = vbufferOwner.vbuffer.GetResrcHandle();
	model.indexed = false;
	model.opaque = opaque;
	model.config = config;
	return model;
}

// The AS's instances only need to stay alive until this returns; their data is copied into the AS's instance buffer
PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterAccelerationStructure(GPUResource<ResourceViews::RT_SCENE_ACCEL_STRUCTURE>::resrc_desc desc, GPUResrcPermSetGeneric accessSettings)
{
	PipelineObjectBundle& currBundle = pipelineData[id];
	assert(!currBundle.asRegistered && "One acceleration structure per pipeline (it can instance any number of models)");

	currBundle.pipelineAS = GPUResource<ResourceViews::RT_SCENE_ACCEL_STRUCTURE>();
	currBundle.pipelineAS.InitFromScratch(desc, accessSettings, id);
	currBundle.asRegistered = true;

	return PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(0, ResourceViews::RT_SCENE_ACCEL_STRUCTURE, id);
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterCBuffer(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedCBufferHandle)
{
	PipelineObjectBundle& currBundle = pipelineData[id];
	assert(!currBundle.cbufferRegistered);

	currBundle.cbuffer = ShareResourceView(sharedCBufferHandle, ResourceViews::CBUFFER, id);
	currBundle.cbufferRegistered = true;
	return PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(0, ResourceViews::CBUFFER, id);
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterStructBuffer(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedStructBufferHandle)
{
	PipelineObjectBundle& currBundle = pipelineData[id];

	currBundle.structbuffers[currBundle.numStructBuffers] = ShareResourceView(sharedStructBufferHandle, ResourceViews::STRUCTBUFFER_RW, id);
	auto handle = PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(currBundle.numStructBuffers, ResourceViews::STRUCTBUFFER_RW, id);
	currBundle.UpdateBindingOrder(DXWrapper::ResourceBindList::DYNAMICALLY_ORDERED_BINDINGS::STRUCTBUFFER);
	currBundle.numStructBuffers++;

	return handle;
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterTextureSampleable(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedSampleableTextureHandle)
{
	PipelineObjectBundle& currBundle = pipelineData[id];

	currBundle.texturesReadOnly[currBundle.numTexturesReadOnly] = ShareResourceView(sharedSampleableTextureHandle, ResourceViews::TEXTURE_SUPPORTS_SAMPLING, id);
	auto handle = PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(currBundle.numTexturesReadOnly, ResourceViews::TEXTURE_SUPPORTS_SAMPLING, id);
	currBundle.UpdateBindingOrder(DXWrapper::ResourceBindList::DYNAMICALLY_ORDERED_BINDINGS::TEXTURE_SAMPLED);
	currBundle.numTexturesReadOnly++;

	return handle;
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterTextureDirectWrite(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedDirectWriteTextureHandle)
{
	PipelineObjectBundle& currBundle = pipelineData[id];

	currBundle.texturesRW[currBundle.numTexturesRW] = ShareResourceView(sharedDirectWriteTextureHandle, ResourceViews::TEXTURE_DIRECT_WRITE, id);
	auto handle = PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(currBundle.numTexturesRW, ResourceViews::TEXTURE_DIRECT_WRITE, id);
	currBundle.UpdateBindingOrder(DXWrapper::ResourceBindList::DYNAMICALLY_ORDERED_BINDINGS::TEXTURE_RW);
	currBundle.numTexturesRW++;

	return handle;
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterRenderTarget(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedRenderTargetHandle)
{
	PipelineObjectBundle& currBundle = pipelineData[id];
	assert(currBundle.numRenderTargets < CoreConstants::maxNumRenderTargetsPerPipeline());

	currBundle.renderTargets[currBundle.numRenderTargets] = ShareResourceView(sharedRenderTargetHandle, ResourceViews::TEXTURE_RENDER_TARGET, id);
	auto handle = PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(currBundle.numRenderTargets, ResourceViews::TEXTURE_RENDER_TARGET, id);
	currBundle.numRenderTargets++;

	return handle;
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterVBuffer(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedVbufferHandle)
{
	// This used to copy the GPUResource, but the destination pass never got the input-assembler view or input layout it needs
	assert(false && "Sharing vertex buffers across passes is unsupported; their input-assembler views and layouts are per-pass");
	return {};
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterIBuffer(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedIbufferHandle)
{
	assert(false && "Sharing index buffers across passes is unsupported; their input-assembler views and index counts are per-pass");
	return {};
}

// Acceleration structures share freely: nothing about them is per-pass (no views besides the SRV each pass makes in ResolveBindings,
// and no state transitions), so the destination pass just binds the same TLAS
PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> Pipeline::RegisterAccelerationStructure(PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC> sharedASHandle)
{
	assert(sharedASHandle.objFmt == ResourceViews::RT_SCENE_ACCEL_STRUCTURE);
	const PipelineObjectBundle& srcBundle = pipelineData[static_cast<uint32_t>(sharedASHandle.srcPipelineID)];
	assert(srcBundle.asRegistered);

	PipelineObjectBundle& currBundle = pipelineData[id];
	assert(!currBundle.asRegistered && "One acceleration structure per pipeline (it can instance any number of models)");
	currBundle.pipelineAS = srcBundle.pipelineAS;
	currBundle.asRegistered = true;

	return PipelineObjectHandle<PIPELINE_OBJ_TYPES::RESRC>(0, ResourceViews::RT_SCENE_ACCEL_STRUCTURE, id);
}

void Pipeline::EnableStaticSamplers()
{
	pointSamplerEnabled = true;
	linearSamplerEnabled = true;
}

void Pipeline::ResolveBindings()
{
	PipelineObjectBundle& currBundle = pipelineData[id];

	DXWrapper::ResourceBindList bindList = {};
	bindList.cbufferEnabled = currBundle.cbufferRegistered;
	if (currBundle.cbufferRegistered)
	{
		bindList.cbuffer = MakeHandle<D3D_CBUFFER>(currBundle.cbuffer.resrcNdx);
	}

	// Structured buffers
	for (uint32_t i = 0; i < currBundle.numStructBuffers; i++) bindList.structbuffers[i] = MakeHandle<D3D_STRUCTBUFFER>(currBundle.structbuffers[i].resrcNdx);
	bindList.numStructbuffers = currBundle.numStructBuffers;

	// Read-only textures
	for (uint32_t i = 0; i < currBundle.numTexturesReadOnly; i++) bindList.readOnlyTextures[i] = MakeHandle<D3D_TEXTURE>(currBundle.texturesReadOnly[i].resrcNdx);
	bindList.numReadOnlyTextures = currBundle.numTexturesReadOnly;

	// Read/write textures
	for (uint32_t i = 0; i < currBundle.numTexturesRW; i++) bindList.rwTextures[i] = MakeHandle<D3D_TEXTURE>(currBundle.texturesRW[i].resrcNdx);
	bindList.numRWTextures = currBundle.numTexturesRW;

	// Make sure to specify structbuffer & texture binding order
	currBundle.CopyBindingOrder(bindList.dynamicResourceBindingOrder);

	// Acceleration structures
	bindList.topLevelAS = currBundle.pipelineAS.GetResrcHandle(); // Only the TLAS is bound; its instances point the GPU at their BLASes
	bindList.tlasEnabled = currBundle.asRegistered;

	// Samplers
	bindList.staticSamplersEnabled[0] = pointSamplerEnabled;
	bindList.staticSamplersEnabled[1] = linearSamplerEnabled;

	// Generate (or reuse) descriptors in the frame's bindless heap, pick up the frame's root signature
	DXWrapper::BindingMetadata metadata = DXWrapper::ResolveDescriptors(bindList, frameID);

	// ResolveDescriptors records descriptors in a fixed order (cbuffer, then the dynamic resources in registration order, then the TLAS),
	// so the slots map straight back onto our views. This used to match on resource index, which breaks if a pass binds one resource twice
	uint32_t m = 0;
	if (bindList.cbufferEnabled)
	{
		currBundle.cbuffer.bindingIndex = metadata.descriptorIndices[m++];
	}

	uint32_t structCounter = 0, readOnlyCounter = 0, rwCounter = 0;
	const uint32_t numDynamic = currBundle.numStructBuffers + currBundle.numTexturesReadOnly + currBundle.numTexturesRW;
	for (uint32_t i = 0; i < numDynamic; i++)
	{
		switch (bindList.dynamicResourceBindingOrder[i])
		{
		case DXWrapper::ResourceBindList::DYNAMICALLY_ORDERED_BINDINGS::STRUCTBUFFER:
			currBundle.structbuffers[structCounter++].bindingIndex = metadata.descriptorIndices[m++];
			break;
		case DXWrapper::ResourceBindList::DYNAMICALLY_ORDERED_BINDINGS::TEXTURE_SAMPLED:
			currBundle.texturesReadOnly[readOnlyCounter++].bindingIndex = metadata.descriptorIndices[m++];
			break;
		case DXWrapper::ResourceBindList::DYNAMICALLY_ORDERED_BINDINGS::TEXTURE_RW:
			currBundle.texturesRW[rwCounter++].bindingIndex = metadata.descriptorIndices[m++];
			break;
		}
	}

	if (bindList.tlasEnabled)
	{
		currBundle.asBindingIndex = metadata.descriptorIndices[m++];
	}

	assert(m == metadata.numResources);

	rootSig = metadata.rootsig;
	resolvedRootSig = true;
}

uint32_t Pipeline::CollectTextureAccesses(DXWrapper::PassAccess* out) const
{
	PipelineObjectBundle& currBundle = pipelineData[id];
	uint32_t count = 0;

	for (uint32_t i = 0; i < currBundle.numTexturesRW; i++)
	{
		out[count++] = { currBundle.texturesRW[i].resrcNdx, currBundle.texturesRW[i].view };
	}

	for (uint32_t i = 0; i < currBundle.numTexturesReadOnly; i++)
	{
		out[count++] = { currBundle.texturesReadOnly[i].resrcNdx, currBundle.texturesReadOnly[i].view };
	}

	for (uint32_t i = 0; i < currBundle.numRenderTargets; i++)
	{
		out[count++] = { currBundle.renderTargets[i].resrcNdx, currBundle.renderTargets[i].view };
	}

	if (currBundle.depthStencilTexRegistered)
	{
		out[count++] = { currBundle.depthStencilTex.GetResrcHandle().index, ResourceViews::TEXTURE_DEPTH_STENCIL };
	}

	assert(count <= CoreConstants::maxResourcesPerPipeline);
	return count;
}

void Pipeline::SetEntryTransitions(const DXWrapper::PassTransition* transitions, uint32_t count)
{
	assert(count <= maxPassTransitions);
	memcpy(entryTransitions, transitions, count * sizeof(DXWrapper::PassTransition));
	numEntryTransitions = count;
}

void Pipeline::SetExitTransitions(const DXWrapper::PassTransition* transitions, uint32_t count)
{
	assert(count <= maxPassTransitions);
	memcpy(exitTransitions, transitions, count * sizeof(DXWrapper::PassTransition));
	numExitTransitions = count;
}

void Pipeline::ResolveInputLayout()
{
	PipelineObjectBundle& currBundle = pipelineData[id];
	assert(currBundle.vbufferRegistered);

	VBufferDesc desc = currBundle.vbuffer.GetDesc();
	currBundle.ilayout = DXWrapper::ResolveInputLayout(desc.eltFmts, desc.eltSemantics, desc.numEltsPerVert);
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> Pipeline::RegisterComputeShader(const char* dxilPath, uint16_t dispatchX, uint16_t dispatchY, uint16_t dispatchZ)
{
	// Can't meaningfully generate shaders/PSOs without an existing root-signature
	PipelineObjectBundle& currBundle = pipelineData[id];
	assert(resolvedRootSig);

	Shader<SHADER_TYPES::COMPUTE>::shader_desc desc;
	desc.precompiledSrcFilenames[0] = dxilPath;
	desc.descriptors = rootSig;

	currBundle.csDispatchAxes[currBundle.numComputeShaders].x = dispatchX;
	currBundle.csDispatchAxes[currBundle.numComputeShaders].y = dispatchY;
	currBundle.csDispatchAxes[currBundle.numComputeShaders].z = dispatchZ;
	currBundle.computeShaders[currBundle.numComputeShaders] = Shader<SHADER_TYPES::COMPUTE>(desc, id);

	auto handle = PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER>(currBundle.numComputeShaders, SHADER_TYPES::COMPUTE, id);
	currBundle.numComputeShaders++;
	return handle;
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> Pipeline::RegisterGraphicsShader(const char* dxilPathVertex, const char* dxilPathPixel, const RasterSettings& gfxSettings)
{
	// Can't meaningfully generate shaders/PSOs without an existing root-signature
	PipelineObjectBundle& currBundle = pipelineData[id];
	assert(resolvedRootSig);

	// If we have an index buffer registered, require a vertex buffer
	if (currBundle.iBufferRegistered)
	{
		assert(currBundle.vbufferRegistered);
	}

	// If we have a vertex buffer registered, require an input layout
	if (currBundle.vbufferRegistered)
	{
		assert(currBundle.resolvedIlayout);
	}

	// Check for a registered depth/stencil buffer when depth-testing or stencilling are enabled
	if (gfxSettings.depth.enabled || gfxSettings.stencil.enabled)
	{
		assert(currBundle.depthStencilTexRegistered); // Register a depth/stencil buffer (through RegisterDepthStencilBuffer) before registering a GFX shader with depth-testing/stencilling
	}
	else
	{
		// Not having an explicit render-target is now supported - we use the swapchain in that case
		//assert(numRenderTargets > 0);
	}

	// Populate most shader settings
	Shader<SHADER_TYPES::GRAPHICS>::shader_desc desc;
	desc.precompiledSrcFilenames[0] = dxilPathVertex;
	desc.precompiledSrcFilenames[1] = dxilPathPixel;
	desc.gfxSettings = gfxSettings;
	desc.ilayout = currBundle.ilayout;
	desc.descriptors = rootSig;

	// Resolve output-merger/raster bindings
	uint32_t supportedRenderTargets = std::min(currBundle.numRenderTargets, CoreConstants::maxNumRenderTargetsPerPipeline());
	DXWrapper::DataHandle<D3D_TEXTURE> pipelineRenderTargets[CoreConstants::maxNumRenderTargetsPerPipeline()];
	for (uint32_t i = 0; i < supportedRenderTargets; i++)
	{
		pipelineRenderTargets[i] = MakeHandle<D3D_TEXTURE>(currBundle.renderTargets[i].resrcNdx);
	}
	desc.rasterBindings.numRenderTargets = currBundle.numRenderTargets;
	desc.rasterBindings.renderTargets = pipelineRenderTargets;
	desc.rasterBindings.depthStencilTexture = currBundle.depthStencilTex.GetResrcHandle();

	// Store bindings for access when the current shader is being invoked/drawn
	currBundle.rasterBindingGroups[currBundle.numGfxShaders] = desc.rasterBindings; // Should rasterBindingGroups *really* be global?

	// Generate shader
	currBundle.gfxShaders[currBundle.numGfxShaders] = Shader<SHADER_TYPES::GRAPHICS>(desc, id);
	auto handle = PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER>(currBundle.numGfxShaders, SHADER_TYPES::GRAPHICS, id);
	currBundle.numGfxShaders++;
	return handle;
}

PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> Pipeline::RegisterRaytracingShader(const char* dxilPathRTEffect, const wchar_t* raygenStageName, const wchar_t* closestHitStageName, const wchar_t* missStageName, uint32_t maxShaderAttributeByteSize, uint32_t maxRayPayloadByteSize, uint32_t recursionDepth)
{
	// Can't meaningfully generate shaders/PSOs without an existing root-signature
	PipelineObjectBundle& currBundle = pipelineData[id];
	assert(resolvedRootSig);

	Shader<SHADER_TYPES::RAYTRACING>::shader_desc desc;
	desc.precompiledSrcFilenames[0] = dxilPathRTEffect;
	desc.raygenStageName = raygenStageName;
	desc.closestHitStageName = closestHitStageName;
	desc.missStageName = missStageName;
	desc.maxShaderAttributeByteSize = maxShaderAttributeByteSize;
	desc.maxRayPayloadByteSize = maxRayPayloadByteSize;
	desc.recursionDepth = recursionDepth;

	currBundle.raytracingShaders[currBundle.numRaytracingShaders] = Shader<SHADER_TYPES::RAYTRACING>(desc, id);
	auto handle = PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER>(currBundle.numRaytracingShaders, SHADER_TYPES::RAYTRACING, id);
	currBundle.numRaytracingShaders++;
	return handle;
}

Shader<SHADER_TYPES::COMPUTE>* Pipeline::DecodeComputeShaderHandle(PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> handle)
{
	assert(handle.objFmt == SHADER_TYPES::COMPUTE);
	return &pipelineData[handle.srcPipelineID].computeShaders[handle.index];
}

Shader<SHADER_TYPES::GRAPHICS>* Pipeline::DecodeGfxShaderHandle(PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> handle)
{
	PipelineObjectBundle& currBundle = pipelineData[handle.srcPipelineID];
	assert(handle.objFmt == SHADER_TYPES::GRAPHICS);
	assert(currBundle.gfxShaders[handle.index].type == SHADER_TYPES::GRAPHICS);
	return &currBundle.gfxShaders[handle.index];
}

Shader<SHADER_TYPES::RAYTRACING>* Pipeline::DecodeRaytracingShaderHandle(PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> handle)
{
	assert(handle.objFmt == SHADER_TYPES::RAYTRACING);
	return &pipelineData[handle.srcPipelineID].raytracingShaders[handle.index];
}

void Pipeline::AppendClear(ClearEvent clear)
{
	events[numEvents].AssignClear(clear);
	numEvents++;
}

void Pipeline::AppendCopy(CopyEvent cpy)
{
	events[numEvents].AssignCopy(cpy);
	numEvents++;
}

void Pipeline::AppendComputeExec(PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> shader)
{
	events[numEvents].AssignComputeExec({ shader, id, pipelineData[id].csDispatchAxes[shader.index] });
	numEvents++;
}

void Pipeline::AppendGFX_Exec(PipelineObjectHandle<PIPELINE_OBJ_TYPES::SHADER> shader)
{
	events[numEvents].AssignGraphicsExec({ shader, id, pipelineData[id].numNdces });
	numEvents++;
}

bool computeSigBound = false;
bool gfxSigBound = false;
bool rtSigBound = false;

void Pipeline::PipelineEvent::IssueToCmdList(DXWrapper::DataHandle<D3D_CMD_LIST> clientCmdList, DXWrapper::DataHandle<D3D_ROOTSIG> rootSig, uint32_t pipelineID, uint32_t* rootConstants, uint32_t numRootConstants)
{
	if (evtType == COPY)
	{
		// Insert copy through DXWrapper
	}
	else if (evtType == CLEAR)
	{
		// Insert clear through DXWrapper
	}
	else if (evtType == COMPUTE_EXEC)
	{
		// Root-sig binding, then emit draw/dispatch
		if (!computeSigBound)
		{
			DXWrapper::BindComputeResources(clientCmdList, rootSig, rootConstants, numRootConstants); // Sets compute root signature, binds compute descriptor tables
			computeSigBound = true;
		}

		auto shader_ptr = Pipeline::DecodeComputeShaderHandle(invocableCompute.shader);
		DXWrapper::SubmitComputeExec(clientCmdList, invocableCompute.dispatchAxes.x, invocableCompute.dispatchAxes.y, invocableCompute.dispatchAxes.z, shader_ptr->pso);
	}
	else if (evtType == GRAPHICS_EXEC)
	{
		if (!gfxSigBound)
		{
			DXWrapper::BindGFX_Resources(clientCmdList, rootSig, pipelineID, rootConstants, numRootConstants); // Sets compute root signature, binds compute descriptor tables
			gfxSigBound = true;
		}

		auto shader_ptr = Pipeline::DecodeGfxShaderHandle(invocableGFX.shader);
		DXWrapper::SubmitGraphicsExec(clientCmdList, invocableGFX.numNdces, shader_ptr->pso);
	}

	// Raytracing support tba...
}

void Pipeline::RecordPass(DXWrapper::DataHandle<D3D_CMD_LIST> frameCmdList, uint32_t* rootConstants, uint32_t numConstants)
{
	assert(numConstants <= CoreConstants::maxNumRootConstants);

	// Each pass binds its own root constants, so re-bind on the first compute/graphics event of every pass
	gfxSigBound = false;
	computeSigBound = false;
	rtSigBound = false;

	// Move this pass's textures into the states it uses them in
	DXWrapper::InsertTransitions(frameCmdList, entryTransitions, numEntryTransitions);

	// Issue each event we've recorded
	for (uint32_t i = 0; i < numEvents; i++)
	{
		// Back-to-back dispatches in one pass usually feed each other (e.g. sort/scan stages), so make each wait on the previous one's UAV writes
		const bool dependentDispatch = (i > 0) &&
			events[i].GetEvtType() == PipelineEvent::COMPUTE_EXEC &&
			events[i - 1].GetEvtType() == PipelineEvent::COMPUTE_EXEC;
		if (dependentDispatch)
		{
			DXWrapper::InsertUAVBarrier(frameCmdList);
		}

		events[i].IssueToCmdList(frameCmdList, rootSig, id, rootConstants, numConstants);
	}

	// Last pass in the frame: return textures to their home states, so the next frame starts from a known state
	DXWrapper::InsertTransitions(frameCmdList, exitTransitions, numExitTransitions);

	// If this pass drew to the back-buffer, hand it back for presentation
	DXWrapper::ReturnBackBufferForPresent(frameCmdList, static_cast<uint8_t>(id));
}
