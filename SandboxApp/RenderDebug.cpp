#include "RenderDebug.h"

#ifdef PROFILE
#include <string>
#include <Windows.h>
#include <cassert>
#include <chrono>
#include <pix3.h>

void BeginPIXCap(wchar_t* captureTimeStr)
{
	std::wstring wstr(L"dxrSandboxCap");
	
	wstr += captureTimeStr;
	wstr += L".wpix";

	PIXCaptureParameters capParams = {};
	capParams.GpuCaptureParameters.FileName = wstr.c_str();

	HRESULT hr = PIXBeginCapture(PIX_CAPTURE_GPU, &capParams);
	assert(SUCCEEDED(hr));
}

void EndPIXCap()
{
	PIXEndCapture(false);
}

void RenderDebug::Init()
{
	// Load PIX capture library in profile mode
	PIXLoadLatestWinPixGpuCapturerLibrary();
}

void RenderDebug::BeginCapture()
{
	// Generate string of current time, to uniquely name each capture
	const auto t = std::chrono::high_resolution_clock::now();
	const uint64_t captureTime = t.time_since_epoch().count();
	
	wchar_t capture_time_charbuf[1024] = {};
	swprintf_s(capture_time_charbuf, L"%llu", captureTime);

	// Captures assume the title was launched from PIX
	BeginPIXCap(capture_time_charbuf);
}

void RenderDebug::EndCapture()
{
	EndPIXCap();
}

#else

void RenderDebug::Init()
{
}

void RenderDebug::BeginCapture()
{
}

void RenderDebug::EndCapture()
{
}

#endif
