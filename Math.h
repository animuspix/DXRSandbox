#pragma once

// DXRSandbox uses DirectXMath for CPU-side vector maths

#include <cmath>
#include <DirectXMath.h>

using matrix = DirectX::XMMATRIX;
using vec4 = DirectX::XMVECTOR;
using float4 = DirectX::XMFLOAT4;
using uint4 = DirectX::XMUINT4;
#define cross DirectX::XMVector3Cross

#define vec4FromFloat4(f4) DirectX::XMLoadFloat4(f4) 
#define float4FromVec4(f4, v4) DirectX::XMStoreFloat4(f4, v4) 

#define vec4Subtract(u, v) DirectX::XMVectorSubtract(u, v)
#define vec4Add(u, v) DirectX::XMVectorAdd(u, v)
#define vec4Div(u, v) DirectX::XMVectorDivide(u, v)

#define normalize(u) DirectX::XMVector3Normalize(u)

#ifndef SHADER_MATH
#include "Shaders/shaderMath.h"
#endif

struct uvec3
{
	uint32_t x = 0, y = 0, z = 0;
};

struct uvec4
{
	uint32_t x = 0, y = 0, z = 0, w = 0;
};
