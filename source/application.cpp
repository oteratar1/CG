#include "application.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>

#include <vk_mem_alloc.h>
#include <imgui.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <iostream>
#include <vector>

namespace application {
namespace {

constexpr uint32_t SEGMENTS = 50;
constexpr float PI = 3.14159265358979323846f;

// Capacity of the GPU storage buffers (the shader itself has no limit).
constexpr uint32_t MAX_POINT_LIGHTS = 64;
constexpr uint32_t MAX_SPOT_LIGHTS = 64;

constexpr float toRadians(float degrees) {
    return degrees * PI / 180.0f;
}

// =============================================================== math

struct Vec3 {
    float x, y, z;
};

Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }

float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

Vec3 cross(Vec3 a, Vec3 b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

Vec3 normalizeOr(Vec3 v, Vec3 fallback) {
    const float length = std::sqrt(dot(v, v));
    if (length < 1e-5f) {
        return fallback;
    }
    return v * (1.0f / length);
}

Vec3 toVec3(const float v[3]) {
    return {v[0], v[1], v[2]};
}

struct Mat4 {
    float m[16]{};
};

Mat4 identity() {
    Mat4 r{};
    r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
    return r;
}

Mat4 multiply(const Mat4& a, const Mat4& b) {
    Mat4 r{};

    for (int c = 0; c < 4; ++c) {
        for (int row = 0; row < 4; ++row) {
            for (int k = 0; k < 4; ++k) {
                r.m[c * 4 + row] +=
                    a.m[k * 4 + row] * b.m[c * 4 + k];
            }
        }
    }

    return r;
}

Mat4 scaleMatrix(float s) {
    Mat4 r = identity();
    r.m[0] = s;
    r.m[5] = s;
    r.m[10] = s;
    return r;
}

Mat4 translateMatrix(float x, float y, float z) {
    Mat4 r = identity();
    r.m[12] = x;
    r.m[13] = y;
    r.m[14] = z;
    return r;
}

Mat4 rotateXMatrix(float a) {
    Mat4 r = identity();
    const float c = std::cos(a);
    const float s = std::sin(a);
    r.m[5] = c;
    r.m[6] = s;
    r.m[9] = -s;
    r.m[10] = c;
    return r;
}

Mat4 rotateYMatrix(float a) {
    Mat4 r = identity();
    const float c = std::cos(a);
    const float s = std::sin(a);
    r.m[0] = c;
    r.m[2] = -s;
    r.m[8] = s;
    r.m[10] = c;
    return r;
}

Mat4 rotateZMatrix(float a) {
    Mat4 r = identity();
    const float c = std::cos(a);
    const float s = std::sin(a);
    r.m[0] = c;
    r.m[1] = s;
    r.m[4] = -s;
    r.m[5] = c;
    return r;
}


Mat4 makePerspective(
    float fovDegrees,
    float aspect,
    float nearValue,
    float farValue
) {
    Mat4 r{};
    const float f = 1.0f / std::tan(fovDegrees * PI / 360.0f);

    r.m[0] = f / aspect;
    r.m[5] = -f;
    r.m[10] = farValue / (nearValue - farValue);
    r.m[11] = -1.0f;
    r.m[14] = farValue * nearValue / (nearValue - farValue);

    return r;
}

Mat4 makeOrthographicShadow(float fullSize, float nearValue, float farValue) {
    Mat4 r{};
    const float halfSize = std::max(fullSize * 0.5f, 0.01f);
    r.m[0] = 1.0f / halfSize;
    r.m[5] = -1.0f / halfSize; // Vulkan framebuffer Y direction.
    r.m[10] = 1.0f / (nearValue - farValue);
    r.m[14] = nearValue / (nearValue - farValue);
    r.m[15] = 1.0f;
    return r;
}

Mat4 makeLookAt(Vec3 eye, Vec3 center, Vec3 up) {
    const Vec3 f = normalizeOr(center - eye, {0.0f, 0.0f, -1.0f});
    const Vec3 s = normalizeOr(cross(f, up), {1.0f, 0.0f, 0.0f});
    const Vec3 u = cross(s, f);

    Mat4 r = identity();
    r.m[0] = s.x;  r.m[4] = s.y;  r.m[8] = s.z;
    r.m[1] = u.x;  r.m[5] = u.y;  r.m[9] = u.z;
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z;
    r.m[12] = -dot(s, eye);
    r.m[13] = -dot(u, eye);
    r.m[14] = dot(f, eye);
    return r;
}



struct Vertex {
    float position[3];
    float normal[3];
    float uv[2];
};
static_assert(sizeof(Vertex) == 32, "Vertex layout must match pipeline attributes");


struct SceneUniform {
    float viewProj[16];
    float cameraPos[4];
    float ambient[4];
    float dirDirection[4];
    float dirColor[4];
    uint32_t counts[4];
    float lightViewProj[16];
};
static_assert(sizeof(SceneUniform) == 208, "SceneUniform must match std140 layout");


struct ModelUniform {
    float model[16];
    float albedo[4];
    float specular[4]; // rgb + shininess
};
static_assert(sizeof(ModelUniform) == 96, "ModelUniform must match std140 layout");


struct PointLightGpu {
    float position[4];
    float color[4]; // rgb + intensity
};
static_assert(sizeof(PointLightGpu) == 32, "PointLightGpu must match std430 layout");


struct SpotLightGpu {
    float position[4];
    float direction[4];
    float color[4]; // rgb + intensity
    float cone[4];  // cos(inner), cos(outer)
};
static_assert(sizeof(SpotLightGpu) == 64, "SpotLightGpu must match std430 layout");

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    void* mapped = nullptr;
};

constexpr uint32_t MODEL_COUNT = 2; // 0 = cylinder, 1 = floor

struct DrawRange {
    uint32_t firstIndex;
    uint32_t indexCount;
};

struct Texture {
    std::string name;
    std::string path;
    VkImage image = VK_NULL_HANDLE;
    VmaAllocation allocation = nullptr;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    VkDescriptorSet descriptorSet = VK_NULL_HANDLE;
    int width = 0;
    int height = 0;
};

struct alignas(16) SamplingPushConstants {
    float time = 0.0f;
    float uvScale = 1.0f;
    float padding[2]{};
    float tint[4]{1.0f, 1.0f, 1.0f, 1.0f};
    uint32_t advancedEnabled = 0;
    uint32_t padding2[3]{};
};
static_assert(sizeof(SamplingPushConstants) == 48, "Push constant layout mismatch");

Buffer vertexBuffer;
Buffer indexBuffer;
Buffer sceneBuffer;
Buffer pointLightBuffer;
Buffer spotLightBuffer;
Buffer modelBuffer; // one dynamic UBO containing all model properties
VkDeviceSize modelUniformStride = 0;

VkDescriptorSetLayout sceneSetLayout = VK_NULL_HANDLE;
VkDescriptorSetLayout modelSetLayout = VK_NULL_HANDLE;
VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
VkDescriptorSet sceneSet = VK_NULL_HANDLE;
std::vector<VkDescriptorSet> modelSets; // one descriptor set per texture/material
std::vector<Texture> textures;

VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkPipeline shadowPipeline = VK_NULL_HANDLE;

// Directional-light shadow map. It is rendered anew every frame using Dynamic Rendering.
constexpr uint32_t SHADOW_MAP_SIZE = 2048;
VkFormat shadowDepthFormat = VK_FORMAT_UNDEFINED;
VkImage shadowImage = VK_NULL_HANDLE;
VmaAllocation shadowImageAllocation = nullptr;
VkImageView shadowImageView = VK_NULL_HANDLE;
VkSampler shadowSampler = VK_NULL_HANDLE;
VkImageLayout shadowImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
float shadowProjectionSize = 36.0f; // Full orthographic width/height in world units.
float shadowDepthBias = 1.25f;

std::vector<Vertex> vertices;
std::vector<uint32_t> indices;
DrawRange drawRanges[MODEL_COUNT]{};

int cylinderTextureIndex = 0;
int floorTextureIndex = 1;
bool advancedSamplingEnabled = true;
float advancedUvScale = 2.5f;
float advancedTint[4] = {1.0f, 0.72f, 0.52f, 1.0f};
float animationTime = 0.0f;

// =============================================================== scene state

struct Material {
    float albedo[3];
    float specular[3];
    float shininess;
};

struct PointLightState {
    float position[3];
    float color[3];
    float intensity;
};

struct SpotLightState {
    float position[3];
    float direction[3];
    float color[3];
    float intensity;
    float innerAngle; 
    float outerAngle; 
};

// Camera
float cameraPosition[3];
float cameraYaw;  
float cameraPitch; 
float cameraFov;   
float cameraSpeed;

// Ambient + directional light
float ambientColor[3];
float ambientIntensity;
bool directionalEnabled;
float directionalDirection[3];
float directionalColor[3];
float directionalIntensity;

// Lights from the storage buffers
std::vector<PointLightState> pointLights;
std::vector<SpotLightState> spotLights;

Mat4 makeDirectionalLightViewProj() {
    // directionalDirection is the direction in which sunlight travels.
    const Vec3 sunDirection = normalizeOr(toVec3(directionalDirection),
                                          {-0.5f, -1.0f, -0.4f});
    const Vec3 target{0.0f, 0.5f, 0.0f};
    constexpr float lightDistance = 30.0f;
    const Vec3 eye = target - sunDirection * lightDistance;
    Vec3 up{0.0f, 1.0f, 0.0f};
    if (std::abs(dot(sunDirection, up)) > 0.98f) {
        up = {0.0f, 0.0f, 1.0f};
    }
    const Mat4 lightView = makeLookAt(eye, target, up);
    const Mat4 lightProjection = makeOrthographicShadow(shadowProjectionSize, 0.1f, 60.0f);
    return multiply(lightProjection, lightView);
}

// Cylinder
float cylinderPosition[3];
float cylinderRotation[3]; // degrees
float cylinderScale;
bool autoRotate;
float rotationSpeed;
Material cylinderMaterial;

// Floor
Material floorMaterial;

double previousTime = -1.0;

PointLightState makeDefaultPointLight() {
    return PointLightState{
        {-3.0f, 2.0f, 2.0f},
        {1.0f, 0.65f, 0.35f},
        12.0f
    };
}

SpotLightState makeDefaultSpotLight() {
    return SpotLightState{
        {3.0f, 5.0f, 3.0f},
        {-0.5f, -0.8f, -0.5f},
        {1.0f, 1.0f, 1.0f},
        60.0f,
        12.0f,
        22.0f
    };
}

void resetScene() {
    cameraPosition[0] = 0.0f;
    cameraPosition[1] = 3.5f;
    cameraPosition[2] = 8.0f;
    cameraYaw = 0.0f;
    cameraPitch = -18.0f;
    cameraFov = 50.0f;
    cameraSpeed = 4.0f;

    ambientColor[0] = 0.20f;
    ambientColor[1] = 0.22f;
    ambientColor[2] = 0.30f;
    ambientIntensity = 1.0f;

    directionalEnabled = true;
    directionalDirection[0] = -0.5f;
    directionalDirection[1] = -1.0f;
    directionalDirection[2] = -0.4f;
    directionalColor[0] = 1.0f;
    directionalColor[1] = 0.97f;
    directionalColor[2] = 0.90f;
    directionalIntensity = 0.7f;

    pointLights.clear();
    pointLights.push_back(makeDefaultPointLight());

    spotLights.clear();
    spotLights.push_back(makeDefaultSpotLight());

    cylinderPosition[0] = 0.0f;
    cylinderPosition[1] = 1.0f;
    cylinderPosition[2] = 0.0f;
    cylinderRotation[0] = 0.0f;
    cylinderRotation[1] = 0.0f;
    cylinderRotation[2] = 0.0f;
    cylinderScale = 1.0f;
    autoRotate = false;
    rotationSpeed = 25.0f;

    // Texture is the material albedo; white keeps its original colors.
    cylinderMaterial = Material{
        {1.0f, 1.0f, 1.0f},
        {1.0f, 1.0f, 1.0f},
        64.0f
    };

    floorMaterial = Material{
        {1.0f, 1.0f, 1.0f},
        {0.20f, 0.20f, 0.20f},
        16.0f
    };

    cylinderTextureIndex = 0;
    floorTextureIndex = 1;
    advancedSamplingEnabled = true;
    advancedUvScale = 2.5f;
    advancedTint[0] = 1.0f;
    advancedTint[1] = 0.72f;
    advancedTint[2] = 0.52f;
    advancedTint[3] = 1.0f;
    shadowProjectionSize = 36.0f;
    shadowDepthBias = 1.25f;
}

Mat4 makeCylinderModel() {
    const float rx = toRadians(cylinderRotation[0]);
    const float ry = toRadians(cylinderRotation[1]);
    const float rz = toRadians(cylinderRotation[2]);

    // Model = T * Rz * Ry * Rx * S
    return multiply(
        translateMatrix(cylinderPosition[0], cylinderPosition[1], cylinderPosition[2]),
        multiply(
            rotateZMatrix(rz),
            multiply(
                rotateYMatrix(ry),
                multiply(rotateXMatrix(rx), scaleMatrix(cylinderScale))
            )
        )
    );
}

Vec3 cameraForward() {
    const float yaw = toRadians(cameraYaw);
    const float pitch = toRadians(cameraPitch);
    return {
        std::sin(yaw) * std::cos(pitch),
        std::sin(pitch),
        -std::cos(yaw) * std::cos(pitch)
    };
}

Vec3 cameraRight() {
    const float yaw = toRadians(cameraYaw);
    return {std::cos(yaw), 0.0f, std::sin(yaw)};
}

// =============================================================== geometry

void addVertex(Vec3 position, Vec3 normal, float u, float v) {
    vertices.push_back({
        {position.x, position.y, position.z},
        {normal.x, normal.y, normal.z},
        {u, v}
    });
    indices.push_back(static_cast<uint32_t>(indices.size()));
}

void createGeometry() {
    vertices.clear();
    indices.clear();
    vertices.reserve(SEGMENTS * 12 + 6);
    indices.reserve(SEGMENTS * 12 + 6);

    constexpr float radius = 1.0f;
    constexpr float halfHeight = 1.0f;

    for (uint32_t i = 0; i < SEGMENTS; ++i) {
        const float u0 = static_cast<float>(i) / static_cast<float>(SEGMENTS);
        const float u1 = static_cast<float>(i + 1) / static_cast<float>(SEGMENTS);
        const float a0 = 2.0f * PI * u0;
        const float a1 = 2.0f * PI * u1;

        const float c0 = std::cos(a0);
        const float s0 = std::sin(a0);
        const float c1 = std::cos(a1);
        const float s1 = std::sin(a1);

        const Vec3 p0{radius * c0, -halfHeight, radius * s0};
        const Vec3 p1{radius * c1, -halfHeight, radius * s1};
        const Vec3 p2{radius * c1, halfHeight, radius * s1};
        const Vec3 p3{radius * c0, halfHeight, radius * s0};
        const Vec3 n0{c0, 0.0f, s0};
        const Vec3 n1{c1, 0.0f, s1};
        const Vec3 up{0.0f, 1.0f, 0.0f};
        const Vec3 down{0.0f, -1.0f, 0.0f};

        // Cylinder side: U wraps around the circumference, V follows height.
        addVertex(p0, n0, u0, 0.0f);
        addVertex(p1, n1, u1, 0.0f);
        addVertex(p2, n1, u1, 1.0f);
        addVertex(p0, n0, u0, 0.0f);
        addVertex(p2, n1, u1, 1.0f);
        addVertex(p3, n0, u0, 1.0f);

        // Top cap: planar projection from XZ into the [0,1] UV square.
        addVertex({0.0f, halfHeight, 0.0f}, up, 0.5f, 0.5f);
        addVertex(p3, up, 0.5f + 0.5f * c0, 0.5f + 0.5f * s0);
        addVertex(p2, up, 0.5f + 0.5f * c1, 0.5f + 0.5f * s1);

        // Bottom cap.
        addVertex({0.0f, -halfHeight, 0.0f}, down, 0.5f, 0.5f);
        addVertex(p1, down, 0.5f + 0.5f * c1, 0.5f + 0.5f * s1);
        addVertex(p0, down, 0.5f + 0.5f * c0, 0.5f + 0.5f * s0);
    }

    drawRanges[0] = {0, static_cast<uint32_t>(indices.size())};

    // Floor: tile its texture six times in each direction.
    constexpr float floorHalfSize = 12.0f;
    const Vec3 up{0.0f, 1.0f, 0.0f};
    const uint32_t floorStart = static_cast<uint32_t>(indices.size());
    auto floorU = [](float x) { return (x + 12.0f) / 4.0f; };
    auto floorV = [](float z) { return (z + 12.0f) / 4.0f; };

    addVertex({-floorHalfSize, 0.0f, -floorHalfSize}, up, floorU(-floorHalfSize), floorV(-floorHalfSize));
    addVertex({-floorHalfSize, 0.0f, floorHalfSize}, up, floorU(-floorHalfSize), floorV(floorHalfSize));
    addVertex({floorHalfSize, 0.0f, floorHalfSize}, up, floorU(floorHalfSize), floorV(floorHalfSize));
    addVertex({-floorHalfSize, 0.0f, -floorHalfSize}, up, floorU(-floorHalfSize), floorV(-floorHalfSize));
    addVertex({floorHalfSize, 0.0f, floorHalfSize}, up, floorU(floorHalfSize), floorV(floorHalfSize));
    addVertex({floorHalfSize, 0.0f, -floorHalfSize}, up, floorU(floorHalfSize), floorV(-floorHalfSize));

    drawRanges[1] = {floorStart, 6};
}

// =============================================================== Vulkan helpers

bool createMappedBuffer(Buffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage) {
    auto& context = graphics::internal::context;
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
    allocationInfo.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                           VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo mappedInfo{};
    if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocationInfo,
                        &buffer.buffer, &buffer.allocation, &mappedInfo) != VK_SUCCESS) {
        std::cerr << "Failed to create host-visible buffer\n";
        return false;
    }
    buffer.mapped = mappedInfo.pMappedData;
    if (buffer.mapped == nullptr) {
        vmaDestroyBuffer(context.allocator, buffer.buffer, buffer.allocation);
        buffer = Buffer{};
        return false;
    }
    return true;
}

bool createDeviceBuffer(Buffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage) {
    auto& context = graphics::internal::context;
    VkBufferCreateInfo bufferInfo{};
    bufferInfo.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bufferInfo.size = size;
    bufferInfo.usage = usage;
    bufferInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    if (vmaCreateBuffer(context.allocator, &bufferInfo, &allocationInfo,
                        &buffer.buffer, &buffer.allocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create device-local buffer\n";
        return false;
    }
    return true;
}

void destroyBuffer(Buffer& buffer) {
    if (buffer.buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(graphics::internal::context.allocator, buffer.buffer, buffer.allocation);
    }
    buffer = Buffer{};
}

void uploadBuffer(Buffer& buffer, const void* data, size_t bytes) {
    if (bytes == 0 || buffer.mapped == nullptr) return;
    std::memcpy(buffer.mapped, data, bytes);
    vmaFlushAllocation(graphics::internal::context.allocator, buffer.allocation, 0, VK_WHOLE_SIZE);
}

bool beginImmediateCommands(VkCommandPool& pool, VkCommandBuffer& commandBuffer) {
    auto& context = graphics::internal::context;
    VkCommandPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    poolInfo.queueFamilyIndex = context.graphics_queue_index;
    if (vkCreateCommandPool(context.device, &poolInfo, nullptr, &pool) != VK_SUCCESS) {
        std::cerr << "Failed to create temporary command pool\n";
        return false;
    }

    VkCommandBufferAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocInfo.commandPool = pool;
    allocInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocInfo.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(context.device, &allocInfo, &commandBuffer) != VK_SUCCESS) {
        vkDestroyCommandPool(context.device, pool, nullptr);
        pool = VK_NULL_HANDLE;
        std::cerr << "Failed to allocate temporary command buffer\n";
        return false;
    }

    VkCommandBufferBeginInfo beginInfo{};
    beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(commandBuffer, &beginInfo) != VK_SUCCESS) {
        vkDestroyCommandPool(context.device, pool, nullptr);
        pool = VK_NULL_HANDLE;
        std::cerr << "Failed to begin temporary command buffer\n";
        return false;
    }
    return true;
}

bool endImmediateCommands(VkCommandPool pool, VkCommandBuffer commandBuffer) {
    auto& context = graphics::internal::context;
    bool success = vkEndCommandBuffer(commandBuffer) == VK_SUCCESS;
    if (success) {
        VkSubmitInfo submitInfo{};
        submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submitInfo.commandBufferCount = 1;
        submitInfo.pCommandBuffers = &commandBuffer;
        success = vkQueueSubmit(context.graphics_queue, 1, &submitInfo, VK_NULL_HANDLE) == VK_SUCCESS;
        if (success) success = vkQueueWaitIdle(context.graphics_queue) == VK_SUCCESS;
    }
    vkDestroyCommandPool(context.device, pool, nullptr);
    if (!success) std::cerr << "Failed to submit temporary GPU upload commands\n";
    return success;
}

bool uploadToDeviceBuffer(Buffer& destination, VkBufferUsageFlags usage,
                          const void* data, VkDeviceSize bytes) {
    if (bytes == 0 || data == nullptr) return false;
    Buffer staging;
    if (!createMappedBuffer(staging, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) return false;
    uploadBuffer(staging, data, static_cast<size_t>(bytes));
    if (!createDeviceBuffer(destination, bytes, usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
        destroyBuffer(staging);
        return false;
    }

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (!beginImmediateCommands(pool, cmd)) {
        destroyBuffer(staging);
        destroyBuffer(destination);
        return false;
    }
    VkBufferCopy copy{};
    copy.size = bytes;
    vkCmdCopyBuffer(cmd, staging.buffer, destination.buffer, 1, &copy);

    // Make transfer writes visible to the vertex-input stage before drawing.
    VkBufferMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = (usage & VK_BUFFER_USAGE_INDEX_BUFFER_BIT)
        ? VK_ACCESS_INDEX_READ_BIT : VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = destination.buffer;
    barrier.offset = 0;
    barrier.size = bytes;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0,
                         0, nullptr, 1, &barrier, 0, nullptr);

    const bool success = endImmediateCommands(pool, cmd);
    destroyBuffer(staging);
    if (!success) destroyBuffer(destination);
    return success;
}

bool createTexture(const char* path, const char* name, Texture& texture) {
    int width = 0, height = 0, channels = 0;
    stbi_uc* pixels = stbi_load(path, &width, &height, &channels, STBI_rgb_alpha);
    if (pixels == nullptr || width <= 0 || height <= 0) {
        std::cerr << "Could not load texture '" << path << "': " << stbi_failure_reason() << '\n';
        if (pixels) stbi_image_free(pixels);
        return false;
    }

    const VkDeviceSize imageBytes = static_cast<VkDeviceSize>(width) *
                                    static_cast<VkDeviceSize>(height) * 4;
    Buffer staging;
    if (!createMappedBuffer(staging, imageBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) {
        stbi_image_free(pixels);
        return false;
    }
    uploadBuffer(staging, pixels, static_cast<size_t>(imageBytes));
    stbi_image_free(pixels);

    auto& context = graphics::internal::context;
    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
    imageInfo.extent = {static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo imageAllocationInfo{};
    imageAllocationInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    if (vmaCreateImage(context.allocator, &imageInfo, &imageAllocationInfo,
                       &texture.image, &texture.allocation, nullptr) != VK_SUCCESS) {
        destroyBuffer(staging);
        std::cerr << "Failed to create texture image for " << path << '\n';
        return false;
    }

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (!beginImmediateCommands(pool, cmd)) {
        destroyBuffer(staging);
        vmaDestroyImage(context.allocator, texture.image, texture.allocation);
        texture.image = VK_NULL_HANDLE;
        texture.allocation = nullptr;
        return false;
    }

    VkImageMemoryBarrier toTransfer{};
    toTransfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toTransfer.srcAccessMask = 0;
    toTransfer.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toTransfer.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    toTransfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toTransfer.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toTransfer.image = texture.image;
    toTransfer.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    toTransfer.subresourceRange.baseMipLevel = 0;
    toTransfer.subresourceRange.levelCount = 1;
    toTransfer.subresourceRange.baseArrayLayer = 0;
    toTransfer.subresourceRange.layerCount = 1;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &toTransfer);

    VkBufferImageCopy copy{};
    copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    copy.imageSubresource.mipLevel = 0;
    copy.imageSubresource.baseArrayLayer = 0;
    copy.imageSubresource.layerCount = 1;
    copy.imageExtent = {static_cast<uint32_t>(width), static_cast<uint32_t>(height), 1};
    vkCmdCopyBufferToImage(cmd, staging.buffer, texture.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);

    VkImageMemoryBarrier toShader{};
    toShader.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    toShader.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    toShader.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    toShader.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    toShader.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    toShader.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShader.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    toShader.image = texture.image;
    toShader.subresourceRange = toTransfer.subresourceRange;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &toShader);

    const bool uploadSuccess = endImmediateCommands(pool, cmd);
    destroyBuffer(staging);
    if (!uploadSuccess) {
        vmaDestroyImage(context.allocator, texture.image, texture.allocation);
        texture.image = VK_NULL_HANDLE;
        texture.allocation = nullptr;
        return false;
    }

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = texture.image;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = VK_FORMAT_R8G8B8A8_SRGB;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;
    if (vkCreateImageView(context.device, &viewInfo, nullptr, &texture.view) != VK_SUCCESS) {
        vmaDestroyImage(context.allocator, texture.image, texture.allocation);
        texture.image = VK_NULL_HANDLE;
        texture.allocation = nullptr;
        return false;
    }

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_LINEAR;
    samplerInfo.minFilter = VK_FILTER_LINEAR;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    samplerInfo.mipLodBias = 0.0f;
    samplerInfo.anisotropyEnable = VK_FALSE;
    samplerInfo.maxAnisotropy = 1.0f;
    samplerInfo.compareEnable = VK_FALSE;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = 0.0f;
    samplerInfo.borderColor = VK_BORDER_COLOR_INT_OPAQUE_BLACK;
    samplerInfo.unnormalizedCoordinates = VK_FALSE;
    if (vkCreateSampler(context.device, &samplerInfo, nullptr, &texture.sampler) != VK_SUCCESS) {
        vkDestroyImageView(context.device, texture.view, nullptr);
        texture.view = VK_NULL_HANDLE;
        vmaDestroyImage(context.allocator, texture.image, texture.allocation);
        texture.image = VK_NULL_HANDLE;
        texture.allocation = nullptr;
        return false;
    }

    texture.name = name;
    texture.path = path;
    texture.width = width;
    texture.height = height;
    return true;
}

bool loadTextures() {
    struct TextureFile { const char* name; const char* path; };
    const TextureFile files[] = {
        {"Stone", "textures/stone.png"},
        {"Brick", "textures/brick.png"},
        {"Wood", "textures/wood.png"},
        {"Marble", "textures/marble.png"},
        {"Metal", "textures/metal.png"}
    };
    textures.clear();
    for (const auto& file : files) {
        Texture texture{};
        if (!createTexture(file.path, file.name, texture)) {
            for (auto& loaded : textures) {
                if (loaded.sampler != VK_NULL_HANDLE) vkDestroySampler(graphics::internal::context.device, loaded.sampler, nullptr);
                if (loaded.view != VK_NULL_HANDLE) vkDestroyImageView(graphics::internal::context.device, loaded.view, nullptr);
                if (loaded.image != VK_NULL_HANDLE) vmaDestroyImage(graphics::internal::context.allocator, loaded.image, loaded.allocation);
            }
            textures.clear();
            return false;
        }
        textures.push_back(std::move(texture));
    }
    return true;
}

bool createShadowMapResources() {
    auto& context = graphics::internal::context;

    const VkFormat candidates[] = {
        VK_FORMAT_D32_SFLOAT,
        VK_FORMAT_D24_UNORM_S8_UINT,
        VK_FORMAT_D16_UNORM
    };
    const VkFormatFeatureFlags requiredFeatures =
        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;

    shadowDepthFormat = VK_FORMAT_UNDEFINED;
    for (VkFormat candidate : candidates) {
        VkFormatProperties properties{};
        vkGetPhysicalDeviceFormatProperties(context.physical_device, candidate, &properties);
        if ((properties.optimalTilingFeatures & requiredFeatures) == requiredFeatures) {
            shadowDepthFormat = candidate;
            break;
        }
    }
    if (shadowDepthFormat == VK_FORMAT_UNDEFINED) {
        std::cerr << "No depth format supports both depth attachment and sampling\n";
        return false;
    }

    VkImageCreateInfo imageInfo{};
    imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    imageInfo.imageType = VK_IMAGE_TYPE_2D;
    imageInfo.format = shadowDepthFormat;
    imageInfo.extent = {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE, 1};
    imageInfo.mipLevels = 1;
    imageInfo.arrayLayers = 1;
    imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
    imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
    imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo allocationInfo{};
    allocationInfo.usage = VMA_MEMORY_USAGE_GPU_ONLY;
    if (vmaCreateImage(context.allocator, &imageInfo, &allocationInfo,
                       &shadowImage, &shadowImageAllocation, nullptr) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow map image\n";
        return false;
    }

    VkImageViewCreateInfo viewInfo{};
    viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    viewInfo.image = shadowImage;
    viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
    viewInfo.format = shadowDepthFormat;
    viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    viewInfo.subresourceRange.baseMipLevel = 0;
    viewInfo.subresourceRange.levelCount = 1;
    viewInfo.subresourceRange.baseArrayLayer = 0;
    viewInfo.subresourceRange.layerCount = 1;
    if (vkCreateImageView(context.device, &viewInfo, nullptr, &shadowImageView) != VK_SUCCESS) {
        std::cerr << "Failed to create shadow map image view\n";
        return false;
    }

    VkSamplerCreateInfo samplerInfo{};
    samplerInfo.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    samplerInfo.magFilter = VK_FILTER_NEAREST;
    samplerInfo.minFilter = VK_FILTER_NEAREST;
    samplerInfo.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    samplerInfo.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    samplerInfo.mipLodBias = 0.0f;
    samplerInfo.anisotropyEnable = VK_FALSE;
    samplerInfo.maxAnisotropy = 1.0f;
    samplerInfo.compareEnable = VK_TRUE;
    samplerInfo.compareOp = VK_COMPARE_OP_LESS;
    samplerInfo.minLod = 0.0f;
    samplerInfo.maxLod = 0.0f;
    samplerInfo.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    samplerInfo.unnormalizedCoordinates = VK_FALSE;
    if (vkCreateSampler(context.device, &samplerInfo, nullptr, &shadowSampler) != VK_SUCCESS) {
        std::cerr << "Failed to create depth comparison sampler\n";
        return false;
    }

    shadowImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    return true;
}

bool createBuffers() {
    if (!uploadToDeviceBuffer(vertexBuffer, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                              vertices.data(), vertices.size() * sizeof(Vertex))) return false;
    if (!uploadToDeviceBuffer(indexBuffer, VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
                              indices.data(), indices.size() * sizeof(uint32_t))) return false;

    if (!createMappedBuffer(sceneBuffer, sizeof(SceneUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT)) return false;
    if (!createMappedBuffer(pointLightBuffer, sizeof(PointLightGpu) * MAX_POINT_LIGHTS,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) return false;
    if (!createMappedBuffer(spotLightBuffer, sizeof(SpotLightGpu) * MAX_SPOT_LIGHTS,
                            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) return false;

    VkPhysicalDeviceProperties properties{};
    vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
    const VkDeviceSize alignment = std::max<VkDeviceSize>(1, properties.limits.minUniformBufferOffsetAlignment);
    modelUniformStride = (sizeof(ModelUniform) + alignment - 1) / alignment * alignment;
    return createMappedBuffer(modelBuffer, modelUniformStride * MODEL_COUNT,
                               VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
}

bool createDescriptors() {
    auto& context = graphics::internal::context;
    if (textures.empty()) return false;

    // Set 0: scene UBO + point/spot light SSBOs.
    VkDescriptorSetLayoutBinding sceneBindings[4]{};
    sceneBindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1,
                        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    sceneBindings[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    sceneBindings[2] = {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    sceneBindings[3] = {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                        VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo sceneLayoutInfo{};
    sceneLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    sceneLayoutInfo.bindingCount = 4;
    sceneLayoutInfo.pBindings = sceneBindings;
    if (vkCreateDescriptorSetLayout(context.device, &sceneLayoutInfo, nullptr,
                                    &sceneSetLayout) != VK_SUCCESS) {
        std::cerr << "Failed to create scene descriptor set layout\n";
        return false;
    }

    // Set 1: the same dynamic model UBO plus one selected image/sampler tuple.
    VkDescriptorSetLayoutBinding materialBindings[2]{};
    materialBindings[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1,
                            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    materialBindings[1] = {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1,
                            VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo materialLayoutInfo{};
    materialLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    materialLayoutInfo.bindingCount = 2;
    materialLayoutInfo.pBindings = materialBindings;
    if (vkCreateDescriptorSetLayout(context.device, &materialLayoutInfo, nullptr,
                                    &modelSetLayout) != VK_SUCCESS) {
        std::cerr << "Failed to create material descriptor set layout\n";
        return false;
    }

    const uint32_t textureCount = static_cast<uint32_t>(textures.size());
    VkDescriptorPoolSize poolSizes[4]{};
    poolSizes[0] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1};
    poolSizes[1] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
    poolSizes[2] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, textureCount};
    poolSizes[3] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, textureCount + 1};
    VkDescriptorPoolCreateInfo poolInfo{};
    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = 1 + textureCount;
    poolInfo.poolSizeCount = 4;
    poolInfo.pPoolSizes = poolSizes;
    if (vkCreateDescriptorPool(context.device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS) {
        std::cerr << "Failed to create descriptor pool\n";
        return false;
    }

    std::vector<VkDescriptorSetLayout> layouts(1 + textureCount, modelSetLayout);
    layouts[0] = sceneSetLayout;
    std::vector<VkDescriptorSet> sets(1 + textureCount, VK_NULL_HANDLE);
    VkDescriptorSetAllocateInfo allocInfo{};
    allocInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocInfo.descriptorPool = descriptorPool;
    allocInfo.descriptorSetCount = static_cast<uint32_t>(layouts.size());
    allocInfo.pSetLayouts = layouts.data();
    if (vkAllocateDescriptorSets(context.device, &allocInfo, sets.data()) != VK_SUCCESS) {
        std::cerr << "Failed to allocate descriptor sets\n";
        return false;
    }
    sceneSet = sets[0];
    modelSets.assign(sets.begin() + 1, sets.end());
    for (size_t i = 0; i < textures.size(); ++i) textures[i].descriptorSet = modelSets[i];

    const VkDescriptorBufferInfo sceneInfo{sceneBuffer.buffer, 0, sizeof(SceneUniform)};
    const VkDescriptorBufferInfo pointInfo{pointLightBuffer.buffer, 0, sizeof(PointLightGpu) * MAX_POINT_LIGHTS};
    const VkDescriptorBufferInfo spotInfo{spotLightBuffer.buffer, 0, sizeof(SpotLightGpu) * MAX_SPOT_LIGHTS};
    const VkDescriptorBufferInfo modelInfo{modelBuffer.buffer, 0, sizeof(ModelUniform)};

    std::vector<VkDescriptorImageInfo> imageInfos(textures.size());
    for (size_t i = 0; i < textures.size(); ++i) {
        imageInfos[i].sampler = textures[i].sampler;
        imageInfos[i].imageView = textures[i].view;
        imageInfos[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    std::vector<VkWriteDescriptorSet> writes;
    writes.reserve(4 + textures.size() * 2);
    auto addBufferWrite = [&writes](VkDescriptorSet set, uint32_t binding,
                                    VkDescriptorType type, const VkDescriptorBufferInfo* info) {
        VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = binding;
        write.descriptorCount = 1;
        write.descriptorType = type;
        write.pBufferInfo = info;
        writes.push_back(write);
    };
    addBufferWrite(sceneSet, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &sceneInfo);
    addBufferWrite(sceneSet, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &pointInfo);
    addBufferWrite(sceneSet, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &spotInfo);

    VkDescriptorImageInfo shadowImageInfo{};
    shadowImageInfo.sampler = shadowSampler;
    shadowImageInfo.imageView = shadowImageView;
    shadowImageInfo.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    VkWriteDescriptorSet shadowImageWrite{};
    shadowImageWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    shadowImageWrite.dstSet = sceneSet;
    shadowImageWrite.dstBinding = 3;
    shadowImageWrite.descriptorCount = 1;
    shadowImageWrite.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    shadowImageWrite.pImageInfo = &shadowImageInfo;
    writes.push_back(shadowImageWrite);

    for (size_t i = 0; i < textures.size(); ++i) {
        addBufferWrite(modelSets[i], 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, &modelInfo);
        VkWriteDescriptorSet imageWrite{};
        imageWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        imageWrite.dstSet = modelSets[i];
        imageWrite.dstBinding = 1;
        imageWrite.descriptorCount = 1;
        imageWrite.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        imageWrite.pImageInfo = &imageInfos[i];
        writes.push_back(imageWrite);
    }
    vkUpdateDescriptorSets(context.device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
    return true;
}

std::vector<char> readShader(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);

    if (!file) {
        std::cerr << "Cannot open shader: " << path << '\n';
        return {};
    }

    const auto size = file.tellg();
    if (size <= 0) {
        return {};
    }

    std::vector<char> code(static_cast<size_t>(size));
    file.seekg(0);

    if (!file.read(code.data(), size)) {
        return {};
    }

    return code;
}

VkShaderModule createShaderModule(const std::vector<char>& code) {
    if (code.empty()) {
        return VK_NULL_HANDLE;
    }

    VkShaderModuleCreateInfo info{};
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = code.size();
    info.pCode = reinterpret_cast<const uint32_t*>(code.data());

    VkShaderModule module = VK_NULL_HANDLE;

    if (vkCreateShaderModule(
            graphics::internal::context.device,
            &info,
            nullptr,
            &module) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }

    return module;
}

bool createShadowPipeline(const std::vector<char>& vertexCode) {
    auto& context = graphics::internal::context;
    VkShaderModule vertexShader = createShaderModule(vertexCode);
    if (vertexShader == VK_NULL_HANDLE) {
        std::cerr << "Failed to create shadow vertex shader module\n";
        return false;
    }

    VkPipelineShaderStageCreateInfo stage{};
    stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
    stage.module = vertexShader;
    stage.pName = "main";

    VkVertexInputBindingDescription binding{};
    binding.binding = 0;
    binding.stride = sizeof(Vertex);
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkVertexInputAttributeDescription positionAttribute{};
    positionAttribute.location = 0;
    positionAttribute.binding = 0;
    positionAttribute.format = VK_FORMAT_R32G32B32_SFLOAT;
    positionAttribute.offset = offsetof(Vertex, position);

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount = 1;
    vertexInput.pVertexAttributeDescriptions = &positionAttribute;

    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.depthClampEnable = VK_FALSE;
    raster.rasterizerDiscardEnable = VK_FALSE;
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.depthBiasEnable = VK_TRUE;
    raster.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depth{};
    depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS;

    const VkDynamicState dynamicStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR,
        VK_DYNAMIC_STATE_DEPTH_BIAS
    };
    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = 3;
    dynamic.pDynamicStates = dynamicStates;

    VkPipelineRenderingCreateInfo renderingInfo{};
    renderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    renderingInfo.depthAttachmentFormat = shadowDepthFormat;

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.pNext = &renderingInfo;
    pipelineInfo.stageCount = 1;
    pipelineInfo.pStages = &stage;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &assembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &raster;
    pipelineInfo.pMultisampleState = &multisample;
    pipelineInfo.pDepthStencilState = &depth;
    pipelineInfo.pDynamicState = &dynamic;
    pipelineInfo.layout = pipelineLayout;
    pipelineInfo.renderPass = VK_NULL_HANDLE;
    pipelineInfo.subpass = 0;

    const VkResult result = vkCreateGraphicsPipelines(
        context.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &shadowPipeline);
    vkDestroyShaderModule(context.device, vertexShader, nullptr);
    if (result != VK_SUCCESS) {
        std::cerr << "Failed to create dynamic-rendering shadow pipeline\n";
        shadowPipeline = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

bool createPipeline() {
    auto& context = graphics::internal::context;

    const auto vertexCode = readShader("shaders/cylinder.vert.spv");
    const auto fragmentCode = readShader("shaders/cylinder.frag.spv");
    const auto shadowVertexCode = readShader("shaders/shadow.vert.spv");

    if (vertexCode.empty() || fragmentCode.empty() || shadowVertexCode.empty()) {
        std::cerr << "Shader files missing. Compile cylinder.vert, cylinder.frag and shadow.vert.\n";
        return false;
    }

    VkShaderModule vertexShader = createShaderModule(vertexCode);
    VkShaderModule fragmentShader = createShaderModule(fragmentCode);

    if (vertexShader == VK_NULL_HANDLE ||
        fragmentShader == VK_NULL_HANDLE) {
        if (vertexShader != VK_NULL_HANDLE) {
            vkDestroyShaderModule(context.device, vertexShader, nullptr);
        }
        if (fragmentShader != VK_NULL_HANDLE) {
            vkDestroyShaderModule(context.device, fragmentShader, nullptr);
        }
        return false;
    }

    // Set 0 is scene data; set 1 is one material-specific descriptor set.
    const VkDescriptorSetLayout setLayouts[2] = {sceneSetLayout, modelSetLayout};
    VkPushConstantRange pushRange{};
    pushRange.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    pushRange.offset = 0;
    pushRange.size = sizeof(SamplingPushConstants);

    VkPipelineLayoutCreateInfo layoutInfo{};
    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 2;
    layoutInfo.pSetLayouts = setLayouts;
    layoutInfo.pushConstantRangeCount = 1;
    layoutInfo.pPushConstantRanges = &pushRange;

    if (vkCreatePipelineLayout(
            context.device,
            &layoutInfo,
            nullptr,
            &pipelineLayout) != VK_SUCCESS) {
        vkDestroyShaderModule(context.device, vertexShader, nullptr);
        vkDestroyShaderModule(context.device, fragmentShader, nullptr);
        return false;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};

    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertexShader;
    stages[0].pName = "main";

    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fragmentShader;
    stages[1].pName = "main";

    VkVertexInputBindingDescription binding{};
    binding.binding = 0;
    binding.stride = sizeof(Vertex);
    binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

    std::array<VkVertexInputAttributeDescription, 3> attributes{};

    attributes[0].location = 0;
    attributes[0].binding = 0;
    attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[0].offset = offsetof(Vertex, position);

    attributes[1].location = 1;
    attributes[1].binding = 0;
    attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
    attributes[1].offset = offsetof(Vertex, normal);

    attributes[2].location = 2;
    attributes[2].binding = 0;
    attributes[2].format = VK_FORMAT_R32G32_SFLOAT;
    attributes[2].offset = offsetof(Vertex, uv);

    VkPipelineVertexInputStateCreateInfo vertexInput{};
    vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vertexInput.vertexBindingDescriptionCount = 1;
    vertexInput.pVertexBindingDescriptions = &binding;
    vertexInput.vertexAttributeDescriptionCount =
        static_cast<uint32_t>(attributes.size());
    vertexInput.pVertexAttributeDescriptions = attributes.data();

    VkPipelineInputAssemblyStateCreateInfo assembly{};
    assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

    VkPipelineViewportStateCreateInfo viewportState{};
    viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewportState.viewportCount = 1;
    viewportState.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo raster{};
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    raster.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo multisample{};
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo depth{};
    depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    depth.depthTestEnable = VK_TRUE;
    depth.depthWriteEnable = VK_TRUE;
    depth.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    depth.minDepthBounds = 0.0f;
    depth.maxDepthBounds = 1.0f;

    VkPipelineColorBlendAttachmentState blendAttachment{};
    blendAttachment.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT |
        VK_COLOR_COMPONENT_G_BIT |
        VK_COLOR_COMPONENT_B_BIT |
        VK_COLOR_COMPONENT_A_BIT;

    VkPipelineColorBlendStateCreateInfo blend{};
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = 1;
    blend.pAttachments = &blendAttachment;

    const VkDynamicState dynamicStates[] = {
        VK_DYNAMIC_STATE_VIEWPORT,
        VK_DYNAMIC_STATE_SCISSOR
    };

    VkPipelineDynamicStateCreateInfo dynamic{};
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = dynamicStates;

    VkGraphicsPipelineCreateInfo pipelineInfo{};
    pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    pipelineInfo.stageCount = 2;
    pipelineInfo.pStages = stages;
    pipelineInfo.pVertexInputState = &vertexInput;
    pipelineInfo.pInputAssemblyState = &assembly;
    pipelineInfo.pViewportState = &viewportState;
    pipelineInfo.pRasterizationState = &raster;
    pipelineInfo.pMultisampleState = &multisample;
    pipelineInfo.pDepthStencilState = &depth;
    pipelineInfo.pColorBlendState = &blend;
    pipelineInfo.pDynamicState = &dynamic;
    pipelineInfo.layout = pipelineLayout;
    pipelineInfo.renderPass = context.render_pass;
    pipelineInfo.subpass = 0;

    const VkResult result = vkCreateGraphicsPipelines(
        context.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline
    );

    vkDestroyShaderModule(context.device, vertexShader, nullptr);
    vkDestroyShaderModule(context.device, fragmentShader, nullptr);

    if (result != VK_SUCCESS) {
        std::cerr << "Failed to create graphics pipeline\n";
        return false;
    }

    if (!createShadowPipeline(shadowVertexCode)) {
        return false;
    }

    return true;
}

// Safe to call several times / after a partial initialization.
void destroyResources() {
    auto& context = graphics::internal::context;

    if (context.device == VK_NULL_HANDLE) {
        return;
    }

    vkDeviceWaitIdle(context.device);

    if (pipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(context.device, pipeline, nullptr);
        pipeline = VK_NULL_HANDLE;
    }
    if (shadowPipeline != VK_NULL_HANDLE) {
        vkDestroyPipeline(context.device, shadowPipeline, nullptr);
        shadowPipeline = VK_NULL_HANDLE;
    }

    if (pipelineLayout != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(context.device, pipelineLayout, nullptr);
        pipelineLayout = VK_NULL_HANDLE;
    }

    if (descriptorPool != VK_NULL_HANDLE) {
        vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
        descriptorPool = VK_NULL_HANDLE;
    }

    if (sceneSetLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(context.device, sceneSetLayout, nullptr);
        sceneSetLayout = VK_NULL_HANDLE;
    }

    if (modelSetLayout != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(context.device, modelSetLayout, nullptr);
        modelSetLayout = VK_NULL_HANDLE;
    }

    sceneSet = VK_NULL_HANDLE;
    for (auto& set : modelSets) {
        set = VK_NULL_HANDLE;
    }

    destroyBuffer(vertexBuffer);
    destroyBuffer(indexBuffer);
    destroyBuffer(sceneBuffer);
    destroyBuffer(pointLightBuffer);
    destroyBuffer(spotLightBuffer);
    destroyBuffer(modelBuffer);

    if (shadowSampler != VK_NULL_HANDLE) {
        vkDestroySampler(context.device, shadowSampler, nullptr);
        shadowSampler = VK_NULL_HANDLE;
    }
    if (shadowImageView != VK_NULL_HANDLE) {
        vkDestroyImageView(context.device, shadowImageView, nullptr);
        shadowImageView = VK_NULL_HANDLE;
    }
    if (shadowImage != VK_NULL_HANDLE) {
        vmaDestroyImage(context.allocator, shadowImage, shadowImageAllocation);
        shadowImage = VK_NULL_HANDLE;
        shadowImageAllocation = nullptr;
    }
    shadowImageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    shadowDepthFormat = VK_FORMAT_UNDEFINED;

    for (auto& texture : textures) {
        if (texture.sampler != VK_NULL_HANDLE) vkDestroySampler(context.device, texture.sampler, nullptr);
        if (texture.view != VK_NULL_HANDLE) vkDestroyImageView(context.device, texture.view, nullptr);
        if (texture.image != VK_NULL_HANDLE) vmaDestroyImage(context.allocator, texture.image, texture.allocation);
        texture = Texture{};
    }
    textures.clear();
    modelSets.clear();
    modelUniformStride = 0;
}



void fillMaterial(ModelUniform& uniform, const Material& material) {
    for (int i = 0; i < 3; ++i) {
        uniform.albedo[i] = material.albedo[i];
        uniform.specular[i] = material.specular[i];
    }
    uniform.albedo[3] = 1.0f;
    uniform.specular[3] = std::max(material.shininess, 1.0f);
}

void uploadSceneData(const Mat4& viewProj, const Mat4& lightViewProj) {
    // ---- scene uniform
    SceneUniform scene{};

    std::memcpy(scene.viewProj, viewProj.m, sizeof(scene.viewProj));
    std::memcpy(scene.lightViewProj, lightViewProj.m, sizeof(scene.lightViewProj));

    for (int i = 0; i < 3; ++i) {
        scene.cameraPos[i] = cameraPosition[i];
        scene.ambient[i] = ambientColor[i] * ambientIntensity;
    }
    scene.cameraPos[3] = 1.0f;

    const Vec3 dir = normalizeOr(toVec3(directionalDirection), {0.0f, -1.0f, 0.0f});
    scene.dirDirection[0] = dir.x;
    scene.dirDirection[1] = dir.y;
    scene.dirDirection[2] = dir.z;

    const float dirScale = directionalEnabled ? directionalIntensity : 0.0f;
    for (int i = 0; i < 3; ++i) {
        scene.dirColor[i] = directionalColor[i] * dirScale;
    }

    // ---- point lights (storage buffer)
    std::vector<PointLightGpu> points;
    points.reserve(pointLights.size());

    for (const auto& light : pointLights) {
        if (points.size() >= MAX_POINT_LIGHTS) {
            break;
        }

        PointLightGpu gpu{};
        for (int i = 0; i < 3; ++i) {
            gpu.position[i] = light.position[i];
            gpu.color[i] = light.color[i];
        }
        gpu.color[3] = light.intensity;
        points.push_back(gpu);
    }

    // ---- spot lights (storage buffer)
    std::vector<SpotLightGpu> spots;
    spots.reserve(spotLights.size());

    for (const auto& light : spotLights) {
        if (spots.size() >= MAX_SPOT_LIGHTS) {
            break;
        }

        SpotLightGpu gpu{};
        const Vec3 direction =
            normalizeOr(toVec3(light.direction), {0.0f, -1.0f, 0.0f});

        for (int i = 0; i < 3; ++i) {
            gpu.position[i] = light.position[i];
            gpu.color[i] = light.color[i];
        }
        gpu.direction[0] = direction.x;
        gpu.direction[1] = direction.y;
        gpu.direction[2] = direction.z;
        gpu.color[3] = light.intensity;

        // The outer angle can never be smaller than the inner one.
        const float outer = std::max(light.outerAngle, light.innerAngle);
        gpu.cone[0] = std::cos(toRadians(light.innerAngle));
        gpu.cone[1] = std::cos(toRadians(outer));

        spots.push_back(gpu);
    }

    scene.counts[0] = static_cast<uint32_t>(points.size());
    scene.counts[1] = static_cast<uint32_t>(spots.size());

    uploadBuffer(sceneBuffer, &scene, sizeof(scene));
    uploadBuffer(pointLightBuffer, points.data(), points.size() * sizeof(PointLightGpu));
    uploadBuffer(spotLightBuffer, spots.data(), spots.size() * sizeof(SpotLightGpu));
}

void uploadModelData() {
    if (modelBuffer.mapped == nullptr || modelUniformStride == 0) return;

    ModelUniform cylinder{};
    const Mat4 cylinderModel = makeCylinderModel();
    std::memcpy(cylinder.model, cylinderModel.m, sizeof(cylinder.model));
    fillMaterial(cylinder, cylinderMaterial);

    ModelUniform floorUniform{};
    const Mat4 floorModel = identity();
    std::memcpy(floorUniform.model, floorModel.m, sizeof(floorUniform.model));
    fillMaterial(floorUniform, floorMaterial);

    auto* destination = static_cast<uint8_t*>(modelBuffer.mapped);
    std::memset(destination, 0, static_cast<size_t>(modelUniformStride * MODEL_COUNT));
    std::memcpy(destination + modelUniformStride * 0, &cylinder, sizeof(cylinder));
    std::memcpy(destination + modelUniformStride * 1, &floorUniform, sizeof(floorUniform));
    vmaFlushAllocation(graphics::internal::context.allocator, modelBuffer.allocation,
                       0, modelUniformStride * MODEL_COUNT);
}

// =============================================================== UI

void textureCombo(const char* label, int& selectedIndex) {
    if (textures.empty()) return;
    std::vector<const char*> names;
    names.reserve(textures.size());
    for (const auto& texture : textures) names.push_back(texture.name.c_str());
    selectedIndex = std::clamp(selectedIndex, 0, static_cast<int>(textures.size()) - 1);
    ImGui::Combo(label, &selectedIndex, names.data(), static_cast<int>(names.size()));
}

void materialUi(const char* label, Material& material) {
    if (ImGui::TreeNodeEx(label, ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::ColorEdit3("Albedo", material.albedo);
        ImGui::ColorEdit3("Specular color", material.specular);
        ImGui::SliderFloat("Shininess", &material.shininess, 1.0f, 256.0f, "%.1f");
        ImGui::TreePop();
    }
}

void cameraUi() {
    ImGui::DragFloat3("Position##CameraPosition", cameraPosition, 0.05f);
    ImGui::SliderFloat("Yaw", &cameraYaw, -180.0f, 180.0f, "%.1f deg");
    ImGui::SliderFloat("Pitch", &cameraPitch, -89.0f, 89.0f, "%.1f deg");
    ImGui::SliderFloat("Field of view", &cameraFov, 20.0f, 120.0f, "%.1f deg");
    ImGui::SliderFloat("Move speed", &cameraSpeed, 0.5f, 20.0f, "%.1f");
    ImGui::TextDisabled("WASD + Q/E move, hold Shift to speed up,");
    ImGui::TextDisabled("hold right mouse button to look around.");

    if (ImGui::Button("Reset camera")) {
        cameraPosition[0] = 0.0f;
        cameraPosition[1] = 3.5f;
        cameraPosition[2] = 8.0f;
        cameraYaw = 0.0f;
        cameraPitch = -18.0f;
        cameraFov = 50.0f;
    }
}

void lightingUi() {
    ImGui::ColorEdit3("Ambient color", ambientColor);
    ImGui::SliderFloat("Ambient intensity", &ambientIntensity, 0.0f, 2.0f, "%.2f");
    ImGui::Separator();
    ImGui::Checkbox("Directional light enabled", &directionalEnabled);
    ImGui::DragFloat3("Light direction", directionalDirection, 0.01f, -1.0f, 1.0f);
    ImGui::ColorEdit3("Light color", directionalColor);
    ImGui::SliderFloat("Light intensity", &directionalIntensity, 0.0f, 5.0f, "%.2f");
}

void pointLightsUi() {
    ImGui::Text("Point lights: %d / %u", static_cast<int>(pointLights.size()), MAX_POINT_LIGHTS);

    int removeIndex = -1;

    // Separate the IDs of point-light widgets from spot-light widgets.
    ImGui::PushID("PointLights");

    for (size_t i = 0; i < pointLights.size(); ++i) {
        auto& light = pointLights[i];

        ImGui::PushID(static_cast<int>(i));

        if (ImGui::TreeNodeEx("light", ImGuiTreeNodeFlags_DefaultOpen,
                              "Point light %d", static_cast<int>(i) + 1)) {
            ImGui::DragFloat3("Position", light.position, 0.05f);
            ImGui::ColorEdit3("Color", light.color);
            ImGui::DragFloat("Intensity", &light.intensity, 0.1f, 0.0f, 1000.0f, "%.1f");

            if (ImGui::Button("Remove")) {
                removeIndex = static_cast<int>(i);
            }

            ImGui::TreePop();
        }

        ImGui::PopID();
    }

    ImGui::PopID();

    if (removeIndex >= 0) {
        pointLights.erase(pointLights.begin() + removeIndex);
    }

    if (pointLights.size() < MAX_POINT_LIGHTS && ImGui::Button("Add point light")) {
        pointLights.push_back(makeDefaultPointLight());
    }
}

void spotLightsUi() {
    ImGui::Text("Spot lights: %d / %u", static_cast<int>(spotLights.size()), MAX_SPOT_LIGHTS);

    int removeIndex = -1;

    // Separate the IDs of spot-light widgets from point-light widgets.
    ImGui::PushID("SpotLights");

    for (size_t i = 0; i < spotLights.size(); ++i) {
        auto& light = spotLights[i];

        ImGui::PushID(static_cast<int>(i));

        if (ImGui::TreeNodeEx("light", ImGuiTreeNodeFlags_DefaultOpen,
                              "Spot light %d", static_cast<int>(i) + 1)) {
            ImGui::DragFloat3("Position", light.position, 0.05f);
            ImGui::DragFloat3("Direction", light.direction, 0.01f, -1.0f, 1.0f);
            ImGui::ColorEdit3("Color", light.color);
            ImGui::DragFloat("Intensity", &light.intensity, 0.1f, 0.0f, 2000.0f, "%.1f");
            ImGui::SliderFloat("Inner angle", &light.innerAngle, 0.0f, 89.0f, "%.1f deg");
            ImGui::SliderFloat("Outer angle", &light.outerAngle, 1.0f, 90.0f, "%.1f deg");

            // Outer angle must not be smaller than the inner one.
            if (light.innerAngle > light.outerAngle) {
                light.innerAngle = light.outerAngle;
            }

            if (ImGui::Button("Remove")) {
                removeIndex = static_cast<int>(i);
            }

            ImGui::TreePop();
        }

        ImGui::PopID();
    }

    ImGui::PopID();

    if (removeIndex >= 0) {
        spotLights.erase(spotLights.begin() + removeIndex);
    }

    if (spotLights.size() < MAX_SPOT_LIGHTS && ImGui::Button("Add spot light")) {
        spotLights.push_back(makeDefaultSpotLight());
    }
}

void cylinderUi() {
    ImGui::DragFloat3("Position##CylinderPosition", cylinderPosition, 0.05f);
    ImGui::SliderFloat("Rotation X", &cylinderRotation[0], -180.0f, 180.0f, "%.1f deg");
    ImGui::SliderFloat("Rotation Y", &cylinderRotation[1], -180.0f, 180.0f, "%.1f deg");
    ImGui::SliderFloat("Rotation Z", &cylinderRotation[2], -180.0f, 180.0f, "%.1f deg");
    ImGui::SliderFloat("Scale", &cylinderScale, 0.3f, 2.0f, "%.2f");
    ImGui::Checkbox("Auto rotate (Y)", &autoRotate);
    ImGui::SliderFloat("Rotation speed", &rotationSpeed, 0.0f, 120.0f, "%.1f deg/s");
    textureCombo("Albedo texture", cylinderTextureIndex);
    materialUi("Cylinder material", cylinderMaterial);
    ImGui::Separator();
    ImGui::Checkbox("Animated multi-sampling", &advancedSamplingEnabled);
    ImGui::SliderFloat("UV scale", &advancedUvScale, 0.5f, 8.0f, "%.2f");
    ImGui::ColorEdit3("Sampling tint", advancedTint);
}

void updateCamera(float delta) {
    ImGuiIO& io = ImGui::GetIO();

    // Look around: hold the right mouse button outside of ImGui windows.
    if (!io.WantCaptureMouse && ImGui::IsMouseDown(ImGuiMouseButton_Right)) {
        cameraYaw += io.MouseDelta.x * 0.15f;
        cameraPitch -= io.MouseDelta.y * 0.15f;
    }

    cameraPitch = std::clamp(cameraPitch, -89.0f, 89.0f);

    if (cameraYaw > 180.0f) cameraYaw -= 360.0f;
    if (cameraYaw < -180.0f) cameraYaw += 360.0f;

    // Move: WASD + Q/E.
    if (!io.WantCaptureKeyboard) {
        float speed = cameraSpeed * delta;
        if (ImGui::IsKeyDown(ImGuiKey_LeftShift)) {
            speed *= 3.0f;
        }

        const Vec3 forward = cameraForward();
        const Vec3 right = cameraRight();
        const Vec3 worldUp{0.0f, 1.0f, 0.0f};

        Vec3 position = toVec3(cameraPosition);

        if (ImGui::IsKeyDown(ImGuiKey_W)) position = position + forward * speed;
        if (ImGui::IsKeyDown(ImGuiKey_S)) position = position - forward * speed;
        if (ImGui::IsKeyDown(ImGuiKey_D)) position = position + right * speed;
        if (ImGui::IsKeyDown(ImGuiKey_A)) position = position - right * speed;
        if (ImGui::IsKeyDown(ImGuiKey_E)) position = position + worldUp * speed;
        if (ImGui::IsKeyDown(ImGuiKey_Q)) position = position - worldUp * speed;

        cameraPosition[0] = position.x;
        cameraPosition[1] = position.y;
        cameraPosition[2] = position.z;
    }
}

} // namespace

// =============================================================== public API

bool initialize() {
    resetScene();
    createGeometry();

    if (!createBuffers() || !loadTextures() || !createShadowMapResources() ||
        !createDescriptors() || !createPipeline()) {
        destroyResources();
        return false;
    }

    return true;
}

void shutdown() {
    destroyResources();
}

void update(double time) {
    float delta = 0.0f;
    if (previousTime >= 0.0) {
        delta = static_cast<float>(time - previousTime);
        delta = std::clamp(delta, 0.0f, 0.1f);
    }
    previousTime = time;

    updateCamera(delta);
    animationTime = static_cast<float>(time);

    ImGui::SetNextWindowSize(ImVec2(440.0f, 720.0f), ImGuiCond_FirstUseEver);
    ImGui::Begin("Lab 4 - Shadow mapping (Cylinder)");

    if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        cameraUi();
    }

    if (ImGui::CollapsingHeader("Ambient and directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
        lightingUi();
    }

    if (ImGui::CollapsingHeader("Shadow mapping", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::SliderFloat("Orthographic projection size", &shadowProjectionSize,
                           8.0f, 60.0f, "%.1f world units");
        ImGui::SliderFloat("Depth bias", &shadowDepthBias, 0.0f, 4.0f, "%.2f");
        ImGui::TextDisabled("The shadow map is regenerated every frame.");
    }

    if (ImGui::CollapsingHeader("Point lights", ImGuiTreeNodeFlags_DefaultOpen)) {
        pointLightsUi();
    }

    if (ImGui::CollapsingHeader("Spot lights", ImGuiTreeNodeFlags_DefaultOpen)) {
        spotLightsUi();
    }

    if (ImGui::CollapsingHeader("Cylinder", ImGuiTreeNodeFlags_DefaultOpen)) {
        cylinderUi();
    }

    if (ImGui::CollapsingHeader("Floor")) {
        textureCombo("Albedo texture##floor", floorTextureIndex);
        materialUi("Floor material", floorMaterial);
    }

    ImGui::Separator();
    if (ImGui::Button("Reset whole scene")) {
        resetScene();
    }

    ImGui::End();

    if (autoRotate) {
        cylinderRotation[1] += delta * rotationSpeed;
        if (cylinderRotation[1] > 180.0f) cylinderRotation[1] -= 360.0f;
    }
}

void render(const graphics::internal::FrameData& fd) {
    auto& context = graphics::internal::context;
    if (pipeline == VK_NULL_HANDLE || shadowPipeline == VK_NULL_HANDLE ||
        shadowImageView == VK_NULL_HANDLE || shadowSampler == VK_NULL_HANDLE ||
        vertexBuffer.buffer == VK_NULL_HANDLE || indexBuffer.buffer == VK_NULL_HANDLE ||
        fd.command_buffer == VK_NULL_HANDLE || context.swapchain_extent.width == 0 ||
        context.swapchain_extent.height == 0 || sceneSet == VK_NULL_HANDLE || modelSets.empty()) {
        return;
    }

    VkCommandBuffer cmd = fd.command_buffer;
    const float aspect = static_cast<float>(context.swapchain_extent.width) /
                         static_cast<float>(context.swapchain_extent.height);
    const Vec3 eye = toVec3(cameraPosition);
    const Mat4 view = makeLookAt(eye, eye + cameraForward(), {0.0f, 1.0f, 0.0f});
    const Mat4 projection = makePerspective(cameraFov, aspect, 0.1f, 100.0f);
    const Mat4 viewProj = multiply(projection, view);
    const Mat4 lightViewProj = makeDirectionalLightViewProj();
    uploadSceneData(viewProj, lightViewProj);
    uploadModelData();

    if (vkResetCommandBuffer(cmd, 0) != VK_SUCCESS) return;
    VkCommandBufferBeginInfo begin{};
    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vkBeginCommandBuffer(cmd, &begin) != VK_SUCCESS) return;

    // Transition the shadow image from its previous sampled state (or UNDEFINED)
    // into depth-attachment layout for this frame's off-screen pass.
    VkImageMemoryBarrier shadowToDepth{};
    shadowToDepth.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    shadowToDepth.srcAccessMask = (shadowImageLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
        ? VK_ACCESS_SHADER_READ_BIT : 0;
    shadowToDepth.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    shadowToDepth.oldLayout = shadowImageLayout;
    shadowToDepth.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    shadowToDepth.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    shadowToDepth.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    shadowToDepth.image = shadowImage;
    shadowToDepth.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    shadowToDepth.subresourceRange.baseMipLevel = 0;
    shadowToDepth.subresourceRange.levelCount = 1;
    shadowToDepth.subresourceRange.baseArrayLayer = 0;
    shadowToDepth.subresourceRange.layerCount = 1;
    const VkPipelineStageFlags shadowSourceStage =
        (shadowImageLayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
            ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    vkCmdPipelineBarrier(cmd, shadowSourceStage,
                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &shadowToDepth);

    // PASS 1: render the scene from the directional light into the depth texture.
    VkRenderingAttachmentInfo shadowDepthAttachment{};
    shadowDepthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    shadowDepthAttachment.imageView = shadowImageView;
    shadowDepthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    shadowDepthAttachment.resolveMode = VK_RESOLVE_MODE_NONE;
    shadowDepthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    shadowDepthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    shadowDepthAttachment.clearValue.depthStencil = {1.0f, 0};

    VkRenderingInfo shadowRenderingInfo{};
    shadowRenderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    shadowRenderingInfo.renderArea.offset = {0, 0};
    shadowRenderingInfo.renderArea.extent = {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE};
    shadowRenderingInfo.layerCount = 1;
    shadowRenderingInfo.colorAttachmentCount = 0;
    shadowRenderingInfo.pDepthAttachment = &shadowDepthAttachment;

    vkCmdBeginRendering(cmd, &shadowRenderingInfo);

    VkViewport shadowViewport{};
    shadowViewport.x = 0.0f;
    shadowViewport.y = 0.0f;
    shadowViewport.width = static_cast<float>(SHADOW_MAP_SIZE);
    shadowViewport.height = static_cast<float>(SHADOW_MAP_SIZE);
    shadowViewport.minDepth = 0.0f;
    shadowViewport.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &shadowViewport);
    VkRect2D shadowScissor{};
    shadowScissor.offset = {0, 0};
    shadowScissor.extent = {SHADOW_MAP_SIZE, SHADOW_MAP_SIZE};
    vkCmdSetScissor(cmd, 0, 1, &shadowScissor);
    vkCmdSetDepthBias(cmd, shadowDepthBias, 0.0f, shadowDepthBias);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);
    const VkDeviceSize vertexOffset = 0;
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertexBuffer.buffer, &vertexOffset);
    vkCmdBindIndexBuffer(cmd, indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                            0, 1, &sceneSet, 0, nullptr);

    for (uint32_t i = 0; i < MODEL_COUNT; ++i) {
        const int chosenTexture = (i == 0) ? cylinderTextureIndex : floorTextureIndex;
        const uint32_t textureIndex = static_cast<uint32_t>(std::clamp(
            chosenTexture, 0, static_cast<int>(modelSets.size()) - 1));
        const uint32_t dynamicOffset = static_cast<uint32_t>(modelUniformStride * i);
        const VkDescriptorSet materialSet = modelSets[textureIndex];
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                1, 1, &materialSet, 1, &dynamicOffset);
        vkCmdDrawIndexed(cmd, drawRanges[i].indexCount, 1, drawRanges[i].firstIndex, 0, 0);
    }
    vkCmdEndRendering(cmd);

    // Make the newly rendered depth values visible to sampler2DShadow in the main pass.
    VkImageMemoryBarrier shadowToSample{};
    shadowToSample.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    shadowToSample.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    shadowToSample.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    shadowToSample.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    shadowToSample.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    shadowToSample.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    shadowToSample.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    shadowToSample.image = shadowImage;
    shadowToSample.subresourceRange = shadowToDepth.subresourceRange;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                         VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, 1, &shadowToSample);
    shadowImageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;

    // PASS 2: render the visible scene with the original graphics pipeline and shadow lookup.
    std::array<VkClearValue, 2> clearValues{};
    clearValues[0].color = {{0.04f, 0.05f, 0.08f, 1.0f}};
    clearValues[1].depthStencil = {1.0f, 0};
    VkRenderPassBeginInfo renderPassInfo{};
    renderPassInfo.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    renderPassInfo.renderPass = context.render_pass;
    renderPassInfo.framebuffer = fd.framebuffer;
    renderPassInfo.renderArea.offset = {0, 0};
    renderPassInfo.renderArea.extent = context.swapchain_extent;
    renderPassInfo.clearValueCount = static_cast<uint32_t>(clearValues.size());
    renderPassInfo.pClearValues = clearValues.data();
    vkCmdBeginRenderPass(cmd, &renderPassInfo, VK_SUBPASS_CONTENTS_INLINE);

    VkViewport viewport{};
    viewport.width = static_cast<float>(context.swapchain_extent.width);
    viewport.height = static_cast<float>(context.swapchain_extent.height);
    viewport.minDepth = 0.0f;
    viewport.maxDepth = 1.0f;
    vkCmdSetViewport(cmd, 0, 1, &viewport);
    VkRect2D scissor{};
    scissor.extent = context.swapchain_extent;
    vkCmdSetScissor(cmd, 0, 1, &scissor);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdBindVertexBuffers(cmd, 0, 1, &vertexBuffer.buffer, &vertexOffset);
    vkCmdBindIndexBuffer(cmd, indexBuffer.buffer, 0, VK_INDEX_TYPE_UINT32);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                            0, 1, &sceneSet, 0, nullptr);

    for (uint32_t i = 0; i < MODEL_COUNT; ++i) {
        const int chosenTexture = (i == 0) ? cylinderTextureIndex : floorTextureIndex;
        const uint32_t textureIndex = static_cast<uint32_t>(std::clamp(
            chosenTexture, 0, static_cast<int>(modelSets.size()) - 1));
        const uint32_t dynamicOffset = static_cast<uint32_t>(modelUniformStride * i);
        const VkDescriptorSet materialSet = modelSets[textureIndex];
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout,
                                1, 1, &materialSet, 1, &dynamicOffset);

        SamplingPushConstants push{};
        push.time = animationTime;
        push.uvScale = advancedUvScale;
        std::memcpy(push.tint, advancedTint, sizeof(push.tint));
        push.advancedEnabled = (i == 0 && advancedSamplingEnabled) ? 1u : 0u;
        vkCmdPushConstants(cmd, pipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(push), &push);
        vkCmdDrawIndexed(cmd, drawRanges[i].indexCount, 1, drawRanges[i].firstIndex, 0, 0);
    }

    vkCmdEndRenderPass(cmd);
    vkEndCommandBuffer(cmd);
}

} // namespace application