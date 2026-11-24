#include "application.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

#define GLM_FORCE_RADIANS
#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <imgui.h>

namespace application {

namespace {

constexpr int kMaxLights = 16;
constexpr int kModelCount = 3;
constexpr uint32_t kIndexCount = 60;
constexpr uint32_t kFloorIndexCount = 6;
constexpr uint32_t kShadowSize = 2048;

struct Vertex {
	float position[3];
	float normal[3];
	float color[3];
	float uv[2];
};

struct PushConstants {
	float time;
	int32_t fancy;
	float uv_scale;
	float modulation;
};

struct Texture {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
};

struct SceneUniforms {
	glm::mat4 view_projection;
	glm::vec4 camera_position;
	glm::vec4 ambient;
	glm::vec4 directional_direction;
	glm::vec4 directional_color;
	glm::ivec4 light_counts;
	glm::mat4 light_view_projection;
};

struct ModelUniforms {
	glm::mat4 model;
	glm::vec4 albedo;
	glm::vec4 specular;
};

struct GpuPointLight {
	glm::vec4 position;
	glm::vec4 color;
};

struct GpuSpotLight {
	glm::vec4 position;
	glm::vec4 direction;
	glm::vec4 color;
	glm::vec4 angles;
};

struct PointLight {
	glm::vec3 position = {2.0f, 2.2f, 1.5f};
	glm::vec3 color = {1.0f, 0.82f, 0.55f};
	float intensity = 14.0f;
};

struct SpotLight {
	glm::vec3 position = {-2.2f, 3.4f, 1.2f};
	glm::vec3 direction = {0.35f, -1.0f, -0.15f};
	glm::vec3 color = {0.55f, 0.75f, 1.0f};
	float intensity = 28.0f;
	float inner_degrees = 12.0f;
	float outer_degrees = 24.0f;
};

struct AllocatedBuffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	void* mapped = nullptr;
};

AllocatedBuffer vertex_buffer;
AllocatedBuffer index_buffer;
AllocatedBuffer floor_vertex_buffer;
AllocatedBuffer floor_index_buffer;
AllocatedBuffer scene_buffer;
AllocatedBuffer point_buffer;
AllocatedBuffer spot_buffer;
AllocatedBuffer model_buffer;
VkDeviceSize model_stride = 256;

VkDescriptorSetLayout scene_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout model_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet scene_set = VK_NULL_HANDLE;
VkDescriptorSet material_sets[3] = {VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE};
VkSampler texture_sampler = VK_NULL_HANDLE;
Texture textures[3];
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;
VkPipeline shadow_pipeline = VK_NULL_HANDLE;
VkImage shadow_image = VK_NULL_HANDLE;
VmaAllocation shadow_allocation = VK_NULL_HANDLE;
VkImageView shadow_view = VK_NULL_HANDLE;
VkSampler shadow_sampler = VK_NULL_HANDLE;
VkImageLayout shadow_layout = VK_IMAGE_LAYOUT_UNDEFINED;

int projection_mode = 0;
float fov_degrees = 45.0f;
float ortho_half_height = 4.2f;
glm::vec3 camera_position(0.0f, 5.2f, 13.5f);
float camera_yaw = 180.0f;
float camera_pitch = -19.0f;

glm::vec3 ambient(0.08f, 0.08f, 0.10f);
glm::vec3 sun_direction(-0.45f, -1.0f, -0.35f);
glm::vec3 sun_color(1.0f, 0.96f, 0.90f);
float sun_intensity = 1.1f;
float shadow_extent = 8.0f;
float shadow_bias_constant = 1.5f;
float shadow_bias_slope = 1.75f;
float floor_height = -1.05f;

glm::vec3 position(0.0f, 0.15f, 0.0f);
glm::vec3 rotation(0.0f);
glm::vec3 scale(1.0f);
glm::vec3 albedo(1.0f);
glm::vec3 specular(0.85f, 0.85f, 0.85f);
float shininess = 48.0f;

bool animation_playing = true;
float animation_speed = 0.85f;
float trajectory_radius = 1.45f;
float trajectory_amplitude = 0.45f;
float spin_degrees_per_second = 48.0f;
double animation_time = 1.15;
double previous_time = -1.0;

glm::vec3 second_albedo(0.75f, 0.85f, 1.0f);
glm::vec3 second_specular(1.0f, 1.0f, 1.0f);
float second_shininess = 24.0f;
int texture_index = 0;
int second_texture_index = 1;
bool second_fancy = true;
float fancy_uv_scale = 2.4f;
float fancy_modulation = 1.35f;
double app_time = 0.0;
float orbit_radius = 2.7f;
float orbit_speed = 0.55f;
float second_scale = 0.46f;

std::vector<PointLight> point_lights{PointLight{}};
std::vector<SpotLight> spot_lights{SpotLight{}};

void destroyBuffer(AllocatedBuffer& buffer) {
	if (buffer.buffer == VK_NULL_HANDLE) {
		return;
	}
	vmaDestroyBuffer(graphics::internal::context.allocator, buffer.buffer, buffer.allocation);
	buffer = {};
}

void destroyResources() {
	auto& context = graphics::internal::context;
	if (context.device == VK_NULL_HANDLE) {
		return;
	}
	vkDeviceWaitIdle(context.device);
	if (shadow_pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, shadow_pipeline, nullptr);
		shadow_pipeline = VK_NULL_HANDLE;
	}
	if (pipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, pipeline, nullptr);
		pipeline = VK_NULL_HANDLE;
	}
	if (pipeline_layout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, pipeline_layout, nullptr);
		pipeline_layout = VK_NULL_HANDLE;
	}
	if (descriptor_pool != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(context.device, descriptor_pool, nullptr);
		descriptor_pool = VK_NULL_HANDLE;
		scene_set = VK_NULL_HANDLE;
		material_sets[0] = VK_NULL_HANDLE;
		material_sets[1] = VK_NULL_HANDLE;
		material_sets[2] = VK_NULL_HANDLE;
	}
	if (model_layout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, model_layout, nullptr);
		model_layout = VK_NULL_HANDLE;
	}
	if (scene_layout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, scene_layout, nullptr);
		scene_layout = VK_NULL_HANDLE;
	}
	if (shadow_sampler != VK_NULL_HANDLE) {
		vkDestroySampler(context.device, shadow_sampler, nullptr);
		shadow_sampler = VK_NULL_HANDLE;
	}
	if (shadow_view != VK_NULL_HANDLE) {
		vkDestroyImageView(context.device, shadow_view, nullptr);
		shadow_view = VK_NULL_HANDLE;
	}
	if (shadow_image != VK_NULL_HANDLE) {
		vmaDestroyImage(context.allocator, shadow_image, shadow_allocation);
		shadow_image = VK_NULL_HANDLE;
		shadow_allocation = VK_NULL_HANDLE;
		shadow_layout = VK_IMAGE_LAYOUT_UNDEFINED;
	}
	if (texture_sampler != VK_NULL_HANDLE) {
		vkDestroySampler(context.device, texture_sampler, nullptr);
		texture_sampler = VK_NULL_HANDLE;
	}
	for (Texture& texture : textures) {
		if (texture.view != VK_NULL_HANDLE) {
			vkDestroyImageView(context.device, texture.view, nullptr);
			texture.view = VK_NULL_HANDLE;
		}
		if (texture.image != VK_NULL_HANDLE) {
			vmaDestroyImage(context.allocator, texture.image, texture.allocation);
			texture.image = VK_NULL_HANDLE;
			texture.allocation = VK_NULL_HANDLE;
		}
	}
	destroyBuffer(model_buffer);
	destroyBuffer(spot_buffer);
	destroyBuffer(point_buffer);
	destroyBuffer(scene_buffer);
	destroyBuffer(index_buffer);
	destroyBuffer(vertex_buffer);
	destroyBuffer(floor_index_buffer);
	destroyBuffer(floor_vertex_buffer);
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VmaAllocationCreateFlags flags,
                  VmaMemoryUsage memory_usage, AllocatedBuffer& out) {
	auto& context = graphics::internal::context;
	const VkBufferCreateInfo buffer_info = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = size,
		.usage = usage,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
	};
	const VmaAllocationCreateInfo allocation_info = {
		.flags = flags,
		.usage = memory_usage,
	};
	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info, &out.buffer, &out.allocation,
	                    nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan buffer\n";
		return false;
	}
	if ((flags & VMA_ALLOCATION_CREATE_MAPPED_BIT) != 0) {
		VmaAllocationInfo info = {};
		vmaGetAllocationInfo(context.allocator, out.allocation, &info);
		out.mapped = info.pMappedData;
	}
	return true;
}

bool uploadBuffer(VkBuffer destination, const void* data, VkDeviceSize size) {
	auto& context = graphics::internal::context;
	AllocatedBuffer staging;
	if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                  VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
	                  VMA_MEMORY_USAGE_AUTO, staging)) {
		return false;
	}
	std::memcpy(staging.mapped, data, static_cast<size_t>(size));
	vmaFlushAllocation(context.allocator, staging.allocation, 0, size);

	const VkCommandPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	VkCommandPool pool = VK_NULL_HANDLE;
	if (vkCreateCommandPool(context.device, &pool_info, nullptr, &pool) != VK_SUCCESS) {
		destroyBuffer(staging);
		std::cerr << "Failed to create Vulkan command pool for buffer upload\n";
		return false;
	}
	const VkCommandBufferAllocateInfo command_buffer_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	VkCommandBuffer command_buffer = VK_NULL_HANDLE;
	if (vkAllocateCommandBuffers(context.device, &command_buffer_info, &command_buffer) != VK_SUCCESS) {
		vkDestroyCommandPool(context.device, pool, nullptr);
		destroyBuffer(staging);
		std::cerr << "Failed to allocate Vulkan command buffer for buffer upload\n";
		return false;
	}
	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(command_buffer, &begin_info);
	const VkBufferCopy region = {.size = size};
	vkCmdCopyBuffer(command_buffer, staging.buffer, destination, 1, &region);
	vkEndCommandBuffer(command_buffer);
	const VkSubmitInfo submit = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &command_buffer,
	};
	vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE);
	vkQueueWaitIdle(context.graphics_queue);
	vkDestroyCommandPool(context.device, pool, nullptr);
	destroyBuffer(staging);
	return true;
}

bool createMesh() {
	const float phi = (1.0f + std::sqrt(5.0f)) * 0.5f;
	const glm::vec3 raw[] = {
		{-1.0f, phi, 0.0f},  {1.0f, phi, 0.0f},  {-1.0f, -phi, 0.0f}, {1.0f, -phi, 0.0f},
		{0.0f, -1.0f, phi},  {0.0f, 1.0f, phi},  {0.0f, -1.0f, -phi}, {0.0f, 1.0f, -phi},
		{phi, 0.0f, -1.0f},  {phi, 0.0f, 1.0f},  {-phi, 0.0f, -1.0f}, {-phi, 0.0f, 1.0f},
	};
	std::array<Vertex, 12> vertices = {};
	for (size_t i = 0; i < vertices.size(); ++i) {
		const glm::vec3 p = glm::normalize(raw[i]);
		const glm::vec3 color = p * 0.5f + glm::vec3(0.5f);
		const float u = std::atan2(p.z, p.x) / (2.0f * 3.14159265f) + 0.5f;
		const float v = std::asin(std::clamp(p.y, -1.0f, 1.0f)) / 3.14159265f + 0.5f;
		vertices[i] = {
			{p.x, p.y, p.z},
			{p.x, p.y, p.z},
			{color.r, color.g, color.b},
			{u, v},
		};
	}
	const std::array<uint16_t, kIndexCount> indices = {
		0, 11, 5,  0, 5, 1,   0, 1, 7,   0, 7, 10,  0, 10, 11,
		1, 5, 9,   5, 11, 4,  11, 10, 2,  10, 7, 6,  7, 1, 8,
		3, 9, 4,   3, 4, 2,   3, 2, 6,   3, 6, 8,   3, 8, 9,
		4, 9, 5,   2, 4, 11,  6, 2, 10,  8, 6, 7,   9, 8, 1,
	};
	if (!createBuffer(sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0,
	                  VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, vertex_buffer)) {
		return false;
	}
	if (!createBuffer(sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0,
	                  VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, index_buffer)) {
		return false;
	}
	return uploadBuffer(vertex_buffer.buffer, vertices.data(), sizeof(vertices)) &&
	       uploadBuffer(index_buffer.buffer, indices.data(), sizeof(indices));
}

bool createFloor() {
	const Vertex vertices[] = {
		{{-8.0f, 0.0f, -8.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0.0f, 0.0f}},
		{{8.0f, 0.0f, -8.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, {4.0f, 0.0f}},
		{{8.0f, 0.0f, 8.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, {4.0f, 4.0f}},
		{{-8.0f, 0.0f, 8.0f}, {0.0f, 1.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, {0.0f, 4.0f}},
	};
	const uint16_t indices[] = {0, 1, 2, 0, 2, 3};
	if (!createBuffer(sizeof(vertices), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0,
	                  VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, floor_vertex_buffer)) {
		return false;
	}
	if (!createBuffer(sizeof(indices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0,
	                  VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, floor_index_buffer)) {
		return false;
	}
	return uploadBuffer(floor_vertex_buffer.buffer, vertices, sizeof(vertices)) &&
	       uploadBuffer(floor_index_buffer.buffer, indices, sizeof(indices));
}

bool createShadowMap() {
	auto& context = graphics::internal::context;
	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_D32_SFLOAT,
		.extent = {kShadowSize, kShadowSize, 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo allocation_info = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
	if (vmaCreateImage(context.allocator, &image_info, &allocation_info, &shadow_image, &shadow_allocation, nullptr) !=
	    VK_SUCCESS) {
		std::cerr << "Failed to create shadow image\n";
		return false;
	}
	shadow_layout = VK_IMAGE_LAYOUT_UNDEFINED;
	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = shadow_image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = VK_FORMAT_D32_SFLOAT,
		.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &shadow_view) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow image view\n";
		return false;
	}
	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
		.compareEnable = VK_TRUE,
		.compareOp = VK_COMPARE_OP_LESS,
		.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
	};
	if (vkCreateSampler(context.device, &sampler_info, nullptr, &shadow_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow sampler\n";
		return false;
	}
	return true;
}

bool loadBmp(const char* path, std::vector<uint8_t>& pixels, int& width, int& height) {
	std::ifstream file(path, std::ios::binary);
	if (!file) {
		std::cerr << "Failed to open " << path << '\n';
		return false;
	}
	uint16_t type = 0;
	uint32_t pixel_offset = 0;
	uint32_t header_size = 0;
	int32_t bmp_width = 0;
	int32_t bmp_height = 0;
	uint16_t planes = 0;
	uint16_t bits = 0;
	uint32_t compression = 0;
	file.read(reinterpret_cast<char*>(&type), 2);
	file.seekg(10);
	file.read(reinterpret_cast<char*>(&pixel_offset), 4);
	file.read(reinterpret_cast<char*>(&header_size), 4);
	file.read(reinterpret_cast<char*>(&bmp_width), 4);
	file.read(reinterpret_cast<char*>(&bmp_height), 4);
	file.read(reinterpret_cast<char*>(&planes), 2);
	file.read(reinterpret_cast<char*>(&bits), 2);
	file.read(reinterpret_cast<char*>(&compression), 4);
	if (!file || type != 0x4D42 || bits != 24 || compression != 0 || bmp_width <= 0 || bmp_height == 0) {
		std::cerr << "Unsupported BMP " << path << '\n';
		return false;
	}
	const bool bottom_up = bmp_height > 0;
	height = std::abs(bmp_height);
	width = bmp_width;
	const int row_stride = (width * 3 + 3) & ~3;
	std::vector<uint8_t> bgr(size_t(row_stride) * size_t(height));
	file.seekg(pixel_offset);
	file.read(reinterpret_cast<char*>(bgr.data()), std::streamsize(bgr.size()));
	if (!file) {
		std::cerr << "Failed to read pixels from " << path << '\n';
		return false;
	}
	pixels.resize(size_t(width) * size_t(height) * 4);
	for (int y = 0; y < height; ++y) {
		const int source_y = bottom_up ? height - 1 - y : y;
		for (int x = 0; x < width; ++x) {
			const uint8_t* src = bgr.data() + size_t(source_y) * size_t(row_stride) + size_t(x) * 3;
			uint8_t* dst = pixels.data() + (size_t(y) * size_t(width) + size_t(x)) * 4;
			dst[0] = src[2];
			dst[1] = src[1];
			dst[2] = src[0];
			dst[3] = 255;
		}
	}
	return true;
}

bool createTexture(const char* path, Texture& texture) {
	auto& context = graphics::internal::context;
	std::vector<uint8_t> pixels;
	int width = 0;
	int height = 0;
	if (!loadBmp(path, pixels, width, height)) {
		return false;
	}
	const VkImageCreateInfo image_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.extent = {uint32_t(width), uint32_t(height), 1},
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
		.sharingMode = VK_SHARING_MODE_EXCLUSIVE,
		.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
	};
	const VmaAllocationCreateInfo allocation_info = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
	if (vmaCreateImage(context.allocator, &image_info, &allocation_info, &texture.image, &texture.allocation, nullptr) !=
	    VK_SUCCESS) {
		std::cerr << "Failed to create texture image\n";
		return false;
	}
	AllocatedBuffer staging;
	const VkDeviceSize size = pixels.size();
	if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	                  VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
	                  VMA_MEMORY_USAGE_AUTO, staging)) {
		return false;
	}
	std::memcpy(staging.mapped, pixels.data(), pixels.size());
	vmaFlushAllocation(context.allocator, staging.allocation, 0, size);

	const VkCommandPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.queueFamilyIndex = context.graphics_queue_index,
	};
	VkCommandPool pool = VK_NULL_HANDLE;
	if (vkCreateCommandPool(context.device, &pool_info, nullptr, &pool) != VK_SUCCESS) {
		destroyBuffer(staging);
		return false;
	}
	const VkCommandBufferAllocateInfo command_buffer_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.commandPool = pool,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	VkCommandBuffer command_buffer = VK_NULL_HANDLE;
	if (vkAllocateCommandBuffers(context.device, &command_buffer_info, &command_buffer) != VK_SUCCESS) {
		vkDestroyCommandPool(context.device, pool, nullptr);
		destroyBuffer(staging);
		return false;
	}
	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(command_buffer, &begin_info);
	const VkImageMemoryBarrier to_transfer = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = 0,
		.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
		.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = texture.image,
		.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
	                     nullptr, 0, nullptr, 1, &to_transfer);
	const VkBufferImageCopy region = {
		.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
		.imageExtent = {uint32_t(width), uint32_t(height), 1},
	};
	vkCmdCopyBufferToImage(command_buffer, staging.buffer, texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
	                       &region);
	const VkImageMemoryBarrier to_shader = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = texture.image,
		.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
	                     nullptr, 0, nullptr, 1, &to_shader);
	vkEndCommandBuffer(command_buffer);
	const VkSubmitInfo submit = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
		.commandBufferCount = 1,
		.pCommandBuffers = &command_buffer,
	};
	vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE);
	vkQueueWaitIdle(context.graphics_queue);
	vkDestroyCommandPool(context.device, pool, nullptr);
	destroyBuffer(staging);

	const VkImageViewCreateInfo view_info = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = texture.image,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_SRGB,
		.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
	};
	if (vkCreateImageView(context.device, &view_info, nullptr, &texture.view) != VK_SUCCESS) {
		std::cerr << "Failed to create texture view\n";
		return false;
	}
	return true;
}

bool createTextures() {
	const char* paths[] = {"textures/checker.bmp", "textures/stripes.bmp", "textures/rings.bmp"};
	for (int i = 0; i < 3; ++i) {
		if (!createTexture(paths[i], textures[i])) {
			return false;
		}
	}
	const VkSamplerCreateInfo sampler_info = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.magFilter = VK_FILTER_LINEAR,
		.minFilter = VK_FILTER_LINEAR,
		.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
	};
	if (vkCreateSampler(graphics::internal::context.device, &sampler_info, nullptr, &texture_sampler) != VK_SUCCESS) {
		std::cerr << "Failed to create texture sampler\n";
		return false;
	}
	return true;
}

bool createDescriptors() {
	auto& context = graphics::internal::context;
	const auto host_flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
	if (!createBuffer(sizeof(SceneUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_flags, VMA_MEMORY_USAGE_AUTO,
	                  scene_buffer)) {
		return false;
	}
	if (!createBuffer(sizeof(GpuPointLight) * kMaxLights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags,
	                  VMA_MEMORY_USAGE_AUTO, point_buffer)) {
		return false;
	}
	if (!createBuffer(sizeof(GpuSpotLight) * kMaxLights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, host_flags,
	                  VMA_MEMORY_USAGE_AUTO, spot_buffer)) {
		return false;
	}
	VkPhysicalDeviceProperties properties = {};
	vkGetPhysicalDeviceProperties(context.physical_device, &properties);
	const VkDeviceSize alignment = std::max<VkDeviceSize>(properties.limits.minUniformBufferOffsetAlignment, 1);
	model_stride = (sizeof(ModelUniforms) + alignment - 1) & ~(alignment - 1);
	if (!createBuffer(model_stride * kModelCount, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, host_flags, VMA_MEMORY_USAGE_AUTO,
	                  model_buffer)) {
		return false;
	}
	if (!createTextures() || !createShadowMap()) {
		return false;
	}

	const VkDescriptorSetLayoutBinding scene_bindings[] = {
		{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
		{1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
		{2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
		{3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
	};
	const VkDescriptorSetLayoutCreateInfo scene_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 4,
		.pBindings = scene_bindings,
	};
	if (vkCreateDescriptorSetLayout(context.device, &scene_info, nullptr, &scene_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create scene descriptor set layout\n";
		return false;
	}

	const VkDescriptorSetLayoutBinding model_bindings[] = {
		{0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
		 nullptr},
		{1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
	};
	const VkDescriptorSetLayoutCreateInfo model_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 2,
		.pBindings = model_bindings,
	};
	if (vkCreateDescriptorSetLayout(context.device, &model_info, nullptr, &model_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create model descriptor set layout\n";
		return false;
	}

	const VkDescriptorPoolSize pool_sizes[] = {
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
		{VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 3},
		{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2},
		{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4},
	};
	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 4,
		.poolSizeCount = 4,
		.pPoolSizes = pool_sizes,
	};
	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor pool\n";
		return false;
	}

	const VkDescriptorSetLayout scene_layouts[] = {scene_layout};
	const VkDescriptorSetAllocateInfo scene_alloc = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 1,
		.pSetLayouts = scene_layouts,
	};
	if (vkAllocateDescriptorSets(context.device, &scene_alloc, &scene_set) != VK_SUCCESS) {
		std::cerr << "Failed to allocate scene descriptor set\n";
		return false;
	}
	const VkDescriptorSetLayout model_layouts[] = {model_layout, model_layout, model_layout};
	const VkDescriptorSetAllocateInfo model_alloc = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 3,
		.pSetLayouts = model_layouts,
	};
	if (vkAllocateDescriptorSets(context.device, &model_alloc, material_sets) != VK_SUCCESS) {
		std::cerr << "Failed to allocate material descriptor sets\n";
		return false;
	}

	const VkDescriptorBufferInfo scene_info_buffer = {scene_buffer.buffer, 0, sizeof(SceneUniforms)};
	const VkDescriptorBufferInfo point_info = {point_buffer.buffer, 0, sizeof(GpuPointLight) * kMaxLights};
	const VkDescriptorBufferInfo spot_info = {spot_buffer.buffer, 0, sizeof(GpuSpotLight) * kMaxLights};
	const VkDescriptorBufferInfo model_info_buffer = {model_buffer.buffer, 0, sizeof(ModelUniforms)};
	const VkDescriptorImageInfo shadow_info = {shadow_sampler, shadow_view, VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL};
	VkDescriptorImageInfo image_infos[3] = {};
	VkWriteDescriptorSet writes[10] = {};
	writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_set, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
	             nullptr, &scene_info_buffer, nullptr};
	writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_set, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	             nullptr, &point_info, nullptr};
	writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_set, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
	             nullptr, &spot_info, nullptr};
	writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, scene_set, 3, 0, 1,
	             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &shadow_info, nullptr, nullptr};
	for (int i = 0; i < 3; ++i) {
		image_infos[i] = {texture_sampler, textures[i].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
		writes[4 + i * 2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		                     nullptr,
		                     material_sets[i],
		                     0,
		                     0,
		                     1,
		                     VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
		                     nullptr,
		                     &model_info_buffer,
		                     nullptr};
		writes[5 + i * 2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		                     nullptr,
		                     material_sets[i],
		                     1,
		                     0,
		                     1,
		                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		                     &image_infos[i],
		                     nullptr,
		                     nullptr};
	}
	vkUpdateDescriptorSets(context.device, 10, writes, 0, nullptr);
	return true;
}

std::vector<char> readFile(const char* path) {
	std::ifstream file(path, std::ios::binary | std::ios::ate);
	if (!file) {
		std::cerr << "Failed to open " << path << '\n';
		return {};
	}
	const std::streamsize size = file.tellg();
	if (size <= 0) {
		std::cerr << "Shader file is empty: " << path << '\n';
		return {};
	}
	std::vector<char> data(static_cast<size_t>(size));
	file.seekg(0);
	file.read(data.data(), size);
	return data;
}

VkShaderModule createShaderModule(const char* path) {
	const std::vector<char> code = readFile(path);
	if (code.empty()) {
		return VK_NULL_HANDLE;
	}
	const VkShaderModuleCreateInfo info = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = code.size(),
		.pCode = reinterpret_cast<const uint32_t*>(code.data()),
	};
	VkShaderModule module = VK_NULL_HANDLE;
	if (vkCreateShaderModule(graphics::internal::context.device, &info, nullptr, &module) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan shader module from " << path << '\n';
		return VK_NULL_HANDLE;
	}
	return module;
}

bool createPipeline() {
	auto& context = graphics::internal::context;
	const VkShaderModule vertex_shader = createShaderModule("shaders/icosahedron.vert.spv");
	const VkShaderModule fragment_shader = createShaderModule("shaders/icosahedron.frag.spv");
	if (vertex_shader == VK_NULL_HANDLE || fragment_shader == VK_NULL_HANDLE) {
		if (vertex_shader != VK_NULL_HANDLE) {
			vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		}
		if (fragment_shader != VK_NULL_HANDLE) {
			vkDestroyShaderModule(context.device, fragment_shader, nullptr);
		}
		return false;
	}
	const VkPipelineShaderStageCreateInfo stages[] = {
		{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vertex_shader,
		 "main", nullptr},
		{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT,
		 fragment_shader, "main", nullptr},
	};
	const VkVertexInputBindingDescription binding = {0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
	const VkVertexInputAttributeDescription attributes[] = {
		{0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, position)},
		{1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, normal)},
		{2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, color)},
		{3, 0, VK_FORMAT_R32G32_SFLOAT, offsetof(Vertex, uv)},
	};
	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 4,
		.pVertexAttributeDescriptions = attributes,
	};
	const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	const VkPipelineViewportStateCreateInfo viewport_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		.viewportCount = 1,
		.scissorCount = 1,
	};
	const VkPipelineRasterizationStateCreateInfo rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_CLOCKWISE,
		.lineWidth = 1.0f,
	};
	const VkPipelineMultisampleStateCreateInfo multisample = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	const VkPipelineDepthStencilStateCreateInfo depth = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
	};
	const VkPipelineColorBlendAttachmentState blend_attachment = {
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
		                  VK_COLOR_COMPONENT_A_BIT,
	};
	const VkPipelineColorBlendStateCreateInfo blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &blend_attachment,
	};
	const VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};
	const VkDescriptorSetLayout layouts[] = {scene_layout, model_layout};
	const VkPushConstantRange push_range = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(PushConstants)};
	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 2,
		.pSetLayouts = layouts,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &push_range,
	};
	if (vkCreatePipelineLayout(context.device, &layout_info, nullptr, &pipeline_layout) != VK_SUCCESS) {
		vkDestroyShaderModule(context.device, vertex_shader, nullptr);
		vkDestroyShaderModule(context.device, fragment_shader, nullptr);
		std::cerr << "Failed to create Vulkan pipeline layout\n";
		return false;
	}
	const VkGraphicsPipelineCreateInfo pipeline_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = stages,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth,
		.pColorBlendState = &blend,
		.pDynamicState = &dynamic_state,
		.layout = pipeline_layout,
		.renderPass = context.render_pass,
		.subpass = 0,
	};
	const VkResult result =
		vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, &pipeline);
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	vkDestroyShaderModule(context.device, fragment_shader, nullptr);
	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan graphics pipeline\n";
		return false;
	}

	const VkShaderModule shadow_shader = createShaderModule("shaders/shadow.vert.spv");
	if (shadow_shader == VK_NULL_HANDLE) {
		return false;
	}
	const VkPipelineShaderStageCreateInfo shadow_stage = {
		VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, shadow_shader,
		"main", nullptr};
	const VkPipelineRasterizationStateCreateInfo shadow_rasterization = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.polygonMode = VK_POLYGON_MODE_FILL,
		.cullMode = VK_CULL_MODE_BACK_BIT,
		.frontFace = VK_FRONT_FACE_CLOCKWISE,
		.depthBiasEnable = VK_TRUE,
		.lineWidth = 1.0f,
	};
	const VkDynamicState shadow_dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
	                                                 VK_DYNAMIC_STATE_DEPTH_BIAS};
	const VkPipelineDynamicStateCreateInfo shadow_dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 3,
		.pDynamicStates = shadow_dynamic_states,
	};
	const VkPipelineRenderingCreateInfo shadow_rendering = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = VK_FORMAT_D32_SFLOAT,
	};
	const VkGraphicsPipelineCreateInfo shadow_info = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.pNext = &shadow_rendering,
		.stageCount = 1,
		.pStages = &shadow_stage,
		.pVertexInputState = &vertex_input,
		.pInputAssemblyState = &input_assembly,
		.pViewportState = &viewport_state,
		.pRasterizationState = &shadow_rasterization,
		.pMultisampleState = &multisample,
		.pDepthStencilState = &depth,
		.pDynamicState = &shadow_dynamic_state,
		.layout = pipeline_layout,
	};
	const VkResult shadow_result =
		vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1, &shadow_info, nullptr, &shadow_pipeline);
	vkDestroyShaderModule(context.device, shadow_shader, nullptr);
	if (shadow_result != VK_SUCCESS) {
		std::cerr << "Failed to create shadow pipeline\n";
		return false;
	}
	return true;
}

glm::vec3 cameraForward() {
	const float yaw = glm::radians(camera_yaw);
	const float pitch = glm::radians(camera_pitch);
	return glm::normalize(
		glm::vec3(std::cos(pitch) * std::sin(yaw), std::sin(pitch), std::cos(pitch) * std::cos(yaw)));
}

glm::mat4 projectionMatrix() {
	const VkExtent2D extent = graphics::internal::context.swapchain_extent;
	const float aspect = float(extent.width) / float(std::max(extent.height, 1u));
	glm::mat4 projection(1.0f);
	if (projection_mode == 0) {
		projection = glm::perspective(glm::radians(fov_degrees), aspect, 0.1f, 100.0f);
	} else {
		const float half_width = ortho_half_height * aspect;
		projection = glm::ortho(-half_width, half_width, -ortho_half_height, ortho_half_height, 0.1f, 100.0f);
	}
	projection[1][1] *= -1.0f;
	return projection;
}

glm::mat4 modelMatrix(const glm::vec3& object_position, const glm::vec3& rotation_degrees, const glm::vec3& object_scale) {
	glm::mat4 model(1.0f);
	model = glm::translate(model, object_position);
	model = glm::rotate(model, glm::radians(rotation_degrees.y), glm::vec3(0.0f, 1.0f, 0.0f));
	model = glm::rotate(model, glm::radians(rotation_degrees.x), glm::vec3(1.0f, 0.0f, 0.0f));
	model = glm::rotate(model, glm::radians(rotation_degrees.z), glm::vec3(0.0f, 0.0f, 1.0f));
	model = glm::scale(model, object_scale);
	return model;
}

void flushBuffer(const AllocatedBuffer& buffer, VkDeviceSize size) {
	vmaFlushAllocation(graphics::internal::context.allocator, buffer.allocation, 0, size);
}

glm::mat4 lightMatrix() {
	glm::vec3 direction = sun_direction;
	if (glm::dot(direction, direction) < 1.0e-8f) {
		direction = glm::vec3(0.0f, -1.0f, 0.0f);
	}
	direction = glm::normalize(direction);
	const float distance = shadow_extent + 8.0f;
	const glm::vec3 eye = -direction * distance;
	const glm::vec3 up = std::abs(direction.y) > 0.95f ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
	glm::mat4 projection = glm::ortho(-shadow_extent, shadow_extent, -shadow_extent, shadow_extent, 0.05f,
	                                  distance + shadow_extent + 8.0f);
	projection[1][1] *= -1.0f;
	return projection * glm::lookAt(eye, glm::vec3(0.0f), up);
}

void writeScene() {
	const glm::mat4 view = glm::lookAt(camera_position, camera_position + cameraForward(), glm::vec3(0.0f, 1.0f, 0.0f));
	auto* uniforms = static_cast<SceneUniforms*>(scene_buffer.mapped);
	uniforms->view_projection = projectionMatrix() * view;
	uniforms->camera_position = glm::vec4(camera_position, 1.0f);
	uniforms->ambient = glm::vec4(ambient, 1.0f);
	uniforms->directional_direction = glm::vec4(glm::normalize(glm::dot(sun_direction, sun_direction) < 1.0e-8f
	                                                               ? glm::vec3(0.0f, -1.0f, 0.0f)
	                                                               : sun_direction),
	                                            0.0f);
	uniforms->light_view_projection = lightMatrix();
	uniforms->directional_color = glm::vec4(sun_color, sun_intensity);
	uniforms->light_counts = glm::ivec4(int(point_lights.size()), int(spot_lights.size()), 0, 0);
	flushBuffer(scene_buffer, sizeof(SceneUniforms));

	auto* points = static_cast<GpuPointLight*>(point_buffer.mapped);
	for (int i = 0; i < int(point_lights.size()); ++i) {
		points[i].position = glm::vec4(point_lights[size_t(i)].position, 1.0f);
		points[i].color = glm::vec4(point_lights[size_t(i)].color, point_lights[size_t(i)].intensity);
	}
	flushBuffer(point_buffer, sizeof(GpuPointLight) * kMaxLights);

	auto* spots = static_cast<GpuSpotLight*>(spot_buffer.mapped);
	for (int i = 0; i < int(spot_lights.size()); ++i) {
		const SpotLight& light = spot_lights[size_t(i)];
		spots[i].position = glm::vec4(light.position, 1.0f);
		spots[i].direction = glm::vec4(glm::normalize(light.direction), 0.0f);
		spots[i].color = glm::vec4(light.color, light.intensity);
		spots[i].angles = glm::vec4(std::cos(glm::radians(light.inner_degrees)),
		                            std::cos(glm::radians(light.outer_degrees)), 0.0f, 0.0f);
	}
	flushBuffer(spot_buffer, sizeof(GpuSpotLight) * kMaxLights);
}

void writeModel(int index, const glm::mat4& model, const glm::vec3& object_albedo, const glm::vec3& object_specular,
                float object_shininess) {
	auto* uniforms = reinterpret_cast<ModelUniforms*>(static_cast<uint8_t*>(model_buffer.mapped) + model_stride * index);
	uniforms->model = model;
	uniforms->albedo = glm::vec4(object_albedo, 1.0f);
	uniforms->specular = glm::vec4(object_specular, object_shininess);
	flushBuffer(model_buffer, model_stride * kModelCount);
}

} // namespace

bool initialize() {
	if (!createMesh() || !createFloor() || !createDescriptors() || !createPipeline()) {
		destroyResources();
		return false;
	}
	return true;
}

void shutdown() {
	destroyResources();
}

void update(double time) {
	if (previous_time < 0.0) {
		previous_time = time;
	}
	const double delta = time - previous_time;
	previous_time = time;
	if (animation_playing) {
		animation_time += delta * double(animation_speed);
	}
	app_time = time;

	ImGui::SetNextWindowPos(ImVec2(12.0f, 12.0f), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(420.0f, 640.0f), ImGuiCond_FirstUseEver);
	ImGui::Begin("Управление");

	if (ImGui::CollapsingHeader("Камера", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::RadioButton("Перспективная", &projection_mode, 0);
		ImGui::SameLine();
		ImGui::RadioButton("Ортографическая", &projection_mode, 1);
		if (projection_mode == 0) {
			ImGui::SliderFloat("Угол обзора", &fov_degrees, 20.0f, 90.0f, "%.0f град");
		} else {
			ImGui::SliderFloat("Полувысота кадра", &ortho_half_height, 1.0f, 10.0f);
		}
		ImGui::DragFloat3("Позиция камеры", &camera_position.x, 0.05f);
		ImGui::SliderFloat("Рыскание", &camera_yaw, -180.0f, 180.0f, "%.0f град");
		ImGui::SliderFloat("Тангаж", &camera_pitch, -89.0f, 89.0f, "%.0f град");
	}

	if (ImGui::CollapsingHeader("Объект", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Позиция", &position.x, 0.02f);
		ImGui::DragFloat3("Поворот", &rotation.x, 0.4f);
		ImGui::DragFloat3("Масштаб", &scale.x, 0.01f, 0.05f, 4.0f);
		ImGui::ColorEdit3("Альбедо", &albedo.x);
		ImGui::Combo("Текстура", &texture_index, "Шахматка\0Полосы\0Кольца\0");
		ImGui::ColorEdit3("Блик", &specular.x);
		ImGui::SliderFloat("Степень блика", &shininess, 1.0f, 128.0f);
		ImGui::Checkbox("Воспроизведение", &animation_playing);
		ImGui::SliderFloat("Скорость", &animation_speed, 0.0f, 3.0f);
		ImGui::SliderFloat("Радиус", &trajectory_radius, 0.0f, 4.0f);
		ImGui::SliderFloat("Амплитуда", &trajectory_amplitude, 0.0f, 2.0f);
		ImGui::SliderFloat("Вращение", &spin_degrees_per_second, -180.0f, 180.0f, "%.0f град/с");
	}

	if (ImGui::CollapsingHeader("Второй икосаэдр")) {
		ImGui::ColorEdit3("Альбедо второго", &second_albedo.x);
		ImGui::ColorEdit3("Блик второго", &second_specular.x);
		ImGui::SliderFloat("Блик второго, степень", &second_shininess, 1.0f, 128.0f);
		ImGui::SliderFloat("Радиус орбиты", &orbit_radius, 1.5f, 6.0f);
		ImGui::SliderFloat("Масштаб второго", &second_scale, 0.15f, 1.5f);
		ImGui::Combo("Текстура второго", &second_texture_index, "Шахматка\0Полосы\0Кольца\0");
		ImGui::Checkbox("Нетривиальное сэмплирование", &second_fancy);
		ImGui::SliderFloat("Масштаб UV", &fancy_uv_scale, 1.0f, 6.0f);
		ImGui::SliderFloat("Модуляция", &fancy_modulation, 0.2f, 2.0f);
	}

	if (ImGui::CollapsingHeader("Свет", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Рассеянный", &ambient.x);
		ImGui::DragFloat3("Направление солнца", &sun_direction.x, 0.02f);
		ImGui::ColorEdit3("Цвет солнца", &sun_color.x);
		ImGui::SliderFloat("Интенсивность солнца", &sun_intensity, 0.0f, 4.0f);
		ImGui::SliderFloat("Область тени", &shadow_extent, 3.0f, 20.0f);
		ImGui::SliderFloat("Смещение глубины", &shadow_bias_constant, 0.0f, 8.0f);
		ImGui::SliderFloat("Наклон смещения", &shadow_bias_slope, 0.0f, 8.0f);
		ImGui::Separator();
		ImGui::Text("Точечные: %d", int(point_lights.size()));
		if (ImGui::Button("Добавить точечный") && int(point_lights.size()) < kMaxLights) {
			PointLight light;
			light.position += glm::vec3(float(point_lights.size()) * 0.8f, 0.0f, 0.0f);
			point_lights.push_back(light);
		}
		for (int i = 0; i < int(point_lights.size()); ++i) {
			ImGui::PushID(i);
			ImGui::DragFloat3("Позиция##point", &point_lights[size_t(i)].position.x, 0.05f);
			ImGui::ColorEdit3("Цвет##point", &point_lights[size_t(i)].color.x);
			ImGui::SliderFloat("Интенсивность##point", &point_lights[size_t(i)].intensity, 0.0f, 40.0f);
			if (ImGui::Button("Удалить точечный")) {
				point_lights.erase(point_lights.begin() + i);
				ImGui::PopID();
				break;
			}
			ImGui::PopID();
		}
		ImGui::Separator();
		ImGui::Text("Прожекторы: %d", int(spot_lights.size()));
		if (ImGui::Button("Добавить прожектор") && int(spot_lights.size()) < kMaxLights) {
			SpotLight light;
			light.position += glm::vec3(0.0f, 0.0f, float(spot_lights.size()) * 0.8f);
			spot_lights.push_back(light);
		}
		for (int i = 0; i < int(spot_lights.size()); ++i) {
			ImGui::PushID(1000 + i);
			ImGui::DragFloat3("Позиция##spot", &spot_lights[size_t(i)].position.x, 0.05f);
			ImGui::DragFloat3("Направление##spot", &spot_lights[size_t(i)].direction.x, 0.02f);
			ImGui::ColorEdit3("Цвет##spot", &spot_lights[size_t(i)].color.x);
			ImGui::SliderFloat("Интенсивность##spot", &spot_lights[size_t(i)].intensity, 0.0f, 80.0f);
			ImGui::SliderFloat("Внутренний угол", &spot_lights[size_t(i)].inner_degrees, 1.0f, 80.0f);
			ImGui::SliderFloat("Внешний угол", &spot_lights[size_t(i)].outer_degrees, 1.0f, 89.0f);
			if (spot_lights[size_t(i)].outer_degrees < spot_lights[size_t(i)].inner_degrees) {
				spot_lights[size_t(i)].outer_degrees = spot_lights[size_t(i)].inner_degrees;
			}
			if (ImGui::Button("Удалить прожектор")) {
				spot_lights.erase(spot_lights.begin() + i);
				ImGui::PopID();
				break;
			}
			ImGui::PopID();
		}
	}

	ImGui::End();
}

void render(const graphics::internal::FrameData& fd) {
	if (fd.command_buffer == VK_NULL_HANDLE || fd.framebuffer == VK_NULL_HANDLE) {
		return;
	}
	auto& context = graphics::internal::context;
	const VkCommandBuffer command_buffer = fd.command_buffer;
	vkResetCommandBuffer(command_buffer, 0);
	const VkCommandBufferBeginInfo begin_info = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
		.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
	};
	vkBeginCommandBuffer(command_buffer, &begin_info);

	const float t = float(animation_time);
	const float sine = std::sin(t);
	const float cosine = std::cos(t);
	const glm::vec3 animated_position =
		position + glm::vec3(trajectory_radius * sine, trajectory_amplitude * std::sin(2.0f * t),
		                     trajectory_radius * sine * cosine);
	const glm::vec3 animated_rotation = rotation + glm::vec3(0.0f, spin_degrees_per_second * t, 0.0f);
	const float orbit_angle = orbit_speed * t;
	const glm::vec3 second_position(std::cos(orbit_angle) * orbit_radius, 1.35f, std::sin(orbit_angle) * orbit_radius);
	writeScene();
	writeModel(0, modelMatrix(animated_position, animated_rotation, scale), albedo, specular, shininess);
	writeModel(1,
	           modelMatrix(second_position, glm::vec3(18.0f, glm::degrees(orbit_angle), 0.0f), glm::vec3(second_scale)),
	           second_albedo, second_specular, second_shininess);
	writeModel(2, modelMatrix(glm::vec3(0.0f, floor_height, 0.0f), glm::vec3(0.0f), glm::vec3(1.0f)),
	           glm::vec3(0.72f), glm::vec3(0.15f), 16.0f);

	const auto bindModel = [&](int model_index, int material_index, const PushConstants& push) {
		const uint32_t dynamic_offset = uint32_t(model_stride) * uint32_t(model_index);
		vkCmdPushConstants(command_buffer, pipeline_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(push), &push);
		vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 1, 1,
		                        &material_sets[material_index], 1, &dynamic_offset);
	};
	const PushConstants plain = {float(app_time), 0, fancy_uv_scale, fancy_modulation};
	const PushConstants fancy = {float(app_time), second_fancy ? 1 : 0, fancy_uv_scale, fancy_modulation};

	const VkPipelineStageFlags shadow_source_stage =
		shadow_layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
		                                           : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
	const VkAccessFlags shadow_source_access =
		shadow_layout == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_SHADER_READ_BIT;
	const VkImageMemoryBarrier to_depth = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = shadow_source_access,
		.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.oldLayout = shadow_layout,
		.newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = shadow_image,
		.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
	};
	vkCmdPipelineBarrier(command_buffer, shadow_source_stage, VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT, 0, 0, nullptr,
	                     0, nullptr, 1, &to_depth);
	shadow_layout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;

	const VkClearValue shadow_clear = {.depthStencil = {1.0f, 0}};
	const VkRenderingAttachmentInfo shadow_attachment = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = shadow_view,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = shadow_clear,
	};
	const VkRenderingInfo shadow_rendering = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = {.extent = {kShadowSize, kShadowSize}},
		.layerCount = 1,
		.pDepthAttachment = &shadow_attachment,
	};
	vkCmdBeginRendering(command_buffer, &shadow_rendering);
	vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadow_pipeline);
	const VkViewport shadow_viewport = {0.0f, 0.0f, float(kShadowSize), float(kShadowSize), 0.0f, 1.0f};
	const VkRect2D shadow_scissor = {.extent = {kShadowSize, kShadowSize}};
	vkCmdSetViewport(command_buffer, 0, 1, &shadow_viewport);
	vkCmdSetScissor(command_buffer, 0, 1, &shadow_scissor);
	vkCmdSetDepthBias(command_buffer, shadow_bias_constant, 0.0f, shadow_bias_slope);
	vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, &scene_set, 0,
	                        nullptr);
	const VkDeviceSize zero = 0;
	vkCmdBindVertexBuffers(command_buffer, 0, 1, &vertex_buffer.buffer, &zero);
	vkCmdBindIndexBuffer(command_buffer, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT16);
	bindModel(0, texture_index, plain);
	vkCmdDrawIndexed(command_buffer, kIndexCount, 1, 0, 0, 0);
	bindModel(1, second_texture_index, fancy);
	vkCmdDrawIndexed(command_buffer, kIndexCount, 1, 0, 0, 0);
	vkCmdBindVertexBuffers(command_buffer, 0, 1, &floor_vertex_buffer.buffer, &zero);
	vkCmdBindIndexBuffer(command_buffer, floor_index_buffer.buffer, 0, VK_INDEX_TYPE_UINT16);
	bindModel(2, 0, plain);
	vkCmdDrawIndexed(command_buffer, kFloorIndexCount, 1, 0, 0, 0);
	vkCmdEndRendering(command_buffer);

	const VkImageMemoryBarrier to_read = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
		.oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		.newLayout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = shadow_image,
		.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1},
	};
	vkCmdPipelineBarrier(command_buffer,
	                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0,
	                     nullptr, 0, nullptr, 1, &to_read);
	shadow_layout = VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL;

	VkClearValue clear_values[2] = {};
	clear_values[0].color = {{0.05f, 0.05f, 0.07f, 1.0f}};
	clear_values[1].depthStencil = {1.0f, 0};
	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = {.extent = context.swapchain_extent},
		.clearValueCount = 2,
		.pClearValues = clear_values,
	};
	vkCmdBeginRenderPass(command_buffer, &render_pass_begin, VK_SUBPASS_CONTENTS_INLINE);
	vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
	const VkViewport viewport = {
		.x = 0.0f,
		.y = 0.0f,
		.width = float(context.swapchain_extent.width),
		.height = float(context.swapchain_extent.height),
		.minDepth = 0.0f,
		.maxDepth = 1.0f,
	};
	const VkRect2D scissor = {.offset = {0, 0}, .extent = context.swapchain_extent};
	vkCmdSetViewport(command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(command_buffer, 0, 1, &scissor);
	vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout, 0, 1, &scene_set, 0,
	                        nullptr);
	vkCmdBindVertexBuffers(command_buffer, 0, 1, &vertex_buffer.buffer, &zero);
	vkCmdBindIndexBuffer(command_buffer, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT16);
	bindModel(0, texture_index, plain);
	vkCmdDrawIndexed(command_buffer, kIndexCount, 1, 0, 0, 0);
	bindModel(1, second_texture_index, fancy);
	vkCmdDrawIndexed(command_buffer, kIndexCount, 1, 0, 0, 0);
	vkCmdBindVertexBuffers(command_buffer, 0, 1, &floor_vertex_buffer.buffer, &zero);
	vkCmdBindIndexBuffer(command_buffer, floor_index_buffer.buffer, 0, VK_INDEX_TYPE_UINT16);
	bindModel(2, 0, plain);
	vkCmdDrawIndexed(command_buffer, kFloorIndexCount, 1, 0, 0, 0);

	vkCmdEndRenderPass(command_buffer);
	vkEndCommandBuffer(command_buffer);
}

} // namespace application
