#include "application.hpp"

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

struct Vertex {
	float position[3];
	float color[3];
};

struct ObjectUniforms {
	glm::mat4 mvp;
	glm::mat4 model;
	glm::vec4 tint;
	glm::vec4 camera_position;
};

struct AllocatedBuffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	void* mapped = nullptr;
};

constexpr uint32_t kIndexCount = 60;
constexpr glm::vec3 kCameraPosition(0.0f, 5.2f, 13.5f);
constexpr glm::vec3 kCameraTarget(0.0f, 0.55f, 0.0f);

AllocatedBuffer vertex_buffer;
AllocatedBuffer index_buffer;
AllocatedBuffer uniform_buffers[2];

VkDescriptorSetLayout descriptor_set_layout = VK_NULL_HANDLE;
VkDescriptorPool descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet descriptor_sets[2] = { VK_NULL_HANDLE, VK_NULL_HANDLE };
VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
VkPipeline pipeline = VK_NULL_HANDLE;

int projection_mode = 0;
float fov_degrees = 45.0f;
float ortho_half_height = 4.2f;

glm::vec3 position(0.0f, 0.15f, 0.0f);
glm::vec3 rotation(0.0f);
glm::vec3 scale(1.0f);
glm::vec3 tint(1.0f);

bool animation_playing = true;
float animation_speed = 0.85f;
float trajectory_radius = 1.45f;
float trajectory_amplitude = 0.45f;
float spin_degrees_per_second = 48.0f;
double animation_time = 1.15;
double previous_time = -1.0;

glm::vec3 second_tint(0.55f, 0.78f, 1.0f);
float orbit_radius = 2.7f;
float orbit_speed = 0.55f;
float second_scale = 0.46f;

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
		descriptor_sets[0] = VK_NULL_HANDLE;
		descriptor_sets[1] = VK_NULL_HANDLE;
	}
	if (descriptor_set_layout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, descriptor_set_layout, nullptr);
		descriptor_set_layout = VK_NULL_HANDLE;
	}

	destroyBuffer(uniform_buffers[0]);
	destroyBuffer(uniform_buffers[1]);
	destroyBuffer(index_buffer);
	destroyBuffer(vertex_buffer);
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

	if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
	                    &out.buffer, &out.allocation, nullptr) != VK_SUCCESS) {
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
	                  VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
	                      VMA_ALLOCATION_CREATE_MAPPED_BIT,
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
	const VkBufferCopy region = { .size = size };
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
		{ -1.0f, phi, 0.0f },  { 1.0f, phi, 0.0f },  { -1.0f, -phi, 0.0f }, { 1.0f, -phi, 0.0f },
		{ 0.0f, -1.0f, phi },  { 0.0f, 1.0f, phi },  { 0.0f, -1.0f, -phi }, { 0.0f, 1.0f, -phi },
		{ phi, 0.0f, -1.0f },  { phi, 0.0f, 1.0f },  { -phi, 0.0f, -1.0f }, { -phi, 0.0f, 1.0f },
	};

	std::array<Vertex, 12> vertices = {};
	for (size_t i = 0; i < vertices.size(); ++i) {
		const glm::vec3 p = glm::normalize(raw[i]);
		const glm::vec3 color = p * 0.5f + glm::vec3(0.5f);
		vertices[i] = {
			{ p.x, p.y, p.z },
			{ color.r, color.g, color.b },
		};
	}

	const std::array<uint16_t, kIndexCount> indices = {
		0, 11, 5,  0, 5, 1,   0, 1, 7,   0, 7, 10,  0, 10, 11,
		1, 5, 9,   5, 11, 4,  11, 10, 2,  10, 7, 6,  7, 1, 8,
		3, 9, 4,   3, 4, 2,   3, 2, 6,   3, 6, 8,   3, 8, 9,
		4, 9, 5,   2, 4, 11,  6, 2, 10,  8, 6, 7,   9, 8, 1,
	};

	const VkDeviceSize vertex_size = sizeof(vertices);
	const VkDeviceSize index_size = sizeof(indices);

	if (!createBuffer(vertex_size,
	                  VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                  0, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, vertex_buffer)) {
		return false;
	}
	if (!createBuffer(index_size,
	                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	                  0, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, index_buffer)) {
		return false;
	}
	if (!uploadBuffer(vertex_buffer.buffer, vertices.data(), vertex_size)) {
		return false;
	}
	if (!uploadBuffer(index_buffer.buffer, indices.data(), index_size)) {
		return false;
	}

	return true;
}

bool createDescriptors() {
	auto& context = graphics::internal::context;

	for (AllocatedBuffer& uniform : uniform_buffers) {
		if (!createBuffer(sizeof(ObjectUniforms), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
		                  VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
		                      VMA_ALLOCATION_CREATE_MAPPED_BIT,
		                  VMA_MEMORY_USAGE_AUTO, uniform)) {
			return false;
		}
	}

	const VkDescriptorSetLayoutBinding binding = {
		.binding = 0,
		.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 1,
		.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
	};

	const VkDescriptorSetLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1,
		.pBindings = &binding,
	};

	if (vkCreateDescriptorSetLayout(context.device, &layout_info, nullptr,
	                                &descriptor_set_layout) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor set layout\n";
		return false;
	}

	const VkDescriptorPoolSize pool_size = {
		.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
		.descriptorCount = 2,
	};

	const VkDescriptorPoolCreateInfo pool_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 2,
		.poolSizeCount = 1,
		.pPoolSizes = &pool_size,
	};

	if (vkCreateDescriptorPool(context.device, &pool_info, nullptr, &descriptor_pool) != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan descriptor pool\n";
		return false;
	}

	const VkDescriptorSetLayout layouts[] = { descriptor_set_layout, descriptor_set_layout };
	const VkDescriptorSetAllocateInfo allocate_info = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = descriptor_pool,
		.descriptorSetCount = 2,
		.pSetLayouts = layouts,
	};

	if (vkAllocateDescriptorSets(context.device, &allocate_info, descriptor_sets) != VK_SUCCESS) {
		std::cerr << "Failed to allocate Vulkan descriptor sets\n";
		return false;
	}

	VkWriteDescriptorSet writes[2] = {};
	VkDescriptorBufferInfo buffer_infos[2] = {};
	for (uint32_t i = 0; i < 2; ++i) {
		buffer_infos[i] = {
			.buffer = uniform_buffers[i].buffer,
			.offset = 0,
			.range = sizeof(ObjectUniforms),
		};
		writes[i] = {
			.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
			.dstSet = descriptor_sets[i],
			.dstBinding = 0,
			.descriptorCount = 1,
			.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
			.pBufferInfo = &buffer_infos[i],
		};
	}

	vkUpdateDescriptorSets(context.device, 2, writes, 0, nullptr);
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
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_VERTEX_BIT,
			.module = vertex_shader,
			.pName = "main",
		},
		{
			.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
			.stage = VK_SHADER_STAGE_FRAGMENT_BIT,
			.module = fragment_shader,
			.pName = "main",
		},
	};

	const VkVertexInputBindingDescription binding = {
		.binding = 0,
		.stride = sizeof(Vertex),
		.inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
	};

	const VkVertexInputAttributeDescription attributes[] = {
		{
			.location = 0,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, position),
		},
		{
			.location = 1,
			.binding = 0,
			.format = VK_FORMAT_R32G32B32_SFLOAT,
			.offset = offsetof(Vertex, color),
		},
	};

	const VkPipelineVertexInputStateCreateInfo vertex_input = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
		.vertexBindingDescriptionCount = 1,
		.pVertexBindingDescriptions = &binding,
		.vertexAttributeDescriptionCount = 2,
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
		.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
	};

	const VkPipelineColorBlendStateCreateInfo blend = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &blend_attachment,
	};

	const VkDynamicState dynamic_states[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
	};

	const VkPipelineDynamicStateCreateInfo dynamic_state = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dynamic_states,
	};

	const VkPipelineLayoutCreateInfo layout_info = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &descriptor_set_layout,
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

	const VkResult result = vkCreateGraphicsPipelines(context.device, VK_NULL_HANDLE, 1,
	                                                   &pipeline_info, nullptr, &pipeline);
	vkDestroyShaderModule(context.device, vertex_shader, nullptr);
	vkDestroyShaderModule(context.device, fragment_shader, nullptr);

	if (result != VK_SUCCESS) {
		std::cerr << "Failed to create Vulkan graphics pipeline\n";
		return false;
	}

	return true;
}

glm::mat4 projectionMatrix() {
	const VkExtent2D extent = graphics::internal::context.swapchain_extent;
	const float aspect = float(extent.width) / float(extent.height);

	glm::mat4 projection(1.0f);
	if (projection_mode == 0) {
		projection = glm::perspective(glm::radians(fov_degrees), aspect, 0.1f, 100.0f);
	} else {
		const float half_width = ortho_half_height * aspect;
		projection = glm::ortho(-half_width, half_width, -ortho_half_height, ortho_half_height,
		                        0.1f, 100.0f);
	}

	projection[1][1] *= -1.0f;
	return projection;
}

glm::mat4 modelMatrix(const glm::vec3& object_position, const glm::vec3& rotation_degrees,
                      const glm::vec3& object_scale) {
	glm::mat4 model(1.0f);
	model = glm::translate(model, object_position);
	model = glm::rotate(model, glm::radians(rotation_degrees.y), glm::vec3(0.0f, 1.0f, 0.0f));
	model = glm::rotate(model, glm::radians(rotation_degrees.x), glm::vec3(1.0f, 0.0f, 0.0f));
	model = glm::rotate(model, glm::radians(rotation_degrees.z), glm::vec3(0.0f, 0.0f, 1.0f));
	model = glm::scale(model, object_scale);
	return model;
}

void writeUniforms(AllocatedBuffer& buffer, const glm::mat4& mvp, const glm::mat4& model,
                   const glm::vec3& object_tint) {
	auto* uniforms = static_cast<ObjectUniforms*>(buffer.mapped);
	uniforms->mvp = mvp;
	uniforms->model = model;
	uniforms->tint = glm::vec4(object_tint, 1.0f);
	uniforms->camera_position = glm::vec4(kCameraPosition, 1.0f);
	vmaFlushAllocation(graphics::internal::context.allocator, buffer.allocation, 0,
	                   sizeof(ObjectUniforms));
}

void drawObject(VkCommandBuffer command_buffer, const glm::mat4& view_projection,
                AllocatedBuffer& buffer, VkDescriptorSet set, const glm::vec3& object_position,
                const glm::vec3& rotation_degrees, const glm::vec3& object_scale,
                const glm::vec3& object_tint) {
	const glm::mat4 model = modelMatrix(object_position, rotation_degrees, object_scale);
	writeUniforms(buffer, view_projection * model, model, object_tint);

	vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout,
	                        0, 1, &set, 0, nullptr);
	vkCmdDrawIndexed(command_buffer, kIndexCount, 1, 0, 0, 0);
}

} // namespace

bool initialize() {
	if (!createMesh() || !createDescriptors() || !createPipeline()) {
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

	ImGui::SetNextWindowPos(ImVec2(12.0f, 12.0f), ImGuiCond_FirstUseEver);
	ImGui::SetNextWindowSize(ImVec2(520.0f, 640.0f), ImGuiCond_FirstUseEver);
	ImGui::Begin("Управление");

	ImGui::TextUnformatted("Вариант 11. Правильный икосаэдр");
	ImGui::Separator();

	ImGui::TextUnformatted("Проекция");
	ImGui::RadioButton("Перспективная", &projection_mode, 0);
	ImGui::SameLine();
	ImGui::RadioButton("Ортографическая", &projection_mode, 1);
	if (projection_mode == 0) {
		ImGui::SliderFloat("Угол обзора", &fov_degrees, 20.0f, 90.0f, "%.0f град");
	} else {
		ImGui::SliderFloat("Полувысота кадра", &ortho_half_height, 1.0f, 10.0f);
	}

	ImGui::Separator();
	ImGui::TextUnformatted("Аффинные преобразования");
	ImGui::DragFloat3("Позиция", &position.x, 0.02f);
	ImGui::DragFloat3("Поворот", &rotation.x, 0.4f);
	ImGui::DragFloat3("Масштаб", &scale.x, 0.01f, 0.05f, 4.0f);

	ImGui::Separator();
	ImGui::TextUnformatted("Траектория");
	ImGui::Checkbox("Воспроизведение", &animation_playing);
	ImGui::SliderFloat("Скорость", &animation_speed, 0.0f, 3.0f);
	ImGui::SliderFloat("Радиус", &trajectory_radius, 0.0f, 4.0f);
	ImGui::SliderFloat("Амплитуда", &trajectory_amplitude, 0.0f, 2.0f);
	ImGui::SliderFloat("Вращение", &spin_degrees_per_second, -180.0f, 180.0f, "%.0f град/с");

	ImGui::Separator();
	ImGui::ColorEdit3("Цвет", &tint.x);

	ImGui::Separator();
	ImGui::TextUnformatted("Второй икосаэдр");
	ImGui::ColorEdit3("Цвет второго", &second_tint.x);
	ImGui::SliderFloat("Радиус орбиты", &orbit_radius, 1.5f, 6.0f);
	ImGui::SliderFloat("Масштаб второго", &second_scale, 0.15f, 1.5f);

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

	VkClearValue clear_values[2] = {};
	clear_values[0].color = { { 0.07f, 0.08f, 0.11f, 1.0f } };
	clear_values[1].depthStencil = { 1.0f, 0 };

	const VkRenderPassBeginInfo render_pass_begin = {
		.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
		.renderPass = context.render_pass,
		.framebuffer = fd.framebuffer,
		.renderArea = { .extent = context.swapchain_extent },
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
	const VkRect2D scissor = {
		.offset = { 0, 0 },
		.extent = context.swapchain_extent,
	};
	vkCmdSetViewport(command_buffer, 0, 1, &viewport);
	vkCmdSetScissor(command_buffer, 0, 1, &scissor);

	const VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(command_buffer, 0, 1, &vertex_buffer.buffer, &offset);
	vkCmdBindIndexBuffer(command_buffer, index_buffer.buffer, 0, VK_INDEX_TYPE_UINT16);

	const glm::mat4 view = glm::lookAt(kCameraPosition, kCameraTarget, glm::vec3(0.0f, 1.0f, 0.0f));
	const glm::mat4 view_projection = projectionMatrix() * view;

	const float t = float(animation_time);
	const float sine = std::sin(t);
	const float cosine = std::cos(t);
	const glm::vec3 animated_position = position + glm::vec3(
		trajectory_radius * sine,
		trajectory_amplitude * std::sin(2.0f * t),
		trajectory_radius * sine * cosine);
	const glm::vec3 animated_rotation = rotation + glm::vec3(0.0f, spin_degrees_per_second * t, 0.0f);

	drawObject(command_buffer, view_projection, uniform_buffers[0], descriptor_sets[0],
	           animated_position, animated_rotation, scale, tint);

	const float orbit_angle = orbit_speed * t;
	const glm::vec3 second_position(std::cos(orbit_angle) * orbit_radius, 1.35f,
	                                std::sin(orbit_angle) * orbit_radius);
	const glm::vec3 second_rotation(18.0f, glm::degrees(orbit_angle), 0.0f);
	drawObject(command_buffer, view_projection, uniform_buffers[1], descriptor_sets[1],
	           second_position, second_rotation, glm::vec3(second_scale), second_tint);

	vkCmdEndRenderPass(command_buffer);
	vkEndCommandBuffer(command_buffer);
}

} // namespace application
