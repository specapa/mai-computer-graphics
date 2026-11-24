#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 in_color;
layout(location = 3) in vec2 in_uv;

layout(location = 0) out vec3 v_world;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec3 v_color;
layout(location = 3) out vec2 v_uv;

layout(set = 0, binding = 0) uniform SceneUniforms {
	mat4 view_projection;
	vec4 camera_position;
	vec4 ambient;
	vec4 directional_direction;
	vec4 directional_color;
	ivec4 light_counts;
	mat4 light_view_projection;
} scene;

layout(set = 1, binding = 0) uniform ModelUniforms {
	mat4 model;
	vec4 albedo;
	vec4 specular;
} model;

void main() {
	vec4 world = model.model * vec4(in_position, 1.0);
	v_world = world.xyz;
	v_normal = mat3(transpose(inverse(model.model))) * in_normal;
	v_color = in_color;
	v_uv = in_uv;
	gl_Position = scene.view_projection * world;
}
