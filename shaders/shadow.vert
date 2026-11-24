#version 450

layout(location = 0) in vec3 in_position;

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
	gl_Position = scene.light_view_projection * model.model * vec4(in_position, 1.0);
}
