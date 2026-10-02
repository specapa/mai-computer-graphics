#version 450

layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_color;

layout(location = 0) out vec3 v_color;
layout(location = 1) out vec3 v_world;

layout(set = 0, binding = 0) uniform ObjectUniforms {
	mat4 mvp;
	mat4 model;
	vec4 tint;
	vec4 camera_position;
} u;

void main() {
	vec4 world = u.model * vec4(in_position, 1.0);
	v_world = world.xyz;
	v_color = in_color * u.tint.rgb;
	gl_Position = u.mvp * vec4(in_position, 1.0);
}
