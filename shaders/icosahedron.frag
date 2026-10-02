#version 450

layout(location = 0) in vec3 v_color;
layout(location = 1) in vec3 v_world;

layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform ObjectUniforms {
	mat4 mvp;
	mat4 model;
	vec4 tint;
	vec4 camera_position;
} u;

void main() {
	vec3 normal = cross(dFdx(v_world), dFdy(v_world));
	float normal_length = length(normal);
	if (normal_length < 1e-5) {
		normal = vec3(0.0, 1.0, 0.0);
	} else {
		normal /= normal_length;
	}

	vec3 view_direction = normalize(u.camera_position.xyz - v_world);
	if (dot(normal, view_direction) < 0.0) {
		normal = -normal;
	}

	vec3 light_direction = normalize(vec3(0.35, 0.85, 0.40));
	float diffuse = clamp(dot(normal, light_direction), 0.0, 1.0);
	float shade = 0.28 + 0.72 * diffuse;
	out_color = vec4(v_color * shade, 1.0);
}
