#version 450

layout(location = 0) in vec3 v_world;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec3 v_color;
layout(location = 3) in vec2 v_uv;

layout(location = 0) out vec4 out_color;

layout(push_constant) uniform PushConstants {
	float time;
	int fancy;
	float uv_scale;
	float modulation;
} push;

layout(set = 0, binding = 0) uniform SceneUniforms {
	mat4 view_projection;
	vec4 camera_position;
	vec4 ambient;
	vec4 directional_direction;
	vec4 directional_color;
	ivec4 light_counts;
	mat4 light_view_projection;
} scene;

struct PointLight {
	vec4 position;
	vec4 color;
};

layout(set = 0, binding = 1) readonly buffer PointLights {
	PointLight lights[];
} point_lights;

struct SpotLight {
	vec4 position;
	vec4 direction;
	vec4 color;
	vec4 angles;
};

layout(set = 0, binding = 2) readonly buffer SpotLights {
	SpotLight lights[];
} spot_lights;

layout(set = 0, binding = 3) uniform sampler2DShadow shadow_map;

layout(set = 1, binding = 0) uniform ModelUniforms {
	mat4 model;
	vec4 albedo;
	vec4 specular;
} model;

layout(set = 1, binding = 1) uniform sampler2D albedo_map;

float directionalShadow(vec3 world) {
	vec4 clip = scene.light_view_projection * vec4(world, 1.0);
	vec3 ndc = clip.xyz / clip.w;
	vec2 uv = ndc.xy * 0.5 + 0.5;
	if (uv.x < 0.0 || uv.y < 0.0 || uv.x > 1.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
		return 1.0;
	}
	return texture(shadow_map, vec3(uv, ndc.z));
}

vec3 sampleAlbedo() {
	if (push.fancy == 0) {
		return texture(albedo_map, v_uv).rgb;
	}
	vec2 scrolling = v_uv + vec2(push.time * 0.05, 0.0);
	vec2 scaled = v_uv * push.uv_scale + vec2(0.0, push.time * 0.08);
	vec3 first = texture(albedo_map, scrolling).rgb;
	vec3 second = texture(albedo_map, scaled).rgb;
	float wave = 0.5 + 0.5 * sin(push.time * 2.0);
	return mix(first, second, wave) * mix(vec3(1.0), vec3(push.modulation), wave);
}

vec3 blinn(vec3 normal, vec3 view_direction, vec3 light_direction, vec3 radiance, vec3 albedo, vec3 specular_color, float shininess) {
	float diffuse_factor = max(dot(normal, light_direction), 0.0);
	vec3 halfway = normalize(light_direction + view_direction);
	float specular_factor = diffuse_factor > 0.0 ? pow(max(dot(normal, halfway), 0.0), shininess) : 0.0;
	return (albedo * diffuse_factor + specular_color * specular_factor) * radiance;
}

void main() {
	vec3 normal = normalize(v_normal);
	vec3 view_direction = normalize(scene.camera_position.xyz - v_world);
	if (dot(normal, view_direction) < 0.0) {
		normal = -normal;
	}

	vec3 albedo = model.albedo.rgb * v_color * sampleAlbedo();
	vec3 specular_color = model.specular.rgb;
	float shininess = max(model.specular.a, 1.0);
	vec3 color = albedo * scene.ambient.rgb;

	vec3 sun_direction = normalize(-scene.directional_direction.xyz);
	color += blinn(normal, view_direction, sun_direction, scene.directional_color.rgb * scene.directional_color.a,
	               albedo, specular_color, shininess) *
	         directionalShadow(v_world);

	for (int i = 0; i < scene.light_counts.x; ++i) {
		vec3 to_light = point_lights.lights[i].position.xyz - v_world;
		float distance = length(to_light);
		vec3 light_direction = to_light / max(distance, 0.001);
		float attenuation = point_lights.lights[i].color.a / max(distance * distance, 0.05);
		color += blinn(normal, view_direction, light_direction,
		               point_lights.lights[i].color.rgb * attenuation, albedo, specular_color, shininess);
	}

	for (int i = 0; i < scene.light_counts.y; ++i) {
		vec3 to_light = spot_lights.lights[i].position.xyz - v_world;
		float distance = length(to_light);
		vec3 light_direction = to_light / max(distance, 0.001);
		float attenuation = spot_lights.lights[i].color.a / max(distance * distance, 0.05);
		float cos_angle = dot(normalize(-light_direction), normalize(spot_lights.lights[i].direction.xyz));
		float inner_cosine = spot_lights.lights[i].angles.x;
		float outer_cosine = spot_lights.lights[i].angles.y;
		float cone = clamp((cos_angle - outer_cosine) / max(inner_cosine - outer_cosine, 0.001), 0.0, 1.0);
		color += blinn(normal, view_direction, light_direction,
		               spot_lights.lights[i].color.rgb * attenuation * cone, albedo, specular_color, shininess);
	}

	out_color = vec4(color, 1.0);
}
