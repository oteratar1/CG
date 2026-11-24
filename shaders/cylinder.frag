#version 450

layout(set = 0, binding = 0, std140) uniform SceneData {
    mat4 viewProj;
    vec4 cameraPos;
    vec4 ambient;
    vec4 dirDirection;
    vec4 dirColor;
    uvec4 counts;
    mat4 lightViewProj;
} scene;

layout(set = 1, binding = 0, std140) uniform ModelData {
    mat4 model;
    vec4 albedo;
    vec4 specular;
} modelData;

layout(set = 1, binding = 1) uniform sampler2D albedoTexture;
layout(set = 0, binding = 3) uniform sampler2DShadow shadowMap;

struct PointLight {
    vec4 position;
    vec4 color;
};

struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 color;
    vec4 cone;
};

layout(set = 0, binding = 1, std430) readonly buffer PointLightBuffer {
    PointLight pointLights[];
};

layout(set = 0, binding = 2, std430) readonly buffer SpotLightBuffer {
    SpotLight spotLights[];
};

layout(push_constant) uniform SamplingSettings {
    float time;
    float uvScale;
    vec2 padding0;
    vec4 tint;
    uint advancedEnabled;
} sampling;

layout(location = 0) in vec3 fragWorldPosition;
layout(location = 1) in vec3 fragWorldNormal;
layout(location = 2) in vec2 fragTexCoord;
layout(location = 3) in vec4 fragLightSpacePosition;
layout(location = 0) out vec4 outColor;

const float MIN_DISTANCE_SQUARED = 0.0001;

// Keeps broad Blinn-Phong highlights from overwhelming the textured albedo.
// Shininess still controls highlight size; this only scales its intensity.
const float SPECULAR_GAIN = 0.18;

vec3 getTexturedAlbedo() {
    if (sampling.advancedEnabled == 0u) {
        return texture(albedoTexture, fragTexCoord).rgb * modelData.albedo.rgb;
    }

    // Non-trivial animated sampling for the cylinder:
    // 1) sample the same image at animated/scaled UV coordinates;
    // 2) sample it again with swapped and differently scaled coordinates;
    // 3) blend both samples over time and modulate their color with a tint.
    vec2 uvA = fragTexCoord * sampling.uvScale +
               vec2(sampling.time * 0.12, sin(sampling.time * 0.7) * 0.10);
    vec2 uvB = vec2(fragTexCoord.y, fragTexCoord.x) * (sampling.uvScale * 0.68) -
               vec2(sampling.time * 0.07, sampling.time * 0.05);

    vec3 sampleA = texture(albedoTexture, uvA).rgb;
    vec3 sampleB = texture(albedoTexture, uvB).rgb;
    float blendFactor = 0.5 + 0.25 * sin(sampling.time * 1.1);
    vec3 combined = mix(sampleA, sampleB, blendFactor);
    return combined * sampling.tint.rgb * modelData.albedo.rgb;
}

vec3 blinnPhong(vec3 normal, vec3 viewDirection, vec3 lightDirection, vec3 albedo) {
    float diffuseFactor = max(dot(normal, lightDirection), 0.0);
    if (diffuseFactor <= 0.0) {
        return vec3(0.0);
    }

    vec3 halfDirection = normalize(viewDirection + lightDirection);
    float specularFactor = pow(
        max(dot(normal, halfDirection), 0.0),
        max(modelData.specular.a, 1.0)
    );

    vec3 diffuse = albedo * diffuseFactor;
    vec3 specular = modelData.specular.rgb * specularFactor * SPECULAR_GAIN;
    return diffuse + specular;
}

// Compress only very bright output values. Values below the knee are left
// unchanged, so ordinary albedo and diffuse lighting keep their appearance.
// This avoids the hard white clipping caused by summing several bright lights.
vec3 compressHighlights(vec3 color) {
    const float knee = 0.85;
    vec3 belowKnee = min(color, vec3(knee));
    vec3 aboveKnee = max(color - vec3(knee), vec3(0.0));
    vec3 compressed = aboveKnee / (aboveKnee + vec3(1.0 - knee));
    return belowKnee + compressed * (1.0 - knee);
}

float directionalShadow(vec3 normal, vec3 lightDirection) {
    if (fragLightSpacePosition.w <= 0.0) {
        return 1.0;
    }

    vec3 lightNdc = fragLightSpacePosition.xyz / fragLightSpacePosition.w;
    vec2 shadowUv = lightNdc.xy * 0.5 + 0.5;
    if (shadowUv.x < 0.0 || shadowUv.x > 1.0 ||
        shadowUv.y < 0.0 || shadowUv.y > 1.0 ||
        lightNdc.z < 0.0 || lightNdc.z > 1.0) {
        return 1.0;
    }

    float normalBias = max(0.0008 * (1.0 - dot(normal, lightDirection)), 0.0002);
    float referenceDepth = lightNdc.z - normalBias;
    vec2 texelSize = 1.0 / vec2(textureSize(shadowMap, 0));

    // 3x3 percentage-closer filtering softens the shadow edge.
    float visibility = 0.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            vec2 sampleUv = shadowUv + vec2(float(x), float(y)) * texelSize;
            visibility += texture(shadowMap, vec3(sampleUv, referenceDepth));
        }
    }
    return visibility / 9.0;
}

void main() {
    vec3 N = normalize(fragWorldNormal);
    vec3 V = normalize(scene.cameraPos.xyz - fragWorldPosition);
    vec3 albedo = getTexturedAlbedo();

    vec3 result = scene.ambient.rgb * albedo;

    if (dot(scene.dirColor.rgb, scene.dirColor.rgb) > 0.0) {
        vec3 L = normalize(-scene.dirDirection.xyz);
        float visibility = directionalShadow(N, L);
        result += blinnPhong(N, V, L, albedo) * scene.dirColor.rgb * visibility;
    }

    for (uint i = 0; i < scene.counts.x; ++i) {
        PointLight light = pointLights[i];
        vec3 toLight = light.position.xyz - fragWorldPosition;
        float distanceSquared = max(dot(toLight, toLight), MIN_DISTANCE_SQUARED);
        vec3 L = toLight * inversesqrt(distanceSquared);
        vec3 radiance = light.color.rgb * (light.color.a / distanceSquared);
        result += blinnPhong(N, V, L, albedo) * radiance;
    }

    for (uint i = 0; i < scene.counts.y; ++i) {
        SpotLight light = spotLights[i];
        vec3 fromLight = fragWorldPosition - light.position.xyz;
        float distanceSquared = max(dot(fromLight, fromLight), MIN_DISTANCE_SQUARED);
        vec3 L = -fromLight * inversesqrt(distanceSquared);

        vec3 spotDirection = normalize(light.direction.xyz);
        float theta = dot(fromLight * inversesqrt(distanceSquared), spotDirection);
        float coneFactor = smoothstep(light.cone.y, light.cone.x, theta);
        vec3 radiance = light.color.rgb * (light.color.a * coneFactor / distanceSquared);
        result += blinnPhong(N, V, L, albedo) * radiance;
    }

    // Keep ambient + diffuse when the specular material color is zero.
    result = compressHighlights(max(result, vec3(0.0)));
    outColor = vec4(result, 1.0);
}
