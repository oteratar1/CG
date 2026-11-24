#version 450

layout(location = 0) in vec3 inPosition;
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec2 inTexCoord;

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

layout(location = 0) out vec3 fragWorldPosition;
layout(location = 1) out vec3 fragWorldNormal;
layout(location = 2) out vec2 fragTexCoord;
layout(location = 3) out vec4 fragLightSpacePosition;

void main() {
    vec4 worldPosition = modelData.model * vec4(inPosition, 1.0);
    fragWorldPosition = worldPosition.xyz;

    mat3 normalMatrix = transpose(inverse(mat3(modelData.model)));
    fragWorldNormal = normalize(normalMatrix * inNormal);
    fragTexCoord = inTexCoord;
    fragLightSpacePosition = scene.lightViewProj * worldPosition;

    gl_Position = scene.viewProj * worldPosition;
}
