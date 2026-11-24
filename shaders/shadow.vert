#version 450

layout(location = 0) in vec3 inPosition;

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

void main() {
    gl_Position = scene.lightViewProj * modelData.model * vec4(inPosition, 1.0);
}
