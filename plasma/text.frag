#version 440
layout(location = 0) in vec2 qt_TexCoord0;
layout(location = 0) out vec4 frag;
layout(std140, binding = 0) uniform buf { mat4 qt_Matrix; float qt_Opacity; vec2 res, gridSize; };
layout(binding = 1) uniform sampler2D cells;
layout(binding = 2) uniform sampler2D font;
void main() {
    ivec2 p = ivec2(floor(qt_TexCoord0 * res));
    frag = vec4(0.0, 0.0, 0.0, 1.0);
    ivec2 cell = p / ivec2(9, 16);
    if (cell.x >= int(gridSize.x) || cell.y >= int(gridSize.y)) return;
    vec4 c = texture(cells, (vec2(cell) + 0.5) / gridSize);
    int ch = int(c.a * 255.0 + 0.5);
    float v = texture(font, vec2(float(ch * 9 + p.x % 9) + 0.5, float(p.y % 16) + 0.5) / vec2(1152.0, 16.0)).r;
    frag = vec4(c.rgb * v, 1.0) * qt_Opacity;
}
