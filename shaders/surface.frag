#version 330 core
in vec3 vWorld;
in vec3 vNormal;
in vec2 vUv;
in vec4 vLight;
out vec4 fragColor;

uniform vec3 uEye;
uniform vec3 uLightDir;      // towards the light
uniform vec3 uColor;
uniform vec3 uTrim;
uniform vec3 uCentre;
uniform int uKind;           // 0 cloth, 1 soft body, 2 collider, 3 ground, 4 flat colour
uniform sampler2DShadow uShadow;

float shadow(vec3 n) {
    vec3 p = vLight.xyz / vLight.w * 0.5 + 0.5;
    if (p.z >= 1.0) return 1.0;
    float bias = mix(0.0025, 0.0006, clamp(dot(n, uLightDir), 0.0, 1.0));
    vec2 texel = 1.0 / vec2(textureSize(uShadow, 0));
    float sum = 0.0;
    for (int y = -2; y <= 2; y++)
        for (int x = -2; x <= 2; x++)
            sum += texture(uShadow, vec3(p.xy + vec2(x, y) * texel * 1.3, p.z - bias));
    return sum / 25.0;
}
vec3 sky(vec3 d) { return mix(vec3(0.07, 0.065, 0.07), vec3(0.30, 0.36, 0.45), smoothstep(-0.5, 0.9, d.y)); }

void main() {
    if (uKind == 4) { fragColor = vec4(uColor, 1.0); return; }
    vec3 view = normalize(uEye - vWorld);
    vec3 n = normalize(vNormal);
    if (uKind == 0 && dot(n, view) < 0.0) n = -n;      // cloth is visible from both sides
    float nl = dot(n, uLightDir), lit = shadow(n), fresnel = pow(1.0 - max(dot(n, view), 0.0), 4.0);
    vec3 sun = vec3(1.0, 0.94, 0.85) * 1.7, base = uColor, h = normalize(uLightDir + view);
    float rough = 24.0, gloss = 0.08;
    vec3 extra = vec3(0.0);

    if (uKind == 0) {
        // Woven threads, fading out before they become smaller than a pixel, and a hem.
        vec2 t = vUv * 260.0;
        float fade = 1.0 - smoothstep(0.25, 0.7, max(fwidth(t.x), fwidth(t.y)));
        float weave = sin(t.x * 6.2832) * sin(t.y * 6.2832);
        base *= 1.0 + 0.10 * weave * fade;
        vec2 e = min(vUv, 1.0 - vUv);
        float edge = min(e.x, e.y), aa = fwidth(edge) + 1e-5;
        float band = smoothstep(0.030 - aa, 0.030 + aa, edge) - smoothstep(0.052 - aa, 0.052 + aa, edge);
        base = mix(base, uTrim, band);
        extra = base * (0.45 * fresnel + 0.25 * max(-nl, 0.0) * lit);   // sheen and light through the cloth
        rough = 12.0; gloss = 0.05;
    } else if (uKind == 1) {
        float wrap = clamp(nl * 0.5 + 0.5, 0.0, 1.0);
        extra = base * wrap * wrap * 0.35 + sky(reflect(-view, n)) * (0.05 + 0.55 * fresnel);
        rough = 160.0; gloss = 0.9;
    } else if (uKind == 2) {
        extra = sky(reflect(-view, n)) * (0.05 + 0.45 * fresnel);
        rough = 70.0; gloss = 0.35;
    } else {
        vec2 g = abs(fract(vWorld.xz * 5.0 - 0.5) - 0.5) / fwidth(vWorld.xz * 5.0);
        base = mix(base, base * 1.45, (1.0 - min(min(g.x, g.y), 1.0)) * 0.6);
        gloss = 0.0;
    }
    vec3 c = base * (sky(n) + sun * max(nl, 0.0) * lit * 0.62) + extra;
    c += sun * gloss * pow(max(dot(n, h), 0.0), rough) * lit * step(0.0, nl);
    c = c * (2.51 * c + 0.03) / (c * (2.43 * c + 0.59) + 0.14);   // filmic tone curve
    if (uKind == 3) c = mix(c, pow(vec3(0.105, 0.120, 0.150), vec3(2.2)), smoothstep(0.6, 6.0, length(vWorld.xz - uCentre.xz)));
    fragColor = vec4(pow(clamp(c, 0.0, 1.0), vec3(1.0 / 2.2)), 1.0);
}
