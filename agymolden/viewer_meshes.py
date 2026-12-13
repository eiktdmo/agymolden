"""3D procedural mesh generation and GLSL shader sources for MoleculeViewer."""

import math
from typing import Tuple

import numpy as np


def create_sphere_mesh(stacks: int = 14, sectors: int = 14) -> Tuple[np.ndarray, np.ndarray]:
    """Generate vertex positions and normals for a unit sphere."""
    vertices = []
    normals = []

    for i in range(stacks + 1):
        lat = math.pi * (-0.5 + float(i) / stacks)
        z = math.sin(lat)
        zr = math.cos(lat)

        for j in range(sectors + 1):
            lng = 2.0 * math.pi * float(j) / sectors
            x = zr * math.cos(lng)
            y = zr * math.sin(lng)

            vertices.extend([x, y, z])
            normals.extend([x, y, z])

    indices = []
    for i in range(stacks):
        k1 = i * (sectors + 1)
        k2 = k1 + sectors + 1
        for j in range(sectors):
            if i != 0:
                indices.extend([k1 + j, k2 + j, k1 + j + 1])
            if i != (stacks - 1):
                indices.extend([k1 + j + 1, k2 + j, k2 + j + 1])

    return np.array(vertices, dtype=np.float32), np.array(indices, dtype=np.uint32)


def create_cylinder_mesh(sectors: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """Generate vertex positions and normals for a unit cylinder along Z axis (0 to 1)."""
    vertices = []
    indices = []

    # Side vertices: 2 rings
    for j in range(sectors + 1):
        angle = 2.0 * math.pi * float(j) / sectors
        x = math.cos(angle)
        y = math.sin(angle)
        # Ring 0 at z=0, Ring 1 at z=1
        vertices.extend([x, y, 0.0, x, y, 0.0])  # pos, normal
        vertices.extend([x, y, 1.0, x, y, 0.0])

    stride = 2
    for j in range(sectors):
        p0 = j * stride
        p1 = p0 + 1
        p2 = (j + 1) * stride
        p3 = p2 + 1
        indices.extend([p0, p1, p2])
        indices.extend([p2, p1, p3])

    return np.array(vertices, dtype=np.float32), np.array(indices, dtype=np.uint32)


def create_cone_mesh(sectors: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """Generate vertex positions and normals for a unit cone along Z axis (base at z=0, apex at z=1)."""
    vertices = []
    indices = []

    # Base center: vertex 0
    vertices.extend([0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
    # Apex: vertex 1
    vertices.extend([0.0, 0.0, 1.0, 0.0, 0.0, 1.0])

    # Base ring vertices
    for j in range(sectors + 1):
        angle = 2.0 * math.pi * float(j) / sectors
        x = math.cos(angle)
        y = math.sin(angle)
        # Side normal pointing outwards
        vertices.extend([x, y, 0.0, x, y, 0.5])

    for j in range(sectors):
        p_ring = 2 + j
        p_ring_next = 2 + j + 1
        # Side triangle: apex -> p_ring -> p_ring_next
        indices.extend([1, p_ring, p_ring_next])
        # Base triangle: center -> p_ring_next -> p_ring
        indices.extend([0, p_ring_next, p_ring])

    return np.array(vertices, dtype=np.float32), np.array(indices, dtype=np.uint32)


def create_billboard_quad_mesh() -> Tuple[np.ndarray, np.ndarray]:
    """Generate a unit 2D billboard quad in [-1, 1]^2 for GL 3.3+ impostor rendering."""
    vertices = np.array(
        [
            -1.0, -1.0, 0.0,
             1.0, -1.0, 0.0,
             1.0,  1.0, 0.0,
            -1.0,  1.0, 0.0,
        ],
        dtype=np.float32,
    )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return vertices, indices


def create_fullscreen_quad_mesh() -> Tuple[np.ndarray, np.ndarray]:
    """Generate a clip-space [-1, 1]^2 fullscreen quad for SSAO / depth-fog post-processing."""
    vertices = np.array(
        [
            -1.0, -1.0,
             1.0, -1.0,
             1.0,  1.0,
            -1.0,  1.0,
        ],
        dtype=np.float32,
    )
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    return vertices, indices


VERTEX_SHADER_SRC = """
#version 330 core
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;

// Optional per-instance attributes (used during instanced draw calls)
layout(location = 2) in vec3 in_instance_pos;
layout(location = 3) in float in_instance_radius;
layout(location = 4) in vec3 in_instance_color;
layout(location = 5) in float in_instance_hl;
layout(location = 6) in vec3 in_instance_end;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat3 u_normal_mat;
uniform int u_use_instancing;

out vec3 v_normal;
out vec3 v_frag_pos;
out vec3 v_inst_color;
flat out int v_inst_hl;

void main() {
    vec4 world_pos;
    vec3 world_norm;
    if (u_use_instancing == 1) {
        vec3 scaled_pos = in_position * in_instance_radius + in_instance_pos;
        world_pos = vec4(scaled_pos, 1.0);
        world_norm = in_normal; // Unit sphere normal equals vertex position
        v_inst_color = in_instance_color;
        v_inst_hl = int(in_instance_hl + 0.5);
    } else if (u_use_instancing == 2) {
        vec3 delta = in_instance_end - in_instance_pos;
        float len = length(delta);
        vec3 u = (len > 1e-6) ? (delta / len) : vec3(0.0, 0.0, 1.0);
        vec3 helper = (abs(u.z) < 0.999) ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
        vec3 t = normalize(cross(helper, u));
        vec3 b = cross(u, t);
        vec3 local_pos = (t * (in_position.x * in_instance_radius))
                       + (b * (in_position.y * in_instance_radius))
                       + (u * (in_position.z * len))
                       + in_instance_pos;
        world_pos = vec4(local_pos, 1.0);
        world_norm = normalize(t * in_normal.x + b * in_normal.y + u * in_normal.z);
        v_inst_color = in_instance_color;
        v_inst_hl = int(in_instance_hl + 0.5);
    } else {
        world_pos = u_model * vec4(in_position, 1.0);
        world_norm = normalize(u_normal_mat * in_normal);
        v_inst_color = vec3(0.0);
        v_inst_hl = -1;
    }
    // Transform normal into camera/view space so studio lighting is 100% invariant to rotation/pan/zoom
    v_normal = normalize(mat3(u_view) * world_norm);
    v_frag_pos = (u_view * world_pos).xyz;
    gl_Position = u_proj * u_view * world_pos;
}
"""

FRAGMENT_SHADER_SRC = """
#version 330 core
in vec3 v_normal;
in vec3 v_frag_pos;
in vec3 v_inst_color;
flat in int v_inst_hl;

uniform vec3 u_color;
uniform vec3 u_light_pos;
uniform vec3 u_view_pos;
uniform int u_is_highlighted;
uniform int u_use_instancing;
uniform int u_publication_outline;
uniform int u_modern_glossy;
uniform int u_depth_cue;
uniform vec3 u_bg_color;
uniform float u_cam_dist;

out vec4 frag_color;

void main() {
    vec3 base_col = (u_use_instancing >= 1) ? v_inst_color : u_color;
    int hl_flag = (u_use_instancing >= 1) ? v_inst_hl : u_is_highlighted;

    // Camera-space normal (+X right, +Y up, +Z toward viewer)
    vec3 norm = normalize(v_normal);
    if (norm.z < 0.0) {
        norm.z = -norm.z;
    }
    vec3 view_dir = vec3(0.0, 0.0, 1.0);

    // Camera-locked 3-point studio lighting (always illuminates the visible face from any 3D angle)
    vec3 key_dir = normalize(vec3(0.30, 0.38, 0.88));
    vec3 fill_dir = normalize(vec3(-0.42, -0.32, 0.85));

    vec3 result;
    if (u_publication_outline == 1) {
        float hemi = 0.15 * norm.y + 0.85;
        vec3 ambient = 0.52 * hemi * base_col;
        float diff = max(dot(norm, key_dir), 0.0);
        vec3 diffuse = 0.55 * diff * base_col;
        vec3 half_dir = normalize(key_dir + view_dir);
        float spec = pow(max(dot(norm, half_dir), 0.0), 48.0);
        vec3 specular = 0.35 * spec * vec3(1.0, 1.0, 1.0);
        result = ambient + diffuse + specular;
    } else {
        float hemi = 0.10 * norm.y + 0.90;
        vec3 ambient = 0.56 * hemi * base_col;

        // Key light (top-right-front)
        float diff1 = max(dot(norm, key_dir), 0.0);
        vec3 diffuse1 = 0.50 * diff1 * base_col;
        vec3 half_dir1 = normalize(key_dir + view_dir);
        float spec1 = pow(max(dot(norm, half_dir1), 0.0), 56.0);
        vec3 specular1 = 0.46 * spec1 * vec3(1.0, 1.0, 1.0);

        // Fill light (bottom-left-front) prevents dark shadows from eclipsing atoms in dark mode
        float diff2 = max(dot(norm, fill_dir), 0.0);
        vec3 diffuse2 = 0.26 * diff2 * base_col;

        result = ambient + diffuse1 + diffuse2 + specular1;
    }
    // Tiny ordered noise (dither) removes visible 8-bit banding rings on smooth spheres
    float dither = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
    result += vec3(dither / 255.0);

    if (hl_flag == 1) {
        // Primary selected atom: bright vibrant golden illumination
        result = result * 1.35 + vec3(0.48, 0.40, 0.05);
    } else if (hl_flag == 2) {
        // Multi-selected atoms: bright vibrant sky-blue / cyan illumination
        result = result * 1.30 + vec3(0.05, 0.35, 0.50);
    } else if (hl_flag == 3) {
        // Chosen connectivity reference (green)
        result = mix(result, vec3(0.15, 0.95, 0.35), 0.6);
    } else if (hl_flag == 4) {
        // Target atom in active feature (vibrant gold)
        result = mix(result, vec3(1.0, 0.84, 0.0), 0.65);
    } else if (hl_flag == 5) {
        // Bond reference atom (vibrant cyan)
        result = mix(result, vec3(0.0, 0.9, 1.0), 0.65);
    } else if (hl_flag == 6) {
        // Angle reference atom (bright purple/magenta)
        result = mix(result, vec3(0.9, 0.3, 1.0), 0.65);
    } else if (hl_flag == 7) {
        // Dihedral reference atom (bright orange)
        result = mix(result, vec3(1.0, 0.5, 0.1), 0.65);
    }

    if (u_publication_outline == 1) {
        float ndotv = abs(dot(norm, view_dir));
        float edge = smoothstep(0.24, 0.34, ndotv);
        result = mix(vec3(0.06, 0.08, 0.12), result, edge);
    }

    if (u_depth_cue == 1) {
        float dist = max(0.0, -v_frag_pos.z);
        float fog_start = max(1.0, u_cam_dist * 0.75);
        float fog_end = max(fog_start + 4.0, u_cam_dist * 2.2);
        float fog_factor = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 0.42);
        result = mix(result, u_bg_color, fog_factor);
    }

    frag_color = vec4(result, 1.0);
}
"""

SURFACE_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec3 in_position;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec3 in_color;

uniform mat4 u_view;
uniform mat4 u_proj;

out vec3 v_normal;
out vec3 v_frag_pos;
out vec3 v_color;

void main() {
    v_frag_pos = (u_view * vec4(in_position, 1.0)).xyz;
    v_normal = mat3(u_view) * in_normal;
    v_color = in_color;
    gl_Position = u_proj * u_view * vec4(in_position, 1.0);
}
"""

SURFACE_FRAGMENT_SHADER = """
#version 330 core
in vec3 v_normal;
in vec3 v_frag_pos;
in vec3 v_color;

uniform vec3 u_color;
uniform int u_use_vertex_color;
uniform vec3 u_light_pos;
uniform vec3 u_view_pos;
uniform float u_opacity;

out vec4 frag_color;

void main() {
    // Two-sided camera-space normal for smooth isosurface shading from any angle
    vec3 norm = normalize(v_normal);
    if (norm.z < 0.0) {
        norm = -norm;
    }
    vec3 view_dir = vec3(0.0, 0.0, 1.0);

    vec3 base_col = (u_use_vertex_color == 1) ? v_color : u_color;

    // Camera-locked key & fill lights so orbital lobes never go dark when rotated
    vec3 light_dir = normalize(vec3(0.30, 0.38, 0.88));
    float diff1 = max(dot(norm, light_dir), 0.0);
    vec3 diffuse1 = diff1 * base_col * 0.55;

    vec3 fill_dir = normalize(vec3(-0.42, -0.32, 0.85));
    float diff2 = max(dot(norm, fill_dir), 0.0);
    vec3 diffuse2 = diff2 * base_col * 0.25;

    // Bright ambient base so orbital/ESP colors stay vivid
    vec3 ambient = 0.45 * base_col;

    // Blinn-Phong specular highlight for realistic glossy surface sheen
    vec3 half_dir = normalize(light_dir + view_dir);
    float spec = pow(max(dot(norm, half_dir), 0.0), 36.0);
    vec3 specular = 0.35 * spec * vec3(1.0, 1.0, 1.0);

    // Subtle Fresnel rim-lighting edge enhancement
    float fresnel = pow(1.0 - max(dot(norm, view_dir), 0.0), 3.0);
    vec3 rim = 0.12 * fresnel * base_col;

    vec3 result = ambient + diffuse1 + diffuse2 + specular + rim;
    frag_color = vec4(result, u_opacity);
}
"""

IMPOSTOR_SPHERE_VERT = """
#version 330 core
layout(location = 0) in vec3 in_quad;

layout(location = 2) in vec3 in_instance_pos;
layout(location = 3) in float in_instance_radius;
layout(location = 4) in vec3 in_instance_color;
layout(location = 5) in float in_instance_hl;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform int u_is_ortho;

out vec3 v_center_view;
out vec3 v_pos_view;
out float v_radius;
out vec3 v_inst_color;
flat out int v_inst_hl;

void main() {
    vec3 center_v = (u_view * vec4(in_instance_pos, 1.0)).xyz;
    float pad = in_instance_radius * (u_is_ortho == 1 ? 1.08 : 1.45);
    vec3 pos_v = center_v + vec3(in_quad.xy * pad, 0.0);
    v_center_view = center_v;
    v_pos_view = pos_v;
    v_radius = in_instance_radius;
    v_inst_color = in_instance_color;
    v_inst_hl = int(in_instance_hl + 0.5);
    gl_Position = u_proj * vec4(pos_v, 1.0);
}
"""

IMPOSTOR_SPHERE_FRAG = """
#version 330 core
in vec3 v_center_view;
in vec3 v_pos_view;
in float v_radius;
in vec3 v_inst_color;
flat in int v_inst_hl;

uniform mat4 u_proj;
uniform int u_is_ortho;
uniform int u_publication_outline;
uniform int u_depth_cue;
uniform vec3 u_bg_color;
uniform float u_cam_dist;

out vec4 frag_color;

void main() {
    float r = max(v_radius, 1e-4);
    vec3 p_view;
    vec3 norm;

    if (u_is_ortho == 1) {
        float dx = v_pos_view.x - v_center_view.x;
        float dy = v_pos_view.y - v_center_view.y;
        float d2 = dx * dx + dy * dy;
        float r2 = r * r;
        if (d2 > r2) {
            discard;
        }
        float dz = sqrt(max(0.0, r2 - d2));
        p_view = vec3(v_pos_view.x, v_pos_view.y, v_center_view.z + dz);
        norm = normalize(p_view - v_center_view);
    } else {
        vec3 rd = normalize(v_pos_view);
        float b = dot(rd, v_center_view);
        float c_term = dot(v_center_view, v_center_view) - r * r;
        float disc = b * b - c_term;
        if (disc < 0.0) {
            discard;
        }
        float t = b - sqrt(disc);
        if (t <= 0.0) {
            discard;
        }
        p_view = t * rd;
        norm = normalize(p_view - v_center_view);
    }

    vec4 clip_pos = u_proj * vec4(p_view, 1.0);
    gl_FragDepth = (clip_pos.z / clip_pos.w) * 0.5 + 0.5;

    vec3 base_col = v_inst_color;
    int hl_flag = v_inst_hl;
    vec3 view_dir = vec3(0.0, 0.0, 1.0);
    vec3 key_dir = normalize(vec3(0.30, 0.38, 0.88));
    vec3 fill_dir = normalize(vec3(-0.42, -0.32, 0.85));

    vec3 result;
    if (u_publication_outline == 1) {
        float hemi = 0.15 * norm.y + 0.85;
        vec3 ambient = 0.52 * hemi * base_col;
        float diff = max(dot(norm, key_dir), 0.0);
        vec3 diffuse = 0.55 * diff * base_col;
        vec3 half_dir = normalize(key_dir + view_dir);
        float spec = pow(max(dot(norm, half_dir), 0.0), 48.0);
        vec3 specular = 0.35 * spec * vec3(1.0);
        result = ambient + diffuse + specular;
    } else {
        float hemi = 0.10 * norm.y + 0.90;
        vec3 ambient = 0.56 * hemi * base_col;
        float diff1 = max(dot(norm, key_dir), 0.0);
        vec3 diffuse1 = 0.50 * diff1 * base_col;
        vec3 half_dir1 = normalize(key_dir + view_dir);
        float spec1 = pow(max(dot(norm, half_dir1), 0.0), 56.0);
        vec3 specular1 = 0.46 * spec1 * vec3(1.0);
        float diff2 = max(dot(norm, fill_dir), 0.0);
        vec3 diffuse2 = 0.26 * diff2 * base_col;
        result = ambient + diffuse1 + diffuse2 + specular1;
    }

    float dither = fract(sin(dot(gl_FragCoord.xy, vec2(12.9898, 78.233))) * 43758.5453) - 0.5;
    result += vec3(dither / 255.0);

    if (hl_flag == 1) {
        result = result * 1.35 + vec3(0.48, 0.40, 0.05);
    } else if (hl_flag == 2) {
        result = result * 1.30 + vec3(0.05, 0.35, 0.50);
    } else if (hl_flag == 3) {
        result = mix(result, vec3(0.15, 0.95, 0.35), 0.6);
    } else if (hl_flag == 4) {
        result = mix(result, vec3(1.0, 0.84, 0.0), 0.65);
    } else if (hl_flag == 5) {
        result = mix(result, vec3(0.0, 0.9, 1.0), 0.65);
    } else if (hl_flag == 6) {
        result = mix(result, vec3(0.9, 0.3, 1.0), 0.65);
    } else if (hl_flag == 7) {
        result = mix(result, vec3(1.0, 0.5, 0.1), 0.65);
    }

    if (u_publication_outline == 1) {
        float ndotv = abs(dot(norm, view_dir));
        float edge = smoothstep(0.24, 0.34, ndotv);
        result = mix(vec3(0.06, 0.08, 0.12), result, edge);
    }

    if (u_depth_cue == 1) {
        float dist = max(0.0, -p_view.z);
        float fog_start = max(1.0, u_cam_dist * 0.75);
        float fog_end = max(fog_start + 4.0, u_cam_dist * 2.2);
        float fog_factor = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 0.42);
        result = mix(result, u_bg_color, fog_factor);
    }

    frag_color = vec4(result, 1.0);
}
"""

IMPOSTOR_CYLINDER_VERT = """
#version 330 core
layout(location = 0) in vec3 in_quad;

layout(location = 2) in vec3 in_instance_pos;
layout(location = 3) in float in_instance_radius;
layout(location = 4) in vec3 in_instance_color;
layout(location = 5) in float in_instance_hl;
layout(location = 6) in vec3 in_instance_end;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform int u_is_ortho;

out vec3 v_p1_view;
out vec3 v_axis_view;
out float v_len;
out float v_radius;
out vec3 v_pos_view;
out vec3 v_inst_color;
flat out int v_inst_hl;

void main() {
    vec3 p1 = (u_view * vec4(in_instance_pos, 1.0)).xyz;
    vec3 p2 = (u_view * vec4(in_instance_end, 1.0)).xyz;
    vec3 delta = p2 - p1;
    float len = length(delta);
    vec3 u = (len > 1e-6) ? (delta / len) : vec3(0.0, 0.0, 1.0);
    vec3 mid = 0.5 * (p1 + p2);

    vec3 view_dir = (u_is_ortho == 1) ? vec3(0.0, 0.0, 1.0) : normalize(-mid);
    vec3 side = cross(view_dir, u);
    if (length(side) < 1e-4) {
        vec3 fallback = (abs(u.x) < 0.9) ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0);
        side = cross(fallback, u);
    }
    side = normalize(side);
    vec3 bill_out = normalize(cross(u, side));
    if (dot(bill_out, view_dir) < 0.0) {
        bill_out = -bill_out;
    }

    float r_pad = in_instance_radius * (u_is_ortho == 1 ? 1.15 : 1.55);
    float l_pad = 0.5 * len + in_instance_radius * 1.55;
    vec3 pos_v = mid + u * (in_quad.y * l_pad) + side * (in_quad.x * r_pad) + bill_out * (in_instance_radius * 0.35);

    v_p1_view = p1;
    v_axis_view = u;
    v_len = len;
    v_radius = in_instance_radius;
    v_pos_view = pos_v;
    v_inst_color = in_instance_color;
    v_inst_hl = int(in_instance_hl + 0.5);
    gl_Position = u_proj * vec4(pos_v, 1.0);
}
"""

IMPOSTOR_CYLINDER_FRAG = """
#version 330 core
in vec3 v_p1_view;
in vec3 v_axis_view;
in float v_len;
in float v_radius;
in vec3 v_pos_view;
in vec3 v_inst_color;
flat in int v_inst_hl;

uniform mat4 u_proj;
uniform int u_is_ortho;
uniform int u_publication_outline;
uniform int u_depth_cue;
uniform vec3 u_bg_color;
uniform float u_cam_dist;

out vec4 frag_color;

void main() {
    float R = max(v_radius, 1e-4);
    vec3 u = normalize(v_axis_view);
    vec3 ro = (u_is_ortho == 1) ? vec3(v_pos_view.xy, v_pos_view.z + 50.0) : vec3(0.0);
    vec3 rd = (u_is_ortho == 1) ? vec3(0.0, 0.0, -1.0) : normalize(v_pos_view);

    vec3 oc = ro - v_p1_view;
    vec3 rd_perp = rd - dot(rd, u) * u;
    vec3 oc_perp = oc - dot(oc, u) * u;

    float A = dot(rd_perp, rd_perp);
    float B = dot(rd_perp, oc_perp);
    float C = dot(oc_perp, oc_perp) - R * R;

    vec3 p_view;
    vec3 norm;
    bool hit = false;

    if (A > 1e-8) {
        float disc = B * B - A * C;
        if (disc < 0.0) {
            discard;
        }
        float t = (-B - sqrt(disc)) / A;
        if (t > 0.0) {
            vec3 p_cand = ro + t * rd;
            float h = dot(p_cand - v_p1_view, u);
            if (h >= 0.0 && h <= v_len) {
                p_view = p_cand;
                norm = normalize((p_cand - v_p1_view) - h * u);
                hit = true;
            }
        }
    }

    if (!hit) {
        float denom = dot(rd, u);
        if (abs(denom) > 1e-6) {
            float t0 = dot(v_p1_view - ro, u) / denom;
            float t1 = dot((v_p1_view + u * v_len) - ro, u) / denom;
            float t_best = 1e20;
            if (t0 > 0.0) {
                vec3 p0 = ro + t0 * rd;
                if (length(p0 - v_p1_view) <= R) {
                    t_best = t0;
                    p_view = p0;
                    norm = (denom < 0.0) ? u : -u;
                    hit = true;
                }
            }
            if (t1 > 0.0 && t1 < t_best) {
                vec3 p2 = v_p1_view + u * v_len;
                vec3 p1 = ro + t1 * rd;
                if (length(p1 - p2) <= R) {
                    p_view = p1;
                    norm = (denom < 0.0) ? u : -u;
                    hit = true;
                }
            }
        }
    }

    if (!hit) {
        discard;
    }

    vec4 clip_pos = u_proj * vec4(p_view, 1.0);
    gl_FragDepth = (clip_pos.z / clip_pos.w) * 0.5 + 0.5;

    vec3 base_col = v_inst_color;
    int hl_flag = v_inst_hl;
    if (norm.z < 0.0) {
        norm.z = -norm.z;
    }
    vec3 view_dir = vec3(0.0, 0.0, 1.0);
    vec3 key_dir = normalize(vec3(0.30, 0.38, 0.88));
    vec3 fill_dir = normalize(vec3(-0.42, -0.32, 0.85));

    float hemi = 0.10 * norm.y + 0.90;
    vec3 ambient = 0.56 * hemi * base_col;
    float diff1 = max(dot(norm, key_dir), 0.0);
    vec3 diffuse1 = 0.50 * diff1 * base_col;
    vec3 half_dir1 = normalize(key_dir + view_dir);
    float spec1 = pow(max(dot(norm, half_dir1), 0.0), 56.0);
    vec3 specular1 = 0.46 * spec1 * vec3(1.0);
    float diff2 = max(dot(norm, fill_dir), 0.0);
    vec3 diffuse2 = 0.26 * diff2 * base_col;
    vec3 result = ambient + diffuse1 + diffuse2 + specular1;

    if (hl_flag == 1) {
        result = result * 1.35 + vec3(0.48, 0.40, 0.05);
    }

    if (u_publication_outline == 1) {
        float ndotv = abs(dot(norm, view_dir));
        float edge = smoothstep(0.24, 0.34, ndotv);
        result = mix(vec3(0.06, 0.08, 0.12), result, edge);
    }

    if (u_depth_cue == 1) {
        float dist = max(0.0, -p_view.z);
        float fog_start = max(1.0, u_cam_dist * 0.75);
        float fog_end = max(fog_start + 4.0, u_cam_dist * 2.2);
        float fog_factor = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 0.42);
        result = mix(result, u_bg_color, fog_factor);
    }

    frag_color = vec4(result, 1.0);
}
"""

SSAO_VERTEX_SHADER = """
#version 330 core
layout(location = 0) in vec2 in_pos;

out vec2 v_uv;

void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

SSAO_FRAGMENT_SHADER = """
#version 330 core
in vec2 v_uv;

uniform sampler2D u_color_tex;
uniform sampler2D u_depth_tex;
uniform mat4 u_inv_proj;
uniform vec2 u_texel_size;
uniform int u_enable_ssao;
uniform int u_depth_cue;
uniform vec3 u_bg_color;
uniform float u_cam_dist;

out vec4 frag_color;

vec3 reconstruct_view_pos(vec2 uv, float depth_val) {
    vec4 ndc = vec4(uv * 2.0 - 1.0, depth_val * 2.0 - 1.0, 1.0);
    vec4 view_p = u_inv_proj * ndc;
    return view_p.xyz / max(view_p.w, 1e-6);
}

void main() {
    vec4 base = texture(u_color_tex, v_uv);
    float d_center = texture(u_depth_tex, v_uv).r;
    gl_FragDepth = d_center;
    if (d_center >= 0.9999) {
        frag_color = base;
        return;
    }

    vec3 pos_c = reconstruct_view_pos(v_uv, d_center);
    vec3 col = base.rgb;

    if (u_enable_ssao == 1) {
        const vec2 taps[12] = vec2[12](
            vec2( 1.0,  0.0), vec2(-1.0,  0.0), vec2( 0.0,  1.0), vec2( 0.0, -1.0),
            vec2( 2.1,  2.1), vec2(-2.1,  2.1), vec2( 2.1, -2.1), vec2(-2.1, -2.1),
            vec2( 4.0,  1.2), vec2(-4.0, -1.2), vec2( 1.2, -4.0), vec2(-1.2,  4.0)
        );
        float occlusion = 0.0;
        float radius_px = clamp(42.0 / max(1.0, u_cam_dist), 2.5, 9.0);
        float range_thresh = 2.2;
        float valid_taps = 0.0;

        for (int i = 0; i < 12; i++) {
            vec2 suv = clamp(v_uv + taps[i] * u_texel_size * radius_px, vec2(0.001), vec2(0.999));
            float sd = texture(u_depth_tex, suv).r;
            if (sd >= 0.9999) {
                continue;
            }
            vec3 pos_s = reconstruct_view_pos(suv, sd);
            float dz = pos_s.z - pos_c.z; // >0 means sample is closer to camera than center
            float dist_3d = length(pos_s - pos_c);
            float range_check = smoothstep(0.0, 1.0, range_thresh / max(dist_3d, 1e-4));
            if (dz > 0.035 && dist_3d < range_thresh) {
                occlusion += range_check * clamp(dz * 0.65, 0.0, 1.0);
            }
            valid_taps += 1.0;
        }
        float ao = 1.0 - clamp((occlusion / max(valid_taps, 1.0)) * 0.72, 0.0, 0.45);
        col *= ao;
    }

    if (u_depth_cue == 1) {
        float dist = max(0.0, -pos_c.z);
        float fog_start = max(1.0, u_cam_dist * 0.80);
        float fog_end = max(fog_start + 5.0, u_cam_dist * 2.4);
        float fog_factor = clamp((dist - fog_start) / (fog_end - fog_start), 0.0, 0.35);
        col = mix(col, u_bg_color, fog_factor);
    }

    frag_color = vec4(col, base.a);
}
"""
