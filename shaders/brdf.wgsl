const PI: f32 = 3.14159265358979323846;
const HALF_PI: f32 = 1.57079632679489661923;
const RAD_TO_DEG: f32 = 57.2957795130823208768;

const BRDF_STEP_T: f32 = 15.0;
const BRDF_STEP_P: f32 = 7.5;
const BRDF_NTI: u32 = 6u;
const BRDF_NTV: u32 = 6u;
const BRDF_NPI: u32 = 48u;
const BRDF_NPV: u32 = 48u;
const BRDF_NC: u32 = 288u;
const BRDF_PLANE_STRIDE: u32 = 82944u;

struct TangentFrame {
    t: vec3<f32>,
    b: vec3<f32>,
    n: vec3<f32>,
};

fn make_tangent_frame(n: vec3<f32>, ref_tangent: vec3<f32>) -> TangentFrame {
    var ortho = ref_tangent - n * dot(ref_tangent, n);
    if dot(ortho, ortho) < 1e-6 {
        let fallback = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.x) > 0.9);
        ortho = fallback - n * dot(fallback, n);
    }
    let t = normalize(ortho);
    let b = cross(n, t);
    return TangentFrame(t, b, n);
}

fn dir_to_spherical(dir: vec3<f32>, frame: TangentFrame) -> vec2<f32> {
    let theta = acos(clamp(dot(dir, frame.n), 0.0, 1.0));
    let phi = atan2(dot(dir, frame.b), dot(dir, frame.t));
    return vec2<f32>(theta, phi);
}

// This assumes the existence of `brdf_data` buffer in the main file
fn lookup_brdf_val(theta_i: f32, phi_i: f32, theta_v: f32, phi_v: f32) -> vec3<f32> {
    if theta_i > HALF_PI || theta_v > HALF_PI || theta_i < 0.0 || theta_v < 0.0 {
        return vec3<f32>(0.0);
    }

    let ti_deg = theta_i * RAD_TO_DEG;
    let tv_deg = theta_v * RAD_TO_DEG;

    let iti0 = min(u32(floor(ti_deg / BRDF_STEP_T)), BRDF_NTI - 2u);
    let iti1 = iti0 + 1u;
    let t_ti = clamp((ti_deg - f32(iti0) * BRDF_STEP_T) / BRDF_STEP_T, 0.0, 1.0);

    let itv0 = min(u32(floor(tv_deg / BRDF_STEP_T)), BRDF_NTV - 2u);
    let itv1 = itv0 + 1u;
    let t_tv = clamp((tv_deg - f32(itv0) * BRDF_STEP_T) / BRDF_STEP_T, 0.0, 1.0);

    // AddressMode::Repeat wraps [0, 360) seamlessly; +0.5/48 aligns to texel centers
    let uv = vec2<f32>(phi_v, phi_i) * (RAD_TO_DEG / 360.0) + (0.5 / f32(BRDF_NPV));

    let s00 = textureSampleLevel(brdf_tex, brdf_sampler, uv, i32(iti0 * BRDF_NTV + itv0), 0.0).rgb;
    let s01 = textureSampleLevel(brdf_tex, brdf_sampler, uv, i32(iti0 * BRDF_NTV + itv1), 0.0).rgb;
    let s10 = textureSampleLevel(brdf_tex, brdf_sampler, uv, i32(iti1 * BRDF_NTV + itv0), 0.0).rgb;
    let s11 = textureSampleLevel(brdf_tex, brdf_sampler, uv, i32(iti1 * BRDF_NTV + itv1), 0.0).rgb;

    let rgb = mix(mix(s00, s01, t_tv), mix(s10, s11, t_tv), t_ti);

    return max(rgb, vec3<f32>(0.0));
}

fn sample_cosine_hemisphere(u1: f32, u2: f32, frame: TangentFrame) -> vec3<f32> {
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    let local_dir = vec3<f32>(
        r * cos(phi),
        r * sin(phi),
        sqrt(max(0.0, 1.0 - u1))
    );

    return normalize(
        frame.t * local_dir.x +
        frame.b * local_dir.y +
        frame.n * local_dir.z
    );
}
