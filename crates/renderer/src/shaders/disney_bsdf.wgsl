// Disney Principled BSDF (Burley 2012/2015) with Heitz GGX VNDF & Dielectric Glass,
// plus shared NEE light sampling helpers.

struct BsdfEval {
    f: vec3<f32>,
    pdf: f32,
};

struct BsdfSample {
    wi: vec3<f32>,
    weight: vec3<f32>,
    pdf: f32,
    is_delta: bool,
    lobe: u32, // 1 diffuse, 2 specular, 3 clearcoat, 4 transmission
};

fn schlick_weight(cos_theta: f32) -> f32 {
    let m = clamp(1.0 - cos_theta, 0.0, 1.0);
    let m2 = m * m;
    return m2 * m2 * m;
}

fn fresnel_schlick_vec3(f0: vec3<f32>, cos_theta: f32) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * schlick_weight(cos_theta);
}

fn fresnel_schlick_f32(f0: f32, cos_theta: f32) -> f32 {
    return f0 + (1.0 - f0) * schlick_weight(cos_theta);
}

fn fresnel_dielectric(cos_theta_i_in: f32, eta: f32) -> f32 {
    let cos_i = clamp(abs(cos_theta_i_in), 0.0, 1.0);
    let sin2_t = eta * eta * max(0.0, 1.0 - cos_i * cos_i);
    if (sin2_t >= 1.0) {
        return 1.0; // Total internal reflection
    }
    let cos_t = sqrt(max(0.0, 1.0 - sin2_t));
    let r_parl = (cos_i - eta * cos_t) / max(cos_i + eta * cos_t, 1e-6);
    let r_perp = (eta * cos_i - cos_t) / max(eta * cos_i + cos_t, 1e-6);
    return clamp(0.5 * (r_parl * r_parl + r_perp * r_perp), 0.0, 1.0);
}

fn ggx_aniso_d(h: vec3<f32>, ax: f32, ay: f32) -> f32 {
    let hx = h.x / ax;
    let hy = h.y / ay;
    let d = hx * hx + hy * hy + h.z * h.z;
    return 1.0 / max(PI * ax * ay * d * d, 1e-8);
}

fn smith_lambda_aniso(v: vec3<f32>, ax: f32, ay: f32) -> f32 {
    let vz = abs(v.z);
    if (vz < 1e-6) {
        return 0.0;
    }
    let a2 = (ax * v.x) * (ax * v.x) + (ay * v.y) * (ay * v.y);
    return 0.5 * (sqrt(1.0 + a2 / (vz * vz)) - 1.0);
}

fn smith_g1_aniso(v: vec3<f32>, ax: f32, ay: f32) -> f32 {
    return 1.0 / (1.0 + smith_lambda_aniso(v, ax, ay));
}

fn smith_g2_aniso(wo: vec3<f32>, wi: vec3<f32>, ax: f32, ay: f32) -> f32 {
    return 1.0 / (1.0 + smith_lambda_aniso(wo, ax, ay) + smith_lambda_aniso(wi, ax, ay));
}

fn gtr1_d(n_dot_h: f32, alpha: f32) -> f32 {
    if (alpha >= 0.999) {
        return INV_PI;
    }
    let a2 = max(alpha * alpha, 1e-6);
    let t = 1.0 + (a2 - 1.0) * n_dot_h * n_dot_h;
    return (1.0 - a2) / max(-PI * log(a2) * t, 1e-8);
}

fn smith_g1_ggx_iso(n_dot_v: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let c = max(n_dot_v, 1e-5);
    return (2.0 * c) / (c + sqrt(a2 + (1.0 - a2) * c * c));
}

// Heitz (2018) Sampling the GGX Distribution of Visible Normals
fn sample_ggx_vndf_aniso(ve: vec3<f32>, ax: f32, ay: f32, u2: vec2<f32>) -> vec3<f32> {
    let vh = safe_normalize(vec3<f32>(ax * ve.x, ay * ve.y, max(ve.z, 1e-5)), vec3<f32>(0.0, 0.0, 1.0));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1 = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(lensq), lensq > 1e-8);
    let t2 = cross(vh, t1);

    let r = sqrt(clamp(u2.x, 0.0, 0.999999));
    let phi = TWO_PI * u2.y;
    let p1 = r * cos(phi);
    var p2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(0.0, 1.0 - p1 * p1)) + s * p2;

    let nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
    return safe_normalize(vec3<f32>(ax * nh.x, ay * nh.y, max(0.0, nh.z)), vec3<f32>(0.0, 0.0, 1.0));
}

fn sample_gtr1(alpha: f32, u2: vec2<f32>) -> vec3<f32> {
    if (alpha >= 0.999) {
        return sample_cosine_hemisphere(u2);
    }
    let a2 = max(alpha * alpha, 1e-6);
    let cos_theta = sqrt(clamp((1.0 - pow(a2, 1.0 - u2.x)) / max(1.0 - a2, 1e-6), 0.0, 1.0));
    let sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
    let phi = TWO_PI * u2.y;
    return vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta);
}

fn sample_cosine_hemisphere(u2: vec2<f32>) -> vec3<f32> {
    let r = sqrt(clamp(u2.x, 0.0, 1.0));
    let phi = TWO_PI * u2.y;
    return vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - u2.x)));
}

fn disney_aniso_alphas(roughness: f32, anisotropic: f32) -> vec2<f32> {
    let r2 = max(roughness * roughness, 0.0004);
    let aspect = sqrt(max(1.0 - 0.9 * anisotropic, 0.05));
    return vec2<f32>(clamp(r2 / aspect, 0.0004, 1.0), clamp(r2 * aspect, 0.0004, 1.0));
}

fn disney_lobe_weights(mat: UnpackedMaterial) -> vec4<f32> {
    let trans_w = (1.0 - mat.metallic) * mat.transmission;
    let opaque_w = 1.0 - trans_w;
    let diff_luma = max(luminance(mat.base_color) + 0.25 * mat.sheen, 0.1);
    let diff_w = (1.0 - mat.metallic) * opaque_w * diff_luma;
    let spec_w = opaque_w * mix(max(0.08 * mat.specular, 0.08), 1.0, mat.metallic);
    let coat_w = 0.25 * mat.clearcoat;
    let glass_w = trans_w;
    let sum = max(diff_w + spec_w + coat_w + glass_w, 1e-6);
    return vec4<f32>(diff_w, spec_w, coat_w, glass_w) / sum;
}

fn make_shading_frame(n_eff: vec3<f32>, tangent_hint: vec3<f32>) -> mat3x3<f32> {
    var t = tangent_hint - n_eff * dot(tangent_hint, n_eff);
    if (dot(t, t) < 1e-6) {
        return build_onb(n_eff);
    }
    t = normalize(t);
    let b = cross(n_eff, t);
    return mat3x3<f32>(t, b, n_eff);
}

fn eval_disney_bsdf_local(
    mat: UnpackedMaterial,
    n_eff: vec3<f32>,
    frame: mat3x3<f32>,
    wo: vec3<f32>,
    wi: vec3<f32>,
    wo_l: vec3<f32>,
    probs: vec4<f32>,
    alphas: vec2<f32>,
    eta: f32
) -> BsdfEval {
    var res: BsdfEval;
    res.f = vec3<f32>(0.0);
    res.pdf = 0.0;

    let n_dot_o = dot(n_eff, wo);
    let n_dot_i = dot(n_eff, wi);
    if (n_dot_o <= 1e-5) {
        return res;
    }

    let wi_l = vec3<f32>(dot(wi, frame[0]), dot(wi, frame[1]), dot(wi, frame[2]));

    // Transmission hemisphere
    if (n_dot_i <= 0.0) {
        if (mat.transmission <= 0.01 || mat.metallic >= 0.99) {
            return res;
        }
        let abs_i = max(-n_dot_i, 1e-5);
        let alpha_g = max(mat.roughness * mat.roughness, 0.0004);
        var h_l = -(wo_l + wi_l / eta);
        if (dot(h_l, h_l) < 1e-8) {
            return res;
        }
        h_l = normalize(h_l);
        if (h_l.z < 0.0) {
            h_l = -h_l;
        }
        let oh = dot(wo_l, h_l);
        let ih = dot(wi_l, h_l);
        if (oh * ih >= 0.0) {
            return res;
        }
        let fresnel = fresnel_dielectric(oh, eta);
        let d = ggx_aniso_d(h_l, alpha_g, alpha_g);
        let g1 = smith_g1_aniso(wo_l, alpha_g, alpha_g);
        let g2 = smith_g2_aniso(wo_l, wi_l, alpha_g, alpha_g);
        let sqrt_denom = eta * oh + ih;
        let dwh_dwi = abs(ih) / max(sqrt_denom * sqrt_denom, 1e-8);
        let f_t = mat.base_color * (1.0 - fresnel) * d * g2 * abs(oh) * dwh_dwi / max(n_dot_o * abs_i, 1e-5);
        let pdf_t = probs.w * (1.0 - fresnel) * (g1 * max(oh, 0.0) * d / max(n_dot_o, 1e-5)) * dwh_dwi;
        res.f = f_t * (1.0 - mat.metallic) * mat.transmission;
        res.pdf = max(pdf_t, 0.0);
        return res;
    }

    let h = safe_normalize(wo + wi, n_eff);
    let h_l = vec3<f32>(dot(h, frame[0]), dot(h, frame[1]), dot(h, frame[2]));
    let n_dot_h = max(h_l.z, 1e-5);
    let l_dot_h = max(dot(wi, h), 0.0);

    let lum = luminance(mat.base_color);
    let c_tint = select(vec3<f32>(1.0), mat.base_color / lum, lum > 1e-4);

    var f_total = vec3<f32>(0.0);
    var pdf_total = 0.0;

    // 1. Diffuse + Subsurface + Sheen
    let diff_scale = (1.0 - mat.metallic) * (1.0 - mat.transmission);
    if (diff_scale > 0.0) {
        let fl = schlick_weight(n_dot_i);
        let fv = schlick_weight(n_dot_o);
        let fd90 = 0.5 + 2.0 * mat.roughness * l_dot_h * l_dot_h;
        let fd = mix(1.0, fd90, fl) * mix(1.0, fd90, fv);
        let f_diff = mat.base_color * INV_PI * fd;

        let fss90 = mat.roughness * l_dot_h * l_dot_h;
        let fss = mix(1.0, fss90, fl) * mix(1.0, fss90, fv);
        let ss = 1.25 * (fss * (1.0 / max(n_dot_i + n_dot_o, 1e-4) - 0.5) + 0.5);
        let f_ss = mat.base_color * INV_PI * ss;

        let c_sheen = mix(vec3<f32>(1.0), c_tint, mat.sheen_tint);
        let f_sheen = mat.sheen * c_sheen * schlick_weight(l_dot_h);

        f_total = f_total + diff_scale * (mix(f_diff, f_ss, mat.subsurface) + f_sheen);
        pdf_total = pdf_total + probs.x * (n_dot_i * INV_PI);
    }

    // 2. Anisotropic GGX Specular (opaque + conductor)
    let trans_w = (1.0 - mat.metallic) * mat.transmission;
    let opaque_w = 1.0 - trans_w;
    if (opaque_w > 0.0) {
        let spec_tint_col = mix(vec3<f32>(1.0), c_tint, mat.specular_tint);
        let f0_dielectric = 0.08 * mat.specular * spec_tint_col;
        let f0 = mix(f0_dielectric, mat.base_color, mat.metallic);
        let f_spec_fres = fresnel_schlick_vec3(f0, l_dot_h);

        let d = ggx_aniso_d(h_l, alphas.x, alphas.y);
        let g1 = smith_g1_aniso(wo_l, alphas.x, alphas.y);
        let g2 = smith_g2_aniso(wo_l, wi_l, alphas.x, alphas.y);

        f_total = f_total + opaque_w * f_spec_fres * d * g2 / max(4.0 * n_dot_o * n_dot_i, 1e-5);
        pdf_total = pdf_total + probs.y * (g1 * d / max(4.0 * n_dot_o, 1e-5));
    }

    // 2b. Dielectric reflection contribution when transmissive
    if (trans_w > 0.01) {
        let alpha_g = max(mat.roughness * mat.roughness, 0.0004);
        let fresnel = fresnel_dielectric(l_dot_h, eta);
        let d = ggx_aniso_d(h_l, alpha_g, alpha_g);
        let g1 = smith_g1_aniso(wo_l, alpha_g, alpha_g);
        let g2 = smith_g2_aniso(wo_l, wi_l, alpha_g, alpha_g);
        f_total = f_total + trans_w * fresnel * d * g2 / max(4.0 * n_dot_o * n_dot_i, 1e-5);
        pdf_total = pdf_total + probs.w * fresnel * (g1 * d / max(4.0 * n_dot_o, 1e-5));
    }

    // 3. Clearcoat (GTR1, F0 = 0.04)
    if (mat.clearcoat > 0.0) {
        let alpha_c = clamp(mat.clearcoat_roughness * mat.clearcoat_roughness, 0.001, 1.0);
        let dc = gtr1_d(n_dot_h, alpha_c);
        let fc = fresnel_schlick_f32(0.04, l_dot_h);
        let gc = smith_g1_ggx_iso(n_dot_o, 0.25) * smith_g1_ggx_iso(n_dot_i, 0.25);
        f_total = f_total + 0.25 * mat.clearcoat * fc * dc * gc / max(4.0 * n_dot_o * n_dot_i, 1e-5);
        pdf_total = pdf_total + probs.z * (dc * n_dot_h / max(4.0 * l_dot_h, 1e-5));
    }

    res.f = max(f_total, vec3<f32>(0.0));
    res.pdf = max(pdf_total, 0.0);
    return res;
}

fn eval_disney_bsdf(
    mat: UnpackedMaterial,
    n_shad: vec3<f32>,
    tangent: vec3<f32>,
    wo: vec3<f32>,
    wi: vec3<f32>,
    front_face: bool
) -> BsdfEval {
    let n_eff = select(-n_shad, n_shad, dot(n_shad, wo) >= 0.0);
    if (dot(n_eff, wo) <= 1e-5) {
        return BsdfEval(vec3<f32>(0.0), 0.0);
    }
    let frame = make_shading_frame(n_eff, tangent);
    let wo_l = vec3<f32>(dot(wo, frame[0]), dot(wo, frame[1]), dot(wo, frame[2]));
    let probs = disney_lobe_weights(mat);
    let alphas = disney_aniso_alphas(mat.roughness, mat.anisotropic);
    let eta = select(mat.ior, 1.0 / mat.ior, front_face);
    return eval_disney_bsdf_local(mat, n_eff, frame, wo, wi, wo_l, probs, alphas, eta);
}

fn sample_disney_bsdf(
    mat: UnpackedMaterial,
    n_shad: vec3<f32>,
    tangent: vec3<f32>,
    wo: vec3<f32>,
    front_face: bool,
    rng: ptr<function, u32>
) -> BsdfSample {
    var out: BsdfSample;
    out.wi = wo;
    out.weight = vec3<f32>(0.0);
    out.pdf = 0.0;
    out.is_delta = false;
    out.lobe = 0u;

    let n_eff = select(-n_shad, n_shad, dot(n_shad, wo) >= 0.0);
    let frame = make_shading_frame(n_eff, tangent);
    let wo_l = vec3<f32>(dot(wo, frame[0]), dot(wo, frame[1]), max(dot(wo, frame[2]), 1e-4));
    let probs = disney_lobe_weights(mat);
    let alphas = disney_aniso_alphas(mat.roughness, mat.anisotropic);
    let eta = select(mat.ior, 1.0 / mat.ior, front_face);

    let r_lobe = rand01(rng);
    let u2 = rand2(rng);

    var wi_l: vec3<f32>;
    var is_refract = false;

    if (r_lobe < probs.x) {
        out.lobe = 1u;
        wi_l = sample_cosine_hemisphere(u2);
    } else if (r_lobe < probs.x + probs.y) {
        out.lobe = 2u;
        let h_l = sample_ggx_vndf_aniso(wo_l, alphas.x, alphas.y, u2);
        wi_l = reflect(-wo_l, h_l);
        if (mat.roughness < 0.05 && mat.metallic > 0.8) {
            out.is_delta = true;
        }
    } else if (r_lobe < probs.x + probs.y + probs.z) {
        out.lobe = 3u;
        let alpha_c = clamp(mat.clearcoat_roughness * mat.clearcoat_roughness, 0.001, 1.0);
        let h_l = sample_gtr1(alpha_c, u2);
        wi_l = reflect(-wo_l, h_l);
        if (mat.clearcoat_roughness < 0.04) {
            out.is_delta = true;
        }
    } else {
        out.lobe = 4u;
        let alpha_g = max(mat.roughness * mat.roughness, 0.0004);
        let h_l = sample_ggx_vndf_aniso(wo_l, alpha_g, alpha_g, u2);
        let cos_oh = dot(wo_l, h_l);
        let fresnel = fresnel_dielectric(cos_oh, eta);
        if (alpha_g < 0.004) {
            out.is_delta = true;
        }
        if (rand01(rng) < fresnel) {
            wi_l = reflect(-wo_l, h_l);
        } else {
            let refr = refract(-wo_l, h_l, eta);
            if (dot(refr, refr) < 1e-6) {
                wi_l = reflect(-wo_l, h_l);
            } else {
                wi_l = normalize(refr);
                is_refract = true;
            }
        }
    }

    let wi = safe_normalize(frame * wi_l, n_eff);
    out.wi = wi;

    if (is_refract) {
        let alpha_g = max(mat.roughness * mat.roughness, 0.0004);
        if (alpha_g < 0.002) {
            // Sharp crystal glass refraction: exact Fresnel already accounted for by branch probability.
            out.weight = mat.base_color / max(probs.w, 1e-4);
            out.pdf = 1e6;
            out.is_delta = true;
            return out;
        }
        let ev = eval_disney_bsdf_local(mat, n_eff, frame, wo, wi, wo_l, probs, alphas, eta);
        if (ev.pdf <= 1e-6) {
            return out;
        }
        out.pdf = ev.pdf;
        out.weight = ev.f * abs(dot(n_eff, wi)) / ev.pdf;
        return out;
    }

    if (dot(wi, n_eff) <= 1e-5) {
        return out;
    }

    let ev = eval_disney_bsdf_local(mat, n_eff, frame, wo, wi, wo_l, probs, alphas, eta);
    if (ev.pdf <= 1e-6) {
        return out;
    }
    out.pdf = ev.pdf;
    out.weight = ev.f * abs(dot(n_eff, wi)) / ev.pdf;
    return out;
}

// -----------------------------------------------------------------------------
// Shared Next-Event Estimation (Sun + Analytic Lights + Emissive Tris + Sky)
// -----------------------------------------------------------------------------

fn sample_cone(dir: vec3<f32>, cos_max: f32, u2: vec2<f32>) -> vec3<f32> {
    let cos_theta = mix(cos_max, 1.0, u2.x);
    let sin_theta = sqrt(max(0.0, 1.0 - cos_theta * cos_theta));
    let phi = TWO_PI * u2.y;
    let local_d = vec3<f32>(sin_theta * cos(phi), sin_theta * sin(phi), cos_theta);
    return safe_normalize(build_onb(dir) * local_d, dir);
}

fn emissive_hit_pdf_solid(emission: vec3<f32>, dist: f32, cos_em: f32) -> f32 {
    if (u.counts.z == 0u) {
        return 0.0;
    }
    let e0 = emissive_tris[0];
    let p0 = max(e0.v0_area.w * luminance(e0.emission_pad.xyz) * PI, 1e-12);
    let inv_total_power = e0.v2_pad.w / p0;
    let pdf_area = luminance(emission) * PI * inv_total_power;
    return pdf_area * (dist * dist) / max(cos_em, 1e-6);
}

fn eval_nee_sun(
    shadow_origin: vec3<f32>,
    n_eff: vec3<f32>,
    shad_eff: vec3<f32>,
    tangent: vec3<f32>,
    wo: vec3<f32>,
    mat: UnpackedMaterial,
    front_face: bool,
    p_select: f32,
    rng: ptr<function, u32>
) -> vec3<f32> {
    let sun_intensity = max(u.sun_dir_elev.w, 0.0);
    if (sun_intensity <= 0.0) {
        return vec3<f32>(0.0);
    }
    let sun_dir = safe_normalize(u.sun_dir_elev.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let wi = sample_cone(sun_dir, COS_SUN_ANGLE, rand2(rng));
    let ndotl = dot(shad_eff, wi);
    if (ndotl <= 0.0 || dot(n_eff, wi) <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ev = eval_disney_bsdf(mat, shad_eff, tangent, wo, wi, front_face);
    if (ev.pdf <= 1e-6 || trace_shadow_ray(shadow_origin, wi, 1e20)) {
        return vec3<f32>(0.0);
    }
    let pdf_solid = 1.0 / SUN_SOLID_ANGLE;
    let pdf_nee = p_select * pdf_solid;
    let sun_rad = sun_color_from_dir(sun_dir) * (sun_intensity * pdf_solid);
    let w_mis = power_heuristic(pdf_nee, ev.pdf);
    return ev.f * ndotl * sun_rad * (w_mis / pdf_nee);
}

fn eval_nee_analytic(
    pos: vec3<f32>,
    shadow_origin: vec3<f32>,
    n_eff: vec3<f32>,
    shad_eff: vec3<f32>,
    tangent: vec3<f32>,
    wo: vec3<f32>,
    mat: UnpackedMaterial,
    front_face: bool,
    light_idx: u32,
    p_select: f32,
    rng: ptr<function, u32>
) -> vec3<f32> {
    let light = lights[light_idx];
    let kind = u32(light.pos_kind.w + 0.5);
    let l_col = light.color_intensity.xyz * light.color_intensity.w;
    var wi = vec3<f32>(0.0, 1.0, 0.0);
    var max_dist = 1e20;
    var atten = 0.0;

    if (kind == 3u) {
        wi = safe_normalize(-light.dir_range.xyz, vec3<f32>(0.0, 1.0, 0.0));
        atten = 1.0;
    } else if (kind == 0u || kind == 1u) {
        let to_l = light.pos_kind.xyz - pos;
        let dist2 = max(dot(to_l, to_l), 1e-5);
        let dist = sqrt(dist2);
        wi = to_l / dist;
        max_dist = dist - 1e-3;
        let range = max(light.dir_range.w, 0.01);
        let win = max(0.0, 1.0 - pow(dist / range, 4.0));
        atten = (win * win) / dist2;
        if (kind == 1u) {
            let cos_a = dot(-wi, safe_normalize(light.dir_range.xyz, vec3<f32>(0.0, -1.0, 0.0)));
            let cos_in = light.extra.x;
            let cos_out = light.extra.y;
            atten = atten * clamp((cos_a - cos_out) / max(cos_in - cos_out, 1e-4), 0.0, 1.0);
        }
    } else if (kind == 2u) {
        let fwd = safe_normalize(light.dir_range.xyz, vec3<f32>(0.0, -1.0, 0.0));
        let frame = build_onb(fwd);
        let u2 = rand2(rng) - vec2<f32>(0.5);
        let sample_p = light.pos_kind.xyz + frame[0] * (u2.x * light.extra.x) + frame[1] * (u2.y * light.extra.y);
        let to_l = sample_p - pos;
        let dist2 = max(dot(to_l, to_l), 1e-5);
        let dist = sqrt(dist2);
        wi = to_l / dist;
        max_dist = dist - 1e-3;
        let cos_l = max(dot(fwd, -wi), 0.0);
        let area = max(light.extra.z, 1e-5);
        atten = (cos_l * area) / dist2;
    }

    let ndotl = dot(shad_eff, wi);
    if (atten <= 0.0 || ndotl <= 0.0 || dot(n_eff, wi) <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ev = eval_disney_bsdf(mat, shad_eff, tangent, wo, wi, front_face);
    if (ev.pdf <= 1e-6 || trace_shadow_ray(shadow_origin, wi, max_dist)) {
        return vec3<f32>(0.0);
    }
    // Analytic scene lights are disjoint from mesh BSDF hits -> w_mis = 1.0
    return ev.f * ndotl * l_col * (atten / p_select);
}

fn sample_emissive_tri_idx(rng: ptr<function, u32>) -> u32 {
    let n = u.counts.z;
    let i = min(u32(rand01(rng) * f32(n)), n - 1u);
    let tri = emissive_tris[i];
    let pick = rand01(rng);
    return select(bitcast<u32>(tri.emission_pad.w), i, pick < tri.v1_cdf.w);
}

fn eval_nee_emissive(
    pos: vec3<f32>,
    shadow_origin: vec3<f32>,
    n_eff: vec3<f32>,
    shad_eff: vec3<f32>,
    tangent: vec3<f32>,
    wo: vec3<f32>,
    mat: UnpackedMaterial,
    front_face: bool,
    p_select: f32,
    rng: ptr<function, u32>
) -> vec3<f32> {
    let num_em = u.counts.z;
    if (num_em == 0u) {
        return vec3<f32>(0.0);
    }
    let lo = sample_emissive_tri_idx(rng);
    let em = emissive_tris[lo];
    let u2 = rand2(rng);
    let su0 = sqrt(u2.x);
    let b0 = 1.0 - su0;
    let b1 = u2.y * su0;
    let b2 = 1.0 - b0 - b1;
    let v0 = em.v0_area.xyz;
    let v1 = em.v1_cdf.xyz;
    let v2 = em.v2_pad.xyz;
    let sample_p = v0 * b0 + v1 * b1 + v2 * b2;
    let em_n = safe_normalize(cross(v1 - v0, v2 - v0), vec3<f32>(0.0, 1.0, 0.0));

    let to_l = sample_p - pos;
    let dist2 = max(dot(to_l, to_l), 1e-5);
    let dist = sqrt(dist2);
    let wi = to_l / dist;
    let ndotl = dot(shad_eff, wi);
    let cos_em = abs(dot(em_n, -wi));
    let pdf_area = em.v2_pad.w / max(em.v0_area.w, 1e-8);
    let pdf_solid = pdf_area * dist2 / max(cos_em, 1e-6);
    let pdf_nee = p_select * pdf_solid;

    if (ndotl <= 0.0 || dot(n_eff, wi) <= 0.0 || cos_em <= 1e-5 || pdf_nee <= 1e-8) {
        return vec3<f32>(0.0);
    }
    let ev = eval_disney_bsdf(mat, shad_eff, tangent, wo, wi, front_face);
    if (ev.pdf <= 1e-6 || trace_shadow_ray(shadow_origin, wi, dist - 2e-3)) {
        return vec3<f32>(0.0);
    }
    let w_mis = power_heuristic(pdf_nee, ev.pdf);
    return ev.f * ndotl * em.emission_pad.xyz * (w_mis / pdf_nee);
}

fn eval_nee_sky(
    shadow_origin: vec3<f32>,
    n_eff: vec3<f32>,
    shad_eff: vec3<f32>,
    tangent: vec3<f32>,
    wo: vec3<f32>,
    mat: UnpackedMaterial,
    front_face: bool,
    p_select: f32,
    rng: ptr<function, u32>
) -> vec3<f32> {
    if (u.sky_dof.x <= 0.0) {
        return vec3<f32>(0.0);
    }
    let frame = build_onb(shad_eff);
    let wi = safe_normalize(frame * sample_cosine_hemisphere(rand2(rng)), shad_eff);
    let ndotl = dot(shad_eff, wi);
    if (ndotl <= 0.0 || dot(n_eff, wi) <= 0.0) {
        return vec3<f32>(0.0);
    }
    let pdf_nee = p_select * ndotl * INV_PI;
    let ev = eval_disney_bsdf(mat, shad_eff, tangent, wo, wi, front_face);
    if (pdf_nee <= 1e-6 || ev.pdf <= 1e-6 || trace_shadow_ray(shadow_origin, wi, 1e20)) {
        return vec3<f32>(0.0);
    }
    let sky_rad = eval_sky(wi, false);
    let w_mis = power_heuristic(pdf_nee, ev.pdf);
    return ev.f * ndotl * sky_rad * (w_mis / pdf_nee);
}

fn suffix_nee_probs() -> vec3<f32> {
    let w_sun = select(0.0, 0.45, max(u.sun_dir_elev.w, 0.0) > 0.0);
    let w_lights = select(0.0, 0.30, u.counts.y > 0u);
    let w_em = select(0.0, 0.25, u.counts.z > 0u);
    let w_tot = w_sun + w_lights + w_em;
    if (w_tot <= 0.0) {
        return vec3<f32>(0.0);
    }
    return vec3<f32>(w_sun, w_lights, w_em) / w_tot;
}

// Fast 1-shadow-ray NEE for multi-bounce paths & ReSTIR-PT suffix bounces (sky handled by BSDF MIS).
fn eval_nee_suffix_one(
    pos: vec3<f32>,
    geom_n: vec3<f32>,
    shad_n: vec3<f32>,
    tangent: vec3<f32>,
    wo: vec3<f32>,
    mat: UnpackedMaterial,
    front_face: bool,
    rng: ptr<function, u32>
) -> vec3<f32> {
    let p = suffix_nee_probs();
    if (p.x + p.y + p.z <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_eff = select(-geom_n, geom_n, dot(geom_n, wo) >= 0.0);
    let shad_eff = select(-shad_n, shad_n, dot(shad_n, wo) >= 0.0);
    let pick = rand01(rng);

    var wi = vec3<f32>(0.0, 1.0, 0.0);
    var max_dist = 1e20;
    var li_rad = vec3<f32>(0.0);
    var pdf_nee = 1.0;
    var use_mis = true;

    if (pick < p.x) {
        let sun_intensity = max(u.sun_dir_elev.w, 0.0);
        let sun_dir = safe_normalize(u.sun_dir_elev.xyz, vec3<f32>(0.0, 1.0, 0.0));
        wi = sample_cone(sun_dir, COS_SUN_ANGLE, rand2(rng));
        let pdf_solid = 1.0 / SUN_SOLID_ANGLE;
        pdf_nee = p.x * pdf_solid;
        li_rad = sun_color_from_dir(sun_dir) * (sun_intensity * pdf_solid);
    } else if (pick < p.x + p.y) {
        use_mis = false;
        let num_lights = u.counts.y;
        let li = min(u32(rand01(rng) * f32(num_lights)), num_lights - 1u);
        let light = lights[li];
        let kind = u32(light.pos_kind.w + 0.5);
        let l_col = light.color_intensity.xyz * light.color_intensity.w;
        var atten = 0.0;
        if (kind == 3u) {
            wi = safe_normalize(-light.dir_range.xyz, vec3<f32>(0.0, 1.0, 0.0));
            atten = 1.0;
        } else if (kind == 0u || kind == 1u) {
            let to_l = light.pos_kind.xyz - pos;
            let dist2 = max(dot(to_l, to_l), 1e-5);
            let dist = sqrt(dist2);
            wi = to_l / dist;
            max_dist = dist - 1e-3;
            let range = max(light.dir_range.w, 0.01);
            let win = max(0.0, 1.0 - pow(dist / range, 4.0));
            atten = (win * win) / dist2;
            if (kind == 1u) {
                let cos_a = dot(-wi, safe_normalize(light.dir_range.xyz, vec3<f32>(0.0, -1.0, 0.0)));
                atten = atten * clamp((cos_a - light.extra.y) / max(light.extra.x - light.extra.y, 1e-4), 0.0, 1.0);
            }
        } else if (kind == 2u) {
            let fwd = safe_normalize(light.dir_range.xyz, vec3<f32>(0.0, -1.0, 0.0));
            let frame = build_onb(fwd);
            let u2 = rand2(rng) - vec2<f32>(0.5);
            let sample_p = light.pos_kind.xyz + frame[0] * (u2.x * light.extra.x) + frame[1] * (u2.y * light.extra.y);
            let to_l = sample_p - pos;
            let dist2 = max(dot(to_l, to_l), 1e-5);
            let dist = sqrt(dist2);
            wi = to_l / dist;
            max_dist = dist - 1e-3;
            let cos_l = max(dot(fwd, -wi), 0.0);
            atten = (cos_l * max(light.extra.z, 1e-5)) / dist2;
        }
        li_rad = l_col * atten;
        pdf_nee = p.y / f32(num_lights);
    } else {
        let lo = sample_emissive_tri_idx(rng);
        let em = emissive_tris[lo];
        let u2 = rand2(rng);
        let su0 = sqrt(u2.x);
        let b0 = 1.0 - su0;
        let b1 = u2.y * su0;
        let b2 = 1.0 - b0 - b1;
        let v0 = em.v0_area.xyz;
        let v1 = em.v1_cdf.xyz;
        let v2 = em.v2_pad.xyz;
        let sample_p = v0 * b0 + v1 * b1 + v2 * b2;
        let em_n = safe_normalize(cross(v1 - v0, v2 - v0), vec3<f32>(0.0, 1.0, 0.0));
        let to_l = sample_p - pos;
        let dist2 = max(dot(to_l, to_l), 1e-5);
        let dist = sqrt(dist2);
        wi = to_l / dist;
        max_dist = dist - 2e-3;
        let cos_em = abs(dot(em_n, -wi));
        let pdf_area = em.v2_pad.w / max(em.v0_area.w, 1e-8);
        pdf_nee = p.z * (pdf_area * dist2 / max(cos_em, 1e-6));
        li_rad = select(vec3<f32>(0.0), em.emission_pad.xyz, cos_em > 1e-5);
    }

    let ndotl = dot(shad_eff, wi);
    if (ndotl <= 0.0 || dot(n_eff, wi) <= 0.0 || pdf_nee <= 1e-8 || max(li_rad.x, max(li_rad.y, li_rad.z)) <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ev = eval_disney_bsdf(mat, shad_eff, tangent, wo, wi, front_face);
    if (ev.pdf <= 1e-6 || trace_shadow_ray(pos + n_eff * 1e-3, wi, max_dist)) {
        return vec3<f32>(0.0);
    }
    let w_mis = select(1.0, power_heuristic(pdf_nee, ev.pdf), use_mis);
    return clamp_radiance(ev.f * ndotl * li_rad * (w_mis / pdf_nee), 0.0);
}

// Unified primary-hit NEE for ReSTIR-PT prefix: 8-candidate RIS over Sun + local + emissive lights -> 1 shadow ray.
fn eval_nee_primary_ris(
    pos: vec3<f32>,
    geom_n: vec3<f32>,
    shad_n: vec3<f32>,
    tangent: vec3<f32>,
    wo: vec3<f32>,
    mat: UnpackedMaterial,
    front_face: bool,
    p_sun_mis_out: ptr<function, f32>,
    p_em_mis_out: ptr<function, f32>,
    rng: ptr<function, u32>
) -> vec3<f32> {
    let n_eff = select(-geom_n, geom_n, dot(geom_n, wo) >= 0.0);
    let shad_eff = select(-shad_n, shad_n, dot(shad_n, wo) >= 0.0);
    let shadow_origin = pos + n_eff * 1e-3;

    let sun_intensity = max(u.sun_dir_elev.w, 0.0);
    let num_lights = u.counts.y;
    let num_em = u.counts.z;
    let w_sun = select(0.0, 0.45, sun_intensity > 0.0);
    let w_lights = select(0.0, 0.30, num_lights > 0u);
    let w_em = select(0.0, 0.25, num_em > 0u);
    let w_tot = w_sun + w_lights + w_em;
    if (w_tot <= 0.0) {
        *p_sun_mis_out = 0.0;
        *p_em_mis_out = 0.0;
        return vec3<f32>(0.0);
    }

    let p_sun = w_sun / w_tot;
    let p_lights = w_lights / w_tot;
    let p_em = w_em / w_tot;
    *p_sun_mis_out = p_sun;
    *p_em_mis_out = p_em;

    let sun_dir = safe_normalize(u.sun_dir_elev.xyz, vec3<f32>(0.0, 1.0, 0.0));
    let frame = make_shading_frame(shad_eff, tangent);
    let wo_l = vec3<f32>(dot(wo, frame[0]), dot(wo, frame[1]), dot(wo, frame[2]));
    let probs = disney_lobe_weights(mat);
    let alphas = disney_aniso_alphas(mat.roughness, mat.anisotropic);
    let eta = select(mat.ior, 1.0 / mat.ior, front_face);

    let m_ris = 8u;
    var w_sum = 0.0;
    var best_rad = vec3<f32>(0.0);
    var best_target = 0.0;
    var best_wi = vec3<f32>(0.0, 1.0, 0.0);
    var best_dist = 0.0;

    for (var c = 0u; c < m_ris; c = c + 1u) {
        var wi = vec3<f32>(0.0, 1.0, 0.0);
        var max_dist = 1e20;
        var li_rad = vec3<f32>(0.0);
        var source_pdf = 1.0;
        var use_mis = true;

        let pick = rand01(rng);
        if (pick < p_sun) {
            wi = sample_cone(sun_dir, COS_SUN_ANGLE, rand2(rng));
            let pdf_solid = 1.0 / SUN_SOLID_ANGLE;
            source_pdf = p_sun * pdf_solid;
            li_rad = sun_color_from_dir(sun_dir) * (sun_intensity * pdf_solid);
        } else if (pick < p_sun + p_lights) {
            use_mis = false;
            let li = min(u32(rand01(rng) * f32(num_lights)), num_lights - 1u);
            let light = lights[li];
            let kind = u32(light.pos_kind.w + 0.5);
            let l_col = light.color_intensity.xyz * light.color_intensity.w;
            var atten = 0.0;
            if (kind == 3u) {
                wi = safe_normalize(-light.dir_range.xyz, vec3<f32>(0.0, 1.0, 0.0));
                atten = 1.0;
            } else if (kind == 0u || kind == 1u) {
                let to_l = light.pos_kind.xyz - pos;
                let dist2 = max(dot(to_l, to_l), 1e-5);
                let dist = sqrt(dist2);
                wi = to_l / dist;
                max_dist = dist - 1e-3;
                let range = max(light.dir_range.w, 0.01);
                let win = max(0.0, 1.0 - pow(dist / range, 4.0));
                atten = (win * win) / dist2;
                if (kind == 1u) {
                    let cos_a = dot(-wi, safe_normalize(light.dir_range.xyz, vec3<f32>(0.0, -1.0, 0.0)));
                    atten = atten * clamp((cos_a - light.extra.y) / max(light.extra.x - light.extra.y, 1e-4), 0.0, 1.0);
                }
            } else if (kind == 2u) {
                let fwd = safe_normalize(light.dir_range.xyz, vec3<f32>(0.0, -1.0, 0.0));
                let lfr = build_onb(fwd);
                let u2 = rand2(rng) - vec2<f32>(0.5);
                let sample_p = light.pos_kind.xyz + lfr[0] * (u2.x * light.extra.x) + lfr[1] * (u2.y * light.extra.y);
                let to_l = sample_p - pos;
                let dist2 = max(dot(to_l, to_l), 1e-5);
                let dist = sqrt(dist2);
                wi = to_l / dist;
                max_dist = dist - 1e-3;
                let cos_l = max(dot(fwd, -wi), 0.0);
                atten = (cos_l * max(light.extra.z, 1e-5)) / dist2;
            }
            li_rad = l_col * atten;
            source_pdf = p_lights / f32(num_lights);
        } else {
            let lo = sample_emissive_tri_idx(rng);
            let em = emissive_tris[lo];
            let u2 = rand2(rng);
            let su0 = sqrt(u2.x);
            let b0 = 1.0 - su0;
            let b1 = u2.y * su0;
            let b2 = 1.0 - b0 - b1;
            let v0 = em.v0_area.xyz;
            let v1 = em.v1_cdf.xyz;
            let v2 = em.v2_pad.xyz;
            let sample_p = v0 * b0 + v1 * b1 + v2 * b2;
            let em_n = safe_normalize(cross(v1 - v0, v2 - v0), vec3<f32>(0.0, 1.0, 0.0));
            let to_l = sample_p - pos;
            let dist2 = max(dot(to_l, to_l), 1e-5);
            let dist = sqrt(dist2);
            wi = to_l / dist;
            max_dist = dist - 2e-3;
            let cos_em = abs(dot(em_n, -wi));
            let pdf_area = em.v2_pad.w / max(em.v0_area.w, 1e-8);
            source_pdf = p_em * pdf_area * dist2 / max(cos_em, 1e-6);
            li_rad = select(vec3<f32>(0.0), em.emission_pad.xyz, cos_em > 1e-5);
        }

        let ndotl = dot(shad_eff, wi);
        if (ndotl <= 0.0 || dot(n_eff, wi) <= 0.0 || source_pdf <= 1e-8 || max(li_rad.x, max(li_rad.y, li_rad.z)) <= 0.0) {
            continue;
        }
        let ev = eval_disney_bsdf_local(mat, shad_eff, frame, wo, wi, wo_l, probs, alphas, eta);
        if (ev.pdf <= 1e-6) {
            continue;
        }
        let w_mis = select(1.0, power_heuristic(source_pdf, ev.pdf), use_mis);
        let contrib = ev.f * ndotl * li_rad * w_mis;
        let target_p = luminance(contrib);
        let w_cand = select(0.0, target_p / source_pdf, target_p > 0.0);
        w_sum = w_sum + w_cand;
        if (w_sum > 0.0 && rand01(rng) * w_sum <= w_cand) {
            best_rad = contrib;
            best_target = target_p;
            best_wi = wi;
            best_dist = max_dist;
        }
    }

    if (best_target > 1e-10 && w_sum > 0.0) {
        if (!trace_shadow_ray(shadow_origin, best_wi, best_dist)) {
            return clamp_radiance(best_rad * (w_sum / (f32(m_ris) * best_target)), 0.0);
        }
    }

    return vec3<f32>(0.0);
}

fn eval_nee_direct(
    pos: vec3<f32>,
    geom_n: vec3<f32>,
    shad_n: vec3<f32>,
    tangent: vec3<f32>,
    wo: vec3<f32>,
    mat: UnpackedMaterial,
    front_face: bool,
    rng: ptr<function, u32>
) -> vec3<f32> {
    let n_eff = select(-geom_n, geom_n, dot(geom_n, wo) >= 0.0);
    let shad_eff = select(-shad_n, shad_n, dot(shad_n, wo) >= 0.0);
    let shadow_origin = pos + n_eff * 1e-3;
    var total = vec3<f32>(0.0);

    // 1. Physical Sun Disc
    total = total + eval_nee_sun(shadow_origin, n_eff, shad_eff, tangent, wo, mat, front_face, 1.0, rng);

    // 2. Analytic Scene Lights (pick 1 uniformly)
    let num_lights = u.counts.y;
    if (num_lights > 0u) {
        let li = min(u32(rand01(rng) * f32(num_lights)), num_lights - 1u);
        total = total + eval_nee_analytic(
            pos, shadow_origin, n_eff, shad_eff, tangent, wo, mat, front_face,
            li, 1.0 / f32(num_lights), rng
        );
    }

    // 3. Emissive Triangles (CDF importance sample 1 triangle)
    total = total + eval_nee_emissive(pos, shadow_origin, n_eff, shad_eff, tangent, wo, mat, front_face, 1.0, rng);

    // 4. Cosine-weighted Sky NEE with MIS
    total = total + eval_nee_sky(shadow_origin, n_eff, shad_eff, tangent, wo, mat, front_face, 1.0, rng);

    return clamp_radiance(total, 0.0);
}

fn random_light_source_count() -> u32 {
    let has_sun = select(0u, 1u, max(u.sun_dir_elev.w, 0.0) > 0.0);
    let has_sky = select(0u, 1u, max(u.sky_dof.x, 0.0) > 0.0);
    let has_emissive = select(0u, 1u, u.counts.z > 0u);
    return has_sun + u.counts.y + has_emissive + has_sky;
}

// Samples ONE random light source uniformly among active sources (Sun, each Analytic Light,
// Emissive Mesh Triangles, Sky) with MIS (Power Heuristic) for Pure Path Tracing.
fn eval_random_light_mis(
    pos: vec3<f32>,
    geom_n: vec3<f32>,
    shad_n: vec3<f32>,
    tangent: vec3<f32>,
    wo: vec3<f32>,
    mat: UnpackedMaterial,
    front_face: bool,
    rng: ptr<function, u32>
) -> vec3<f32> {
    let n_sources = random_light_source_count();
    if (n_sources == 0u) {
        return vec3<f32>(0.0);
    }

    let n_eff = select(-geom_n, geom_n, dot(geom_n, wo) >= 0.0);
    let shad_eff = select(-shad_n, shad_n, dot(shad_n, wo) >= 0.0);
    let shadow_origin = pos + n_eff * 1e-3;
    let p_select = 1.0 / f32(n_sources);
    let pick = min(u32(rand01(rng) * f32(n_sources)), n_sources - 1u);

    let has_sun = select(0u, 1u, max(u.sun_dir_elev.w, 0.0) > 0.0);
    let num_lights = u.counts.y;
    let has_emissive = select(0u, 1u, u.counts.z > 0u);
    let em_slot = has_sun + num_lights;
    let sky_slot = em_slot + has_emissive;

    var result = vec3<f32>(0.0);
    if (has_sun > 0u && pick == 0u) {
        result = eval_nee_sun(shadow_origin, n_eff, shad_eff, tangent, wo, mat, front_face, p_select, rng);
    } else if (pick >= has_sun && pick < em_slot) {
        result = eval_nee_analytic(
            pos, shadow_origin, n_eff, shad_eff, tangent, wo, mat, front_face,
            pick - has_sun, p_select, rng
        );
    } else if (has_emissive > 0u && pick == em_slot) {
        result = eval_nee_emissive(pos, shadow_origin, n_eff, shad_eff, tangent, wo, mat, front_face, p_select, rng);
    } else if (pick == sky_slot) {
        result = eval_nee_sky(shadow_origin, n_eff, shad_eff, tangent, wo, mat, front_face, p_select, rng);
    }

    return clamp_radiance(result, 0.0);
}
