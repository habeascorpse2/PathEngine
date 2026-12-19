//! Shader composition, bind group layouts, and compute pipeline creation.

use std::borrow::Cow;

const COMMON_WGSL: &str = include_str!("shaders/common.wgsl");
const DISNEY_BSDF_WGSL: &str = include_str!("shaders/disney_bsdf.wgsl");
const GBUFFER_WGSL: &str = include_str!("shaders/gbuffer.wgsl");
const PATHTRACE_WGSL: &str = include_str!("shaders/pathtrace.wgsl");
const RESTIR_DI_WGSL: &str = include_str!("shaders/restir_di.wgsl");
const RESTIR_PT_WGSL: &str = include_str!("shaders/restir_pt.wgsl");
const RESTIR_PT_UTIL_WGSL: &str = include_str!("shaders/restir_pt_util.wgsl");
const DENOISE_WGSL: &str = include_str!("shaders/denoise.wgsl");
const TAA_WGSL: &str = include_str!("shaders/taa.wgsl");
const TONEMAP_WGSL: &str = include_str!("shaders/tonemap.wgsl");
const RASTER_WGSL: &str = include_str!("shaders/raster.wgsl");

/// Compiled compute & render pipelines and shared bind group layouts for the renderer.
pub struct RendererPipelines {
    pub scene_bgl: wgpu::BindGroupLayout,
    pub gbuffer_bgl: wgpu::BindGroupLayout,
    pub pathtrace_bgl: wgpu::BindGroupLayout,
    pub restir_bgl: wgpu::BindGroupLayout,
    pub denoise_bgl: wgpu::BindGroupLayout,
    pub taa_bgl: wgpu::BindGroupLayout,
    pub tonemap_bgl: wgpu::BindGroupLayout,
    pub raster_bgl: wgpu::BindGroupLayout,

    pub gbuffer: wgpu::ComputePipeline,
    pub pt_nee: wgpu::ComputePipeline,
    pub pt_pure: wgpu::ComputePipeline,
    pub restir_di_initial: wgpu::ComputePipeline,
    pub restir_di_temporal: wgpu::ComputePipeline,
    pub restir_di_spatial_shade: wgpu::ComputePipeline,
    pub restir_pt_initial: wgpu::ComputePipeline,
    pub restir_pt_duplication_map: wgpu::ComputePipeline,
    pub restir_pt_temporal: wgpu::ComputePipeline,
    pub restir_pt_spatial_shade: wgpu::ComputePipeline,
    pub restir_pt_spatial_pair: wgpu::ComputePipeline,
    pub restir_pt_spatial_pair_copy: wgpu::ComputePipeline,
    pub restir_pt_finalize_replay_queue: wgpu::ComputePipeline,
    pub restir_pt_random_replay: wgpu::ComputePipeline,
    pub accum_progressive: wgpu::ComputePipeline,
    pub denoise_temporal: wgpu::ComputePipeline,
    pub denoise_atrous: wgpu::ComputePipeline,
    pub reblur_blur: wgpu::ComputePipeline,
    pub taa_resolve: wgpu::ComputePipeline,
    pub tonemap: wgpu::ComputePipeline,
    pub raster_sky: wgpu::RenderPipeline,
    pub raster_mesh: wgpu::RenderPipeline,
    pub raster_mesh_transparent: wgpu::RenderPipeline,
}

impl RendererPipelines {
    /// Composes WGSL modules and compiles all compute pipelines on `device`.
    pub fn new(device: &wgpu::Device) -> Self {
        let scene_bgl = create_scene_bgl(device);
        let gbuffer_bgl = create_gbuffer_bgl(device);
        let pathtrace_bgl = create_pathtrace_bgl(device);
        let restir_bgl = create_restir_bgl(device);
        let denoise_bgl = create_denoise_bgl(device);
        let taa_bgl = create_taa_bgl(device);
        let tonemap_bgl = create_tonemap_bgl(device);
        let raster_bgl = create_raster_bgl(device);

        let gbuffer_src = format!("{COMMON_WGSL}\n{GBUFFER_WGSL}");
        let pathtrace_src = format!("{COMMON_WGSL}\n{DISNEY_BSDF_WGSL}\n{PATHTRACE_WGSL}");
        let restir_di_src = format!("{COMMON_WGSL}\n{DISNEY_BSDF_WGSL}\n{RESTIR_DI_WGSL}");
        let restir_pt_src = format!("{COMMON_WGSL}\n{DISNEY_BSDF_WGSL}\n{RESTIR_PT_WGSL}");

        let gbuffer_mod = shader_module(device, "gbuffer_shader", &gbuffer_src);
        let pathtrace_mod = shader_module(device, "pathtrace_shader", &pathtrace_src);
        let restir_di_mod = shader_module(device, "restir_di_shader", &restir_di_src);
        let restir_pt_mod = shader_module(device, "restir_pt_shader", &restir_pt_src);
        let restir_pt_util_mod = shader_module(device, "restir_pt_util_shader", RESTIR_PT_UTIL_WGSL);
        let denoise_mod = shader_module(device, "denoise_shader", DENOISE_WGSL);
        let taa_mod = shader_module(device, "taa_shader", TAA_WGSL);
        let tonemap_mod = shader_module(device, "tonemap_shader", TONEMAP_WGSL);
        let raster_mod = shader_module(device, "raster_shader", RASTER_WGSL);

        let gbuffer_layout = pipeline_layout(device, "gbuffer_layout", &[Some(&scene_bgl), Some(&gbuffer_bgl)]);
        let pathtrace_layout =
            pipeline_layout(device, "pathtrace_layout", &[Some(&scene_bgl), Some(&pathtrace_bgl)]);
        let restir_layout = pipeline_layout(device, "restir_layout", &[Some(&scene_bgl), Some(&restir_bgl)]);
        let restir_pt_spatial_pair = compute_pipeline(
            device,
            "restir_pt_spatial_pair",
            &restir_layout,
            &restir_pt_mod,
            "restir_pt_spatial_pair",
        );
        let restir_pt_spatial_pair_copy = compute_pipeline(
            device,
            "restir_pt_spatial_pair_copy",
            &restir_layout,
            &restir_pt_util_mod,
            "restir_pt_spatial_pair_copy",
        );
        let denoise_layout = pipeline_layout(device, "denoise_layout", &[Some(&denoise_bgl)]);
        let taa_layout = pipeline_layout(device, "taa_layout", &[Some(&taa_bgl)]);
        let tonemap_layout = pipeline_layout(device, "tonemap_layout", &[Some(&tonemap_bgl)]);
        let raster_layout = pipeline_layout(device, "raster_layout", &[Some(&raster_bgl)]);

        let raster_sky = create_raster_sky_pipeline(device, &raster_layout, &raster_mod);
        let raster_mesh = create_raster_mesh_pipeline(device, &raster_layout, &raster_mod, false);
        let raster_mesh_transparent =
            create_raster_mesh_pipeline(device, &raster_layout, &raster_mod, true);

        Self {
            scene_bgl,
            gbuffer_bgl,
            pathtrace_bgl,
            restir_bgl,
            denoise_bgl,
            taa_bgl,
            tonemap_bgl,
            raster_bgl,

            gbuffer: compute_pipeline(device, "gbuffer_main", &gbuffer_layout, &gbuffer_mod, "gbuffer_main"),
            pt_nee: compute_pipeline(device, "pt_nee_main", &pathtrace_layout, &pathtrace_mod, "pt_nee_main"),
            pt_pure: compute_pipeline(device, "pt_pure_main", &pathtrace_layout, &pathtrace_mod, "pt_pure_main"),
            restir_di_initial: compute_pipeline(device, "restir_di_initial", &restir_layout, &restir_di_mod, "restir_di_initial"),
            restir_di_temporal: compute_pipeline(device, "restir_di_temporal", &restir_layout, &restir_di_mod, "restir_di_temporal"),
            restir_di_spatial_shade: compute_pipeline(device, "restir_di_spatial_shade", &restir_layout, &restir_di_mod, "restir_di_spatial_shade"),
            restir_pt_initial: compute_pipeline(device, "restir_pt_initial", &restir_layout, &restir_pt_mod, "restir_pt_initial"),
            restir_pt_duplication_map: compute_pipeline(device, "restir_pt_duplication_map", &restir_layout, &restir_pt_util_mod, "restir_pt_duplication_map"),
            restir_pt_temporal: compute_pipeline(device, "restir_pt_temporal", &restir_layout, &restir_pt_mod, "restir_pt_temporal"),
            restir_pt_spatial_shade: compute_pipeline(device, "restir_pt_spatial_shade", &restir_layout, &restir_pt_mod, "restir_pt_spatial_shade"),
            restir_pt_spatial_pair,
            restir_pt_spatial_pair_copy,
            restir_pt_finalize_replay_queue: compute_pipeline(device, "restir_pt_finalize_replay_queue", &restir_layout, &restir_pt_util_mod, "restir_pt_finalize_replay_queue"),
            restir_pt_random_replay: compute_pipeline(device, "restir_pt_random_replay", &restir_layout, &restir_pt_mod, "restir_pt_random_replay"),
            accum_progressive: compute_pipeline(device, "accum_progressive", &denoise_layout, &denoise_mod, "accum_progressive"),
            denoise_temporal: compute_pipeline(device, "denoise_temporal", &denoise_layout, &denoise_mod, "denoise_temporal"),
            denoise_atrous: compute_pipeline(device, "denoise_atrous", &denoise_layout, &denoise_mod, "denoise_atrous"),
            reblur_blur: compute_pipeline(device, "reblur_blur", &denoise_layout, &denoise_mod, "reblur_blur"),
            taa_resolve: compute_pipeline(device, "taa_main", &taa_layout, &taa_mod, "taa_main"),
            tonemap: compute_pipeline(device, "tonemap_main", &tonemap_layout, &tonemap_mod, "tonemap_main"),
            raster_sky,
            raster_mesh,
            raster_mesh_transparent,
        }
    }
}

fn shader_module(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(source)),
    })
}

fn pipeline_layout(
    device: &wgpu::Device,
    label: &str,
    layouts: &[Option<&wgpu::BindGroupLayout>],
) -> wgpu::PipelineLayout {
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: layouts,
        immediate_size: 0,
    })
}

fn compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
}

fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn tex_2d_unfilterable(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_tex_write(binding: u32, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn create_scene_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("scene_bgl"),
        entries: &[
            uniform_entry(0),
            storage_entry(1, true),
            storage_entry(2, true),
            storage_entry(3, true),
            storage_entry(4, true),
            storage_entry(5, true),
            storage_entry(6, true),
            storage_entry(7, true),
            storage_entry(8, true),
            storage_entry(9, true),
            wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 11,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
        ],
    })
}

fn create_gbuffer_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("gbuffer_bgl"),
        entries: &[
            storage_entry(0, false),
            storage_tex_write(1, wgpu::TextureFormat::Rgba32Float),
            storage_tex_write(2, wgpu::TextureFormat::Rgba32Float),
            storage_tex_write(3, wgpu::TextureFormat::Rgba32Float),
            storage_tex_write(4, wgpu::TextureFormat::Rgba32Float),
        ],
    })
}

fn create_pathtrace_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("pathtrace_bgl"),
        entries: &[
            storage_entry(0, true),
            tex_2d_unfilterable(1),
            tex_2d_unfilterable(2),
            tex_2d_unfilterable(3),
            tex_2d_unfilterable(4),
            storage_tex_write(5, wgpu::TextureFormat::Rgba32Float),
        ],
    })
}

fn create_restir_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("restir_bgl"),
        entries: &[
            storage_entry(0, true),
            storage_entry(1, false),
            storage_entry(2, false),
            tex_2d_unfilterable(3),
            tex_2d_unfilterable(4),
            tex_2d_unfilterable(5),
            tex_2d_unfilterable(6),
            storage_tex_write(7, wgpu::TextureFormat::Rgba32Float),
            tex_2d_unfilterable(8),
            tex_2d_unfilterable(9),
            storage_entry(10, false),
            wgpu::BindGroupLayoutEntry {
                binding: 11,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(16),
                },
                count: None,
            },
            storage_entry(12, false),
        ],
    })
}

fn create_taa_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("taa_bgl"),
        entries: &[
            uniform_entry(0),
            tex_2d_unfilterable(1),
            tex_2d_unfilterable(2),
            tex_2d_unfilterable(3),
            storage_tex_write(4, wgpu::TextureFormat::Rgba32Float),
        ],
    })
}

fn create_denoise_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("denoise_bgl"),
        entries: &[
            uniform_entry(0),
            uniform_entry(1),
            tex_2d_unfilterable(2),
            tex_2d_unfilterable(3),
            tex_2d_unfilterable(4),
            tex_2d_unfilterable(5),
            tex_2d_unfilterable(6),
            tex_2d_unfilterable(7),
            tex_2d_unfilterable(8),
            tex_2d_unfilterable(9),
            tex_2d_unfilterable(10),
            storage_tex_write(11, wgpu::TextureFormat::Rgba32Float),
            storage_tex_write(12, wgpu::TextureFormat::Rgba32Float),
            storage_tex_write(13, wgpu::TextureFormat::Rgba32Float),
        ],
    })
}

fn create_tonemap_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("tonemap_bgl"),
        entries: &[
            uniform_entry(0),
            tex_2d_unfilterable(1),
            storage_tex_write(2, wgpu::TextureFormat::Rgba8Unorm),
        ],
    })
}

fn create_raster_bgl(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let ro_storage = |binding: u32, visibility: wgpu::ShaderStages| wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let vf = wgpu::ShaderStages::VERTEX_FRAGMENT;
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("raster_bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: vf,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            ro_storage(1, wgpu::ShaderStages::VERTEX),
            ro_storage(2, wgpu::ShaderStages::VERTEX),
            ro_storage(3, vf),
            ro_storage(4, wgpu::ShaderStages::FRAGMENT),
            ro_storage(5, wgpu::ShaderStages::FRAGMENT),
            ro_storage(6, wgpu::ShaderStages::FRAGMENT),
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    })
}

fn create_raster_sky_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("raster_sky_pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_sky"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some("fs_sky"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: 4,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}

fn create_raster_mesh_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    transparent: bool,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(if transparent {
            "raster_mesh_transparent_pipeline"
        } else {
            "raster_mesh_pipeline"
        }),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_mesh"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(if transparent {
                "fs_mesh_transparent"
            } else {
                "fs_mesh"
            }),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: wgpu::TextureFormat::Rgba8Unorm,
                blend: if transparent {
                    Some(wgpu::BlendState::ALPHA_BLENDING)
                } else {
                    None
                },
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            unclipped_depth: false,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(!transparent),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: 4,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}
