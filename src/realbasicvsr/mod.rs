//! Assemble the fixed triplet graph from pinned EMA tensors. The only input
//! accepted by this module is the exact SHA-256 checked in models::load.
//! No pickle loader, Python runtime, executable code or external tensor paths.
use crate::Result;
use sha2::{Digest, Sha256};

pub(super) fn assemble(weights: &[u8]) -> Result<Vec<u8>> {
    let mut recipe = include_bytes!("graph.bin").as_slice();
    let mut graph = Vec::with_capacity(25_250_581);
    while !recipe.is_empty() {
        crate::checkpoint()?;
        let mut word = || -> Result<usize> {
            Ok(u32::from_le_bytes(
                recipe
                    .split_off(..4)
                    .ok_or("Invalid graph recipe")?
                    .try_into()?,
            ) as usize)
        };
        let prefix = word()?;
        let offset = word()?;
        let length = word()?;
        graph.extend_from_slice(recipe.split_off(..prefix).ok_or("Invalid graph header")?);
        graph.extend_from_slice(
            weights
                .get(offset..offset + length)
                .ok_or("Invalid tensor range")?,
        );
    }
    if format!("{:x}", Sha256::digest(&graph))
        != "ed205aec8d96679ab5bf58b6c71fc12b111f6d89bd310a9408e5c3d8512d1af7"
    {
        return Err("RealBasicVSR graph verification failed".into());
    }
    Ok(graph)
}

// The image NeuralNetwork converter misinterprets this graph's temporal
// batch. Keep the model's concrete shapes and use ML Program throughout.
pub(crate) fn session(
    bytes: &[u8],
    config: crate::provider::Config,
    dir: &std::path::Path,
) -> Result<ort::session::Session> {
    use ort::ep::{
        CoreML,
        coreml::{ComputeUnits, ModelFormat},
    };
    if !matches!(config, crate::provider::Config::CoreMl { .. }) {
        return crate::inference::build_for_shape(
            bytes,
            config,
            dir,
            crate::inference::precision::Shape::Triplet,
        );
    }
    let mut ep = CoreML::default()
        .with_model_format(ModelFormat::MLProgram)
        .with_compute_units(ComputeUnits::CPUAndGPU)
        .with_low_precision_accumulation_on_gpu(false)
        .with_static_input_shapes(true);
    if let Some(cache) = crate::still::coreml_cache_dir()
        .and_then(|d| crate::inference::prepare_model_cache(&d.join("realbasicvsr"), true))
        && let Some(path) = cache.to_str()
    {
        ep = ep.with_model_cache_dir(path);
    }
    Ok(ort::session::Session::builder()?
        .with_intra_threads(4)?
        .with_inter_threads(1)?
        .with_profiling(dir.join("profile"))?
        .with_execution_providers([ep.build().error_on_failure()])?
        .commit_from_memory(bytes)?)
}
