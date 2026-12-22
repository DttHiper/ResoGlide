//! Only these pinned FP32 models may enter an inference session.
use crate::{Result, checkpoint, inference::ModelError, media::bounded};
use sha2::{Digest, Sha256};
use std::{
    io::{Read, Write},
    path::Path,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelKind {
    Upscale,
    Interpolation,
    Video,
}

impl ModelKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Upscale => "upscale",
            Self::Video => "video",
            Self::Interpolation => "interpolation",
        }
    }
}

pub struct Model {
    pub id: &'static str,
    pub name: &'static str,
    pub kind: ModelKind,
    pub scale: u32,
    pub bytes: u64,
    pub hash: &'static str,
    pub url: &'static str,
    pub file: &'static str,
}

pub static CATALOG: [Model; 6] = [
    Model {
        id: "anime",
        name: "x4plus Anime 6B",
        kind: ModelKind::Upscale,
        scale: 4,
        bytes: 17_939_975,
        hash: "9a029dae374b2cd4c3eb2dbbed857e22e6d785687c767aa12828e7356b9fb378",
        url: "https://huggingface.co/skillsafe-ai/realesrgan-x4plus-anime-6b/resolve/c001be50fae1c7a2bae8b2b4dec5e6fcbdbcca96/model.onnx",
        file: "model.onnx",
    },
    Model {
        id: "x2plus",
        name: "x2plus",
        kind: ModelKind::Upscale,
        scale: 2,
        bytes: 67_076_136,
        hash: "7eb5e9eb507df603c0c04b49b23c86a362e0a01575bfbbac891d970f9c331888",
        url: "https://huggingface.co/skillsafe-ai/realesrgan-x2plus/resolve/8166b63ed4baafea3c2867a01050c6af919527d7/model.onnx",
        file: "RealESRGAN_x2plus.onnx",
    },
    Model {
        id: "x4plus",
        name: "x4plus",
        kind: ModelKind::Upscale,
        scale: 4,
        bytes: 67_051_650,
        hash: "4851ec156207d271f5328605d0582eeb851e656227da8aca093ced9e60789291",
        url: "https://huggingface.co/skillsafe-ai/realesrgan-x4plus/resolve/107475e49b7d46412cc966481efccc3500955801/model.onnx",
        file: "RealESRGAN_x4plus.onnx",
    },
    Model {
        id: "rife",
        name: "RIFE v4.25 Lite",
        kind: ModelKind::Interpolation,
        scale: 1,
        bytes: 22_538_831,
        hash: "610b5de57cdcfbcce9914c23e60a1cd357779a6f9582a1bcfcb035f8eb38509b",
        url: "https://huggingface.co/latentdivergence/fixflix-rife-lite/resolve/ea4e238721ace1f4fd05f120989967a4fa1438e7/rife_v4.25_lite.onnx",
        file: "rife_v4.25_lite.onnx",
    },
    Model {
        id: "animevideov3",
        name: "AnimeVideo-v3",
        kind: ModelKind::Video,
        scale: 4,
        bytes: 2_504_012,
        hash: "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d",
        url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth",
        file: "realesr-animevideov3.pth",
    },
    Model {
        id: "general-x4v3",
        name: "General-x4v3",
        kind: ModelKind::Video,
        scale: 4,
        bytes: 4_885_111,
        hash: "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
        url: "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth",
        file: "realesr-general-x4v3.pth",
    },
];

pub fn find(id: &str) -> Option<&'static Model> {
    CATALOG.iter().find(|m| m.id == id)
}

pub struct Verified {
    pub(crate) bytes: Vec<u8>,
    pub(crate) spec: &'static Model,
}

pub fn load(path: &Path, expected: Option<&Model>) -> Result<Verified> {
    let limit = expected.map_or_else(
        || CATALOG.iter().map(|m| m.bytes).max().unwrap(),
        |m| m.bytes,
    );
    let bytes = bounded(path, limit).map_err(|e| ModelError(e.to_string()))?;
    let hash = format!("{:x}", Sha256::digest(&bytes));
    let spec = CATALOG
        .iter()
        .find(|m| {
            m.bytes == bytes.len() as u64
                && m.hash == hash
                && expected.is_none_or(|requested| m.id == requested.id)
        })
        .ok_or_else(|| ModelError("Model SHA-256 mismatch".into()))?;
    let bytes = if spec.kind == ModelKind::Video {
        crate::srvgg::assemble(spec.id, &bytes)?
    } else {
        bytes
    };
    Ok(Verified { bytes, spec })
}

// The caller supplies an application-owned directory, never a user-selected destination.
pub fn install(
    spec: &Model,
    root: &Path,
    mut source: impl Read,
    mut report: impl FnMut(u64),
) -> Result<()> {
    checkpoint()?;
    std::fs::create_dir_all(root)?;
    if fs2::available_space(root)? < spec.bytes + (8 << 20) {
        return Err("model_space:".into());
    }
    let mut tmp = tempfile::NamedTempFile::new_in(root)?;
    let mut digest = Sha256::new();
    let mut copied = 0;
    let mut buffer = [0u8; 65536];
    loop {
        checkpoint()?;
        let n = source.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        copied += n as u64;
        if copied > spec.bytes {
            return Err("model_invalid:".into());
        }
        digest.update(&buffer[..n]);
        tmp.write_all(&buffer[..n])?;
        report(copied);
    }
    if copied != spec.bytes || format!("{:x}", digest.finalize()) != spec.hash {
        return Err("model_invalid:".into());
    }
    tmp.as_file().sync_all()?;
    checkpoint()?;
    tmp.persist_noclobber(root.join(spec.file))?;
    Ok(())
}
