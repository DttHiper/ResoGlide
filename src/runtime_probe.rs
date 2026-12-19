//! Inspect a trusted distribution library without changing the process-wide ORT selection.
use crate::Result;
use std::{ffi::CStr, path::Path, ptr};

/// The caller must first verify the origin of this native library and its directory.
pub fn check_system_provider(path: &Path, provider: &str) -> Result<()> {
    if !path.is_absolute() || !path.is_file() {
        return Err("Invalid runtime path".into());
    }
    // SAFETY: Only the desktop's trusted, system-managed libraries reach this point.
    // Keep the handle live until the provider list has been released by the same API.
    unsafe {
        let library = libloading::Library::new(path)?;
        if provider == "OpenVINOPlugin" {
            library.get::<*const ()>(b"CreateEpFactories")?;
            library.get::<*const ()>(b"ReleaseEpFactory")?;
            return Ok(());
        }
        let getter = library
            .get::<unsafe extern "system" fn() -> *const ort::sys::OrtApiBase>(b"OrtGetApiBase")?;
        let base = getter().as_ref().ok_or("Missing ORT API")?;
        let version = (base.GetVersionString)();
        if version.is_null() || !CStr::from_ptr(version).to_bytes().starts_with(b"1.23.") {
            return Err("Expected ONNX Runtime 1.23.x".into());
        }
        let api = (base.GetApi)(ort::sys::ORT_API_VERSION)
            .as_ref()
            .ok_or("Incompatible ORT API")?;
        let check = |status: ort::sys::OrtStatusPtr| -> Result<()> {
            if !status.0.is_null() {
                (api.ReleaseStatus)(status.0);
                return Err("Could not query providers".into());
            }
            Ok(())
        };
        let mut providers = ptr::null_mut();
        let mut count = 0;
        check((api.GetAvailableProviders)(&mut providers, &mut count))?;
        if providers.is_null() {
            return Err("Missing provider list".into());
        }
        let found = (0..count).any(|i| {
            let name = *providers.add(i as usize);
            !name.is_null() && CStr::from_ptr(name).to_bytes() == provider.as_bytes()
        });
        check((api.ReleaseAvailableProviders)(providers, count))?;
        if !found {
            return Err("Provider not included in this runtime".into());
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an official ORT library in ORT_DYLIB_PATH"]
fn probe_without_initializing_ort() {
    let path = std::path::PathBuf::from(std::env::var_os("ORT_DYLIB_PATH").unwrap());
    check_system_provider(&path, "CPUExecutionProvider").unwrap();
    assert!(check_system_provider(&path, "UnknownExecutionProvider").is_err());
    assert!(check_system_provider(&path, "OpenVINOPlugin").is_err());
}
