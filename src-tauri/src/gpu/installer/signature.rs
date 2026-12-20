use std::{os::windows::ffi::OsStrExt, path::Path};
use windows_sys::Win32::Security::{
    Cryptography::{CERT_NAME_ATTR_TYPE, CertGetNameStringW, szOID_ORGANIZATION_NAME},
    WinTrust::*,
};

pub(super) fn nvidia(path: &Path) -> bool {
    verify(path, WTD_REVOCATION_CHECK_CHAIN_EXCLUDE_ROOT)
}
pub(in crate::gpu) fn offline(path: &Path) -> bool {
    verify(path, WTD_CACHE_ONLY_URL_RETRIEVAL)
}
fn verify(path: &Path, flags: u32) -> bool {
    let wide = path
        .as_os_str()
        .encode_wide()
        .chain([0])
        .collect::<Vec<_>>();
    let mut file = WINTRUST_FILE_INFO {
        cbStruct: size_of::<WINTRUST_FILE_INFO>() as u32,
        pcwszFilePath: wide.as_ptr(),
        ..Default::default()
    };
    let mut data = WINTRUST_DATA {
        cbStruct: size_of::<WINTRUST_DATA>() as u32,
        dwUIChoice: WTD_UI_NONE,
        dwUnionChoice: WTD_CHOICE_FILE,
        Anonymous: WINTRUST_DATA_0 { pFile: &mut file },
        dwStateAction: WTD_STATEACTION_VERIFY,
        dwProvFlags: flags,
        ..Default::default()
    };
    let mut action = WINTRUST_ACTION_GENERIC_VERIFY_V2;
    // The file stays locked and all pointers remain live through STATEACTION_CLOSE.
    unsafe {
        let status = WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast());
        let valid = status == 0
            && !data.hWVTStateData.is_null()
            && (|| {
                let provider = WTHelperProvDataFromStateData(data.hWVTStateData);
                if provider.is_null() {
                    return false;
                }
                let signer = WTHelperGetProvSignerFromChain(provider, 0, 0, 0);
                if signer.is_null() {
                    return false;
                }
                let cert = WTHelperGetProvCertFromChain(signer, 0);
                if cert.is_null() || (*cert).pCert.is_null() {
                    return false;
                }
                let mut name = [0u16; 128];
                let n = CertGetNameStringW(
                    (*cert).pCert,
                    CERT_NAME_ATTR_TYPE,
                    0,
                    szOID_ORGANIZATION_NAME.cast(),
                    name.as_mut_ptr(),
                    name.len() as u32,
                );
                n > 1
                    && String::from_utf16_lossy(&name[..n as usize - 1])
                        .eq_ignore_ascii_case("NVIDIA Corporation")
            })();
        data.dwStateAction = WTD_STATEACTION_CLOSE;
        WinVerifyTrust(std::ptr::null_mut(), &mut action, (&raw mut data).cast());
        valid
    }
}
