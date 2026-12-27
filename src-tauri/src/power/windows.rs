use std::{
    ffi::{c_char, c_void},
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    ptr::{null, null_mut},
};

type Handle = *mut c_void;

// TOKEN_PRIVILEGES with one LUID_AND_ATTRIBUTES entry.
#[derive(Default)]
#[repr(C)]
struct Privilege {
    count: u32,
    luid: [u32; 2],
    attributes: u32,
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> Handle;
    fn GetLastError() -> u32;
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn OpenProcessToken(process: Handle, access: u32, token: *mut Handle) -> i32;
    fn LookupPrivilegeValueA(host: *const c_char, name: *const c_char, id: *mut [u32; 2]) -> i32;
    fn AdjustTokenPrivileges(
        token: Handle,
        disable_all: i32,
        request: *const Privilege,
        size: u32,
        previous: *mut Privilege,
        written: *mut u32,
    ) -> i32;
}

#[link(name = "powrprof")]
unsafe extern "system" {
    fn SetSuspendState(hibernate: u8, force: u8, disable_wake: u8) -> u8;
}

pub(super) fn suspend() -> bool {
    const TOKEN_QUERY: u32 = 0x0008;
    const TOKEN_ADJUST_PRIVILEGES: u32 = 0x0020;
    const SE_PRIVILEGE_ENABLED: u32 = 2;
    let mut handle = null_mut();
    let mut requested = Privilege {
        count: 1,
        attributes: SE_PRIVILEGE_ENABLED,
        ..Default::default()
    };
    let mut previous = Privilege::default();
    let mut written = 0;

    // SAFETY: the token handle is owned only on successful open. Both privilege
    // buffers hold the one entry being changed. Restore the prior state on
    // success and failure. A missing user right is never granted or requested.
    unsafe {
        if OpenProcessToken(
            GetCurrentProcess(),
            TOKEN_QUERY | TOKEN_ADJUST_PRIVILEGES,
            &mut handle,
        ) == 0
        {
            return false;
        }
        let token = OwnedHandle::from_raw_handle(handle);
        let handle = token.as_raw_handle();
        if LookupPrivilegeValueA(null(), c"SeShutdownPrivilege".as_ptr(), &mut requested.luid) == 0
            || AdjustTokenPrivileges(
                handle,
                0,
                &requested,
                size_of::<Privilege>() as u32,
                &mut previous,
                &mut written,
            ) == 0
            || GetLastError() != 0
        {
            return false;
        }
        let ok = SetSuspendState(0, 0, 0) != 0;
        if previous.count != 0 {
            AdjustTokenPrivileges(handle, 0, &previous, 0, null_mut(), null_mut());
        }
        ok
    }
}
