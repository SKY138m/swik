//! OS-specific runtime helpers.
//!
//! All Linux/Unix-only runtime code lives in this module so future platform
//! ports (e.g. Windows) only need to add target implementations here.

/// Returns the current local `(month, day)` as `(1..=12, 1..=31)` if available.
#[cfg(unix)]
pub fn local_month_day() -> Option<(u32, u32)> {
    use std::time::{SystemTime, UNIX_EPOCH};

    #[repr(C)]
    struct Tm {
        tm_sec: i32,
        tm_min: i32,
        tm_hour: i32,
        tm_mday: i32,
        tm_mon: i32,
        tm_year: i32,
        tm_wday: i32,
        tm_yday: i32,
        tm_isdst: i32,
        tm_gmtoff: isize,
        tm_zone: *const i8,
    }
    unsafe extern "C" {
        fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
    }

    let dur = SystemTime::now().duration_since(UNIX_EPOCH).ok()?;
    let secs = dur.as_secs() as i64;
    let mut tm = std::mem::MaybeUninit::<Tm>::zeroed();
    let ptr = unsafe { localtime_r(&secs, tm.as_mut_ptr()) };
    if ptr.is_null() {
        return None;
    }
    let tm = unsafe { tm.assume_init() };
    Some(((tm.tm_mon + 1) as u32, tm.tm_mday as u32))
}

#[cfg(not(unix))]
pub fn local_month_day() -> Option<(u32, u32)> {
    None
}
