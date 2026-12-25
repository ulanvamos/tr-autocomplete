//! Ties `llama-server.exe` children to the lifetime of this process.
//!
//! Dropping the providers stops their servers, but nothing is dropped when the app crashes or is
//! ended from Task Manager. The servers therefore also join a job object that Windows closes,
//! together with everything in it, as soon as this process is gone.

use std::process::Child;

/// Makes Windows end `child` when this process ends, however that happens.
#[cfg(windows)]
pub(crate) fn end_with_this_process(child: &Child) {
    use std::os::windows::io::AsRawHandle;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::AssignProcessToJobObject;

    let Some(job) = job_handle() else {
        return;
    };
    // SAFETY: the job handle is never closed and the child handle is valid while `child` lives.
    let assigned = unsafe { AssignProcessToJobObject(job, HANDLE(child.as_raw_handle())) };
    if let Err(err) = assigned {
        tracing::warn!(error = %err, "Could not tie llama-server to this process");
    }
}

#[cfg(not(windows))]
pub(crate) fn end_with_this_process(_child: &Child) {}

/// Returns the job shared by all children. It is deliberately never closed: Windows closes it when
/// this process ends, and that is what ends the children.
#[cfg(windows)]
fn job_handle() -> Option<windows::Win32::Foundation::HANDLE> {
    use std::ffi::c_void;
    use std::sync::OnceLock;

    use windows::core::PCWSTR;
    use windows::Win32::Foundation::HANDLE;
    use windows::Win32::System::JobObjects::{
        CreateJobObjectW, JobObjectExtendedLimitInformation, SetInformationJobObject,
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION, JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    static JOB: OnceLock<Option<isize>> = OnceLock::new();
    let raw = *JOB.get_or_init(|| {
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: `limits` outlives the call and its exact size is passed along.
        let created = unsafe {
            CreateJobObjectW(None, PCWSTR::null()).and_then(|job| {
                SetInformationJobObject(
                    job,
                    JobObjectExtendedLimitInformation,
                    std::ptr::from_ref(&limits).cast::<c_void>(),
                    std::mem::size_of_val(&limits) as u32,
                )
                .map(|()| job.0 as isize)
            })
        };
        if let Err(err) = &created {
            tracing::warn!(error = %err, "Could not create the llama-server job object");
        }
        created.ok()
    });
    raw.map(|h| HANDLE(h as *mut c_void))
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use std::os::windows::io::AsRawHandle;
    use std::process::{Command, Stdio};
    use windows::Win32::Foundation::{BOOL, HANDLE};
    use windows::Win32::System::JobObjects::IsProcessInJob;

    #[test]
    fn child_joins_the_job() {
        let mut child = Command::new("ping")
            .args(["-n", "30", "127.0.0.1"])
            .stdout(Stdio::null())
            .spawn()
            .unwrap();
        end_with_this_process(&child);
        let mut inside = BOOL(0);
        // SAFETY: both handles are valid and `inside` outlives the call.
        let checked = unsafe {
            IsProcessInJob(
                HANDLE(child.as_raw_handle()),
                job_handle().unwrap(),
                &mut inside,
            )
        };
        let _ = child.kill();
        let _ = child.wait();
        checked.unwrap();
        assert!(inside.as_bool());
    }
}
