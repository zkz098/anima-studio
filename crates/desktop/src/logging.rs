use std::backtrace::Backtrace;
use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::panic::PanicHookInfo;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use tracing_subscriber::EnvFilter;
use tracing_subscriber::fmt::MakeWriter;

static LOG_FILE: OnceLock<Mutex<File>> = OnceLock::new();
static CRASH_LOG_PATH: OnceLock<PathBuf> = OnceLock::new();

struct TeeWriter;

impl Write for TeeWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let _ = io::stderr().write_all(buf);
        if let Some(mutex) = LOG_FILE.get() {
            let mut file = mutex.lock().unwrap_or_else(|e| e.into_inner());
            let _ = file.write_all(buf);
            let _ = file.flush();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        let _ = io::stderr().flush();
        if let Some(mutex) = LOG_FILE.get() {
            let mut file = mutex.lock().unwrap_or_else(|e| e.into_inner());
            let _ = file.flush();
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct TeeMakeWriter;

impl<'a> MakeWriter<'a> for TeeMakeWriter {
    type Writer = TeeWriter;

    fn make_writer(&'a self) -> Self::Writer {
        TeeWriter
    }
}

fn log_stage_line(msg: &str) {
    let line = format!("[stage] {msg}\n");
    let _ = io::stderr().write_all(line.as_bytes());
    let _ = io::stderr().flush();
    if let Some(mutex) = LOG_FILE.get() {
        let mut file = mutex.lock().unwrap_or_else(|e| e.into_inner());
        let _ = file.write_all(line.as_bytes());
        let _ = file.flush();
    }
}

fn panic_payload_str(info: &PanicHookInfo<'_>) -> String {
    if let Some(s) = info.payload().downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = info.payload().downcast_ref::<String>() {
        s.clone()
    } else {
        "non-string panic payload".to_string()
    }
}

fn format_panic_report(info: &PanicHookInfo<'_>) -> String {
    let thread_name = std::thread::current()
        .name()
        .unwrap_or("unnamed")
        .to_string();
    let location = info
        .location()
        .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
        .unwrap_or_else(|| "unknown location".to_string());
    let payload = panic_payload_str(info);
    let backtrace = Backtrace::force_capture();
    let mut stage_buf = [0u8; 4096];
    let stage_n = anima_core::diag::snapshot_recent_stages(&mut stage_buf);
    let stages = String::from_utf8_lossy(&stage_buf[..stage_n]);

    format!(
        "\n=== ANIMA STUDIO RUST PANIC ===\n\
         version: {}\n\
         os/arch: {}/{}\n\
         thread: {thread_name}\n\
         location: {location}\n\
         message: {payload}\n\
         recent stages:\n{stages}\
         backtrace:\n{backtrace}\n\
         === END RUST PANIC ===\n",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::OS,
        std::env::consts::ARCH,
    )
}

fn install_panic_hook() {
    let prev = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let report = format_panic_report(info);
        let _ = io::stderr().write_all(report.as_bytes());
        let _ = io::stderr().flush();
        if let Some(mutex) = LOG_FILE.get()
            && let Ok(mut file) = mutex.try_lock()
        {
            let _ = file.write_all(report.as_bytes());
            let _ = file.flush();
        }
        if let Some(crash_path) = CRASH_LOG_PATH.get()
            && let Ok(mut file) = OpenOptions::new()
                .create(true)
                .append(true)
                .open(crash_path)
        {
            let _ = file.write_all(report.as_bytes());
            let _ = file.flush();
        }
        prev(info);
    }));
}

fn resolve_log_dir() -> PathBuf {
    anima_weights::platform_data_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("logs")
}

/// Initialize persistent flushed logging (`latest.log`), panic hook (`crash.log`),
/// stage breadcrumb sink, and (on Windows) the native SEH unhandled exception handler.
pub fn init() -> PathBuf {
    let log_dir = resolve_log_dir();
    let _ = std::fs::create_dir_all(&log_dir);
    let latest_path = log_dir.join("latest.log");
    let crash_path = log_dir.join("crash.log");

    let _ = CRASH_LOG_PATH.set(crash_path.clone());
    if let Ok(file) = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&latest_path)
    {
        let _ = LOG_FILE.set(Mutex::new(file));
    }

    anima_core::diag::register_sink(log_stage_line);

    let env_filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("anima_desktop=info,info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(env_filter)
        .with_ansi(false)
        .with_writer(TeeMakeWriter)
        .try_init();

    install_panic_hook();
    install_native_crash_handler(&crash_path);

    latest_path
}

/// Reserve a 64 KiB emergency stack on Windows so `STATUS_STACK_OVERFLOW` can still execute
/// the unhandled exception filter and write `crash.log`. No-op on other platforms.
pub fn ensure_thread_stack_guarantee() {
    #[cfg(target_os = "windows")]
    win_seh::ensure_stack_guarantee();
}

fn install_native_crash_handler(crash_path: &std::path::Path) {
    #[cfg(target_os = "windows")]
    win_seh::install(crash_path);
    #[cfg(not(target_os = "windows"))]
    let _ = crash_path;
}

#[cfg(target_os = "windows")]
mod win_seh {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr;
    use std::sync::OnceLock;

    const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
    const FILE_APPEND_DATA: u32 = 0x0004;
    const FILE_SHARE_READ: u32 = 0x0001;
    const FILE_SHARE_WRITE: u32 = 0x0002;
    const OPEN_ALWAYS: u32 = 4;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0080;
    const INVALID_HANDLE_VALUE: isize = -1;
    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
    const GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT: u32 = 0x0000_0002;

    const EXCEPTION_ACCESS_VIOLATION: u32 = 0xC000_0005;
    const EXCEPTION_IN_PAGE_ERROR: u32 = 0xC000_0006;
    const EXCEPTION_ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;
    const EXCEPTION_PRIV_INSTRUCTION: u32 = 0xC000_0096;
    const EXCEPTION_STACK_OVERFLOW: u32 = 0xC000_00FD;
    const STATUS_HEAP_CORRUPTION: u32 = 0xC000_0374;
    const STATUS_FATAL_APP_EXIT: u32 = 0x4000_0015;

    #[repr(C)]
    struct ExceptionRecord {
        exception_code: u32,
        exception_flags: u32,
        exception_record: *const ExceptionRecord,
        exception_address: *const c_void,
        number_parameters: u32,
        exception_information: [usize; 15],
    }

    #[repr(C)]
    struct ExceptionPointers {
        exception_record: *const ExceptionRecord,
        context_record: *const c_void,
    }

    type UnhandledExceptionFilter =
        Option<unsafe extern "system" fn(*const ExceptionPointers) -> i32>;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetUnhandledExceptionFilter(
            filter: UnhandledExceptionFilter,
        ) -> UnhandledExceptionFilter;
        fn SetThreadStackGuarantee(stack_size_in_bytes: *mut u32) -> i32;
        fn GetCurrentThreadId() -> u32;
        fn GetModuleHandleExA(
            dw_flags: u32,
            lp_module_name: *const u8,
            ph_module: *mut *mut c_void,
        ) -> i32;
        fn GetModuleFileNameA(h_module: *mut c_void, lp_filename: *mut u8, n_size: u32) -> u32;
        fn CreateFileW(
            lp_file_name: *const u16,
            dw_desired_access: u32,
            dw_share_mode: u32,
            lp_security_attributes: *const c_void,
            dw_creation_disposition: u32,
            dw_flags_and_attributes: u32,
            h_template_file: *mut c_void,
        ) -> *mut c_void;
        fn WriteFile(
            h_file: *mut c_void,
            lp_buffer: *const u8,
            n_number_of_bytes_to_write: u32,
            lp_number_of_bytes_written: *mut u32,
            lp_overlapped: *mut c_void,
        ) -> i32;
        fn FlushFileBuffers(h_file: *mut c_void) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    static CRASH_PATH_W: OnceLock<Vec<u16>> = OnceLock::new();

    struct StackBuf<'a> {
        buf: &'a mut [u8],
        pos: usize,
    }

    impl<'a> StackBuf<'a> {
        fn new(buf: &'a mut [u8]) -> Self {
            Self { buf, pos: 0 }
        }

        fn push_bytes(&mut self, src: &[u8]) {
            let avail = self.buf.len().saturating_sub(self.pos);
            let n = avail.min(src.len());
            self.buf[self.pos..self.pos + n].copy_from_slice(&src[..n]);
            self.pos += n;
        }

        fn push_str(&mut self, s: &str) {
            self.push_bytes(s.as_bytes());
        }

        fn push_u64_dec(&mut self, mut val: u64) {
            let mut tmp = [0u8; 20];
            let mut i = tmp.len();
            if val == 0 {
                i -= 1;
                tmp[i] = b'0';
            } else {
                while val > 0 {
                    i -= 1;
                    tmp[i] = b'0' + (val % 10) as u8;
                    val /= 10;
                }
            }
            self.push_bytes(&tmp[i..]);
        }

        fn push_hex(&mut self, mut val: u64, min_digits: usize) {
            const HEX: &[u8; 16] = b"0123456789ABCDEF";
            self.push_bytes(b"0x");
            let mut tmp = [b'0'; 16];
            let mut count = 0usize;
            if val == 0 {
                count = 1;
            } else {
                while val > 0 && count < 16 {
                    tmp[15 - count] = HEX[(val & 0xF) as usize];
                    val >>= 4;
                    count += 1;
                }
            }
            let width = count.max(min_digits).min(16);
            self.push_bytes(&tmp[16 - width..]);
        }

        fn as_slice(&self) -> &[u8] {
            &self.buf[..self.pos]
        }
    }

    fn exception_name(code: u32) -> &'static str {
        match code {
            EXCEPTION_ACCESS_VIOLATION => "ACCESS_VIOLATION",
            EXCEPTION_IN_PAGE_ERROR => "IN_PAGE_ERROR",
            EXCEPTION_ILLEGAL_INSTRUCTION => "ILLEGAL_INSTRUCTION",
            EXCEPTION_PRIV_INSTRUCTION => "PRIV_INSTRUCTION",
            EXCEPTION_STACK_OVERFLOW => "STACK_OVERFLOW",
            STATUS_HEAP_CORRUPTION => "HEAP_CORRUPTION",
            STATUS_FATAL_APP_EXIT => "FATAL_APP_EXIT",
            _ => "UNKNOWN",
        }
    }

    fn write_module_info(out: &mut StackBuf<'_>, addr: *const c_void) {
        if addr.is_null() {
            return;
        }
        let mut hmod: *mut c_void = ptr::null_mut();
        let flags =
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT;
        // SAFETY: `addr` is a faulting instruction pointer queried read-only without incrementing refcount;
        // `hmod` is a valid stack output pointer.
        let ok = unsafe { GetModuleHandleExA(flags, addr.cast::<u8>(), &mut hmod) };
        if ok == 0 || hmod.is_null() {
            out.push_str("module: <unresolved>\n");
            return;
        }
        let mut name_buf = [0u8; 512];
        // SAFETY: `hmod` is a valid module handle in this process and `name_buf` is writable for its length.
        let len = unsafe {
            GetModuleFileNameA(hmod, name_buf.as_mut_ptr(), name_buf.len() as u32) as usize
        };
        let base = hmod as usize;
        let addr_val = addr as usize;
        out.push_str("module: ");
        if len > 0 && len < name_buf.len() {
            out.push_bytes(&name_buf[..len]);
        } else {
            out.push_str("<unknown>");
        }
        out.push_str("\nmodule_base: ");
        out.push_hex(base as u64, 16);
        out.push_str("\nrva_offset: ");
        out.push_hex(addr_val.wrapping_sub(base) as u64, 8);
        out.push_str("\n");
    }

    fn append_crash_file(data: &[u8]) {
        let Some(path_w) = CRASH_PATH_W.get() else {
            return;
        };
        // SAFETY: `path_w` is a static NUL-terminated UTF-16 path. Handle is checked before use and closed below.
        let handle = unsafe {
            CreateFileW(
                path_w.as_ptr(),
                FILE_APPEND_DATA,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                ptr::null(),
                OPEN_ALWAYS,
                FILE_ATTRIBUTE_NORMAL,
                ptr::null_mut(),
            )
        };
        if handle.is_null() || handle as isize == INVALID_HANDLE_VALUE {
            return;
        }
        let mut written: u32 = 0;
        // SAFETY: `handle` is valid and `data` is readable for `data.len()` bytes.
        unsafe {
            let _ = WriteFile(
                handle,
                data.as_ptr(),
                data.len() as u32,
                &mut written,
                ptr::null_mut(),
            );
            let _ = FlushFileBuffers(handle);
            let _ = CloseHandle(handle);
        }
    }

    // SAFETY: Called directly by the Windows SEH dispatcher with a valid `EXCEPTION_POINTERS`
    // pointer; performs zero heap allocations and acquires no locks.
    unsafe extern "system" fn unhandled_exception_filter(info: *const ExceptionPointers) -> i32 {
        let mut raw = [0u8; 8192];
        let mut out = StackBuf::new(&mut raw);
        out.push_str("\n=== ANIMA STUDIO NATIVE CRASH ===\nversion: ");
        out.push_str(env!("CARGO_PKG_VERSION"));
        out.push_str("\nthread_id: ");
        // SAFETY: `GetCurrentThreadId` has no preconditions.
        out.push_u64_dec(unsafe { GetCurrentThreadId() } as u64);
        out.push_str("\n");

        if !info.is_null() {
            // SAFETY: OS passes a valid `EXCEPTION_POINTERS` struct to the unhandled exception filter.
            let rec_ptr = unsafe { (*info).exception_record };
            if !rec_ptr.is_null() {
                // SAFETY: `rec_ptr` points to the live OS `EXCEPTION_RECORD`.
                let rec = unsafe { &*rec_ptr };
                out.push_str("exception_code: ");
                out.push_hex(rec.exception_code as u64, 8);
                out.push_str(" (");
                out.push_str(exception_name(rec.exception_code));
                out.push_str(")\nexception_flags: ");
                out.push_hex(rec.exception_flags as u64, 8);
                out.push_str("\nexception_address: ");
                out.push_hex(rec.exception_address as u64, 16);
                out.push_str("\n");
                if (rec.exception_code == EXCEPTION_ACCESS_VIOLATION
                    || rec.exception_code == EXCEPTION_IN_PAGE_ERROR)
                    && rec.number_parameters >= 2
                {
                    let op = match rec.exception_information[0] {
                        0 => "read",
                        1 => "write",
                        8 => "DEP",
                        _ => "unknown",
                    };
                    out.push_str("av_op: ");
                    out.push_str(op);
                    out.push_str("\nav_target: ");
                    out.push_hex(rec.exception_information[1] as u64, 16);
                    out.push_str("\n");
                }
                write_module_info(&mut out, rec.exception_address);
            }
        }

        out.push_str("recent stages:\n");
        let rem_start = out.pos;
        let rem_len = out.buf.len().saturating_sub(rem_start + 32);
        if rem_len > 0 {
            let n = anima_core::diag::snapshot_recent_stages(
                &mut out.buf[rem_start..rem_start + rem_len],
            );
            out.pos += n;
        }
        out.push_str("=== END NATIVE CRASH ===\n");
        append_crash_file(out.as_slice());
        EXCEPTION_CONTINUE_SEARCH
    }

    pub(super) fn ensure_stack_guarantee() {
        let mut size: u32 = 65_536;
        // SAFETY: `size` is a valid writable stack `u32` passed to Win32 `SetThreadStackGuarantee`.
        unsafe {
            let _ = SetThreadStackGuarantee(&mut size);
        }
    }

    pub(super) fn install(crash_path: &Path) {
        let mut wide: Vec<u16> = crash_path.as_os_str().encode_wide().collect();
        wide.push(0);
        let _ = CRASH_PATH_W.set(wide);
        ensure_stack_guarantee();
        // SAFETY: `unhandled_exception_filter` has the exact Win32 SEH signature and lives for `'static`.
        unsafe {
            let _ = SetUnhandledExceptionFilter(Some(unhandled_exception_filter));
        }
    }
}
