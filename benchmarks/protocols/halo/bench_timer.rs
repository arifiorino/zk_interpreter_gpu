// Only the private instrumented builds contain these hooks. One active proof at a time.
use std::sync::Mutex;
use std::time::Instant;
static START: Mutex<Option<Instant>> = Mutex::new(None);
static RESULT: Mutex<Option<f64>> = Mutex::new(None);

pub fn sync() {
    #[cfg(feature = "bench-gpu")]
    {
        extern "C" {
            fn cudaDeviceSynchronize() -> i32;
        }
        assert_eq!(
            unsafe { cudaDeviceSynchronize() },
            0,
            "CUDA synchronization failed"
        );
    }
}
pub(crate) fn start() {
    sync();
    *START.lock().unwrap() = Some(Instant::now());
}
pub(crate) fn stop() {
    sync();
    let dt = START.lock().unwrap().take().unwrap().elapsed();
    *RESULT.lock().unwrap() = Some(dt.as_secs_f64() * 1000.);
}
pub fn take_ms() -> f64 {
    RESULT.lock().unwrap().take().unwrap()
}
