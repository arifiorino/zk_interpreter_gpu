//! Linux advisory lock for the multi-prover benchmark. The descriptor
//! stays live until circuit data and graph buffers have dropped.
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::time::{SystemTime, UNIX_EPOCH};

extern "C" {
    fn flock(fd: i32, operation: i32) -> i32;
}
const LOCK_EX: i32 = 2;

pub struct Trial {
    file: Option<File>,
    k: u32,
    rep: usize,
}

impl Trial {
    pub fn new(k: u32, rep: usize) -> Self {
        Self { file: None, k, rep }
    }

    fn log(&self, event: &str) {
        let time = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64();
        eprintln!("MegaZK GPU lock {event} k={} rep={} unix={time:.6}", self.k, self.rep);
    }

    pub fn acquire(&mut self) -> io::Result<()> {
        if let Some(path) = std::env::var_os("GPU_LOCK") {
            let fd = OpenOptions::new().append(true).create(true).open(path)?;
            self.log("waiting");
            while unsafe { flock(fd.as_raw_fd(), LOCK_EX) } != 0 {
                let err = io::Error::last_os_error();
                if err.kind() != io::ErrorKind::Interrupted {
                    return Err(err);
                }
            }
            self.file = Some(fd);
            self.log("acquired");
        }
        Ok(())
    }
}

impl Drop for Trial {
    fn drop(&mut self) {
        if self.file.is_some() {
            // Closing the last descriptor automatically releases flock.
            self.log("released");
        }
    }
}
