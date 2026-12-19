//! Bounded 3-stage asynchronous export pipeline (`ExportJob`) and streaming `AsyncWriter`.

use std::any::Any;
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, RecvTimeoutError, SendTimeoutError, Sender, bounded};
use crossbeam_queue::ArrayQueue;
use strucio_core::formats::{extxyz, poscar};
use strucio_core::{
    AseTrajReader, AseTrajWriter, Compression, ExportOptions, ExtXyzReader, FormatKind, Frame,
    FrameSelection, Result, ScanReport, StrucioError, TempAtomicFile, detect_format,
    is_legacy_pickle_traj,
};
use thiserror::Error;

use crate::budget::{
    AcquireError, BudgetPermit, ExportProgress, JobState, SharedState, estimate_frame_bytes,
};
use crate::writer::OutputSink;

const POLL_INTERVAL: Duration = Duration::from_millis(5);
const LOCK_RETRY_INTERVAL: Duration = Duration::from_millis(1);
const MAX_POOLED_BUF_BYTES: usize = 4 * 1024 * 1024;
const MIN_POOL_TOTAL_BYTES: usize = 1024 * 1024;
const MAX_POOL_TOTAL_BYTES: usize = 16 * 1024 * 1024;

/// Final summary returned when an `ExportJob` or `AsyncWriter` finishes successfully.
#[derive(Debug, Clone)]
pub struct ExportResult {
    pub frames_written: usize,
    pub bytes_written: u64,
    pub output_path: PathBuf,
    pub elapsed: Duration,
}

/// Backpressure policy for `AsyncWriter::push`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BackpressurePolicy {
    #[default]
    Block,
    TryPush,
    WaitTimeout(Duration),
}

/// Error returned when pushing a frame into `AsyncWriter`.
#[derive(Debug, Error)]
pub enum PushError {
    #[error("async writer queue or byte budget is full")]
    Full,
    #[error("timed out waiting for async writer capacity")]
    Timeout,
    #[error("async writer is closed")]
    Closed,
    #[error("async writer was cancelled")]
    Cancelled,
    #[error("async writer failed: {0}")]
    Failed(#[source] Arc<StrucioError>),
}

impl From<PushError> for StrucioError {
    fn from(err: PushError) -> Self {
        match err {
            PushError::Full => StrucioError::InvalidData("async writer buffer is full".to_string()),
            PushError::Timeout => {
                StrucioError::InvalidData("timed out waiting for async writer capacity".to_string())
            }
            PushError::Closed => StrucioError::InvalidData("async writer is closed".to_string()),
            PushError::Cancelled => StrucioError::Cancelled,
            PushError::Failed(e) => match Arc::try_unwrap(e) {
                Ok(owned) => owned,
                Err(shared) => StrucioError::InvalidData(shared.to_string()),
            },
        }
    }
}

/// Byte-capped lock-free pool of reusable formatting buffers.
struct BufPool {
    queue: ArrayQueue<Vec<u8>>,
    retained_bytes: AtomicUsize,
    max_total_bytes: usize,
}

impl BufPool {
    fn new(slots: usize, max_inflight_bytes: usize) -> Self {
        let max_total_bytes = (max_inflight_bytes / 4)
            .clamp(MIN_POOL_TOTAL_BYTES, MAX_POOL_TOTAL_BYTES);
        Self {
            queue: ArrayQueue::new(slots.max(1)),
            retained_bytes: AtomicUsize::new(0),
            max_total_bytes,
        }
    }

    fn pop(&self) -> Vec<u8> {
        match self.queue.pop() {
            Some(mut buf) => {
                self.retained_bytes
                    .fetch_sub(buf.capacity(), Ordering::AcqRel);
                buf.clear();
                buf
            }
            None => Vec::new(),
        }
    }

    fn push(&self, mut buf: Vec<u8>) {
        let cap = buf.capacity();
        if cap == 0 || cap > MAX_POOLED_BUF_BYTES {
            return;
        }
        buf.clear();
        let prev = self.retained_bytes.fetch_add(cap, Ordering::AcqRel);
        if prev.saturating_add(cap) > self.max_total_bytes {
            self.retained_bytes.fetch_sub(cap, Ordering::AcqRel);
            return;
        }
        if let Err(returned) = self.queue.push(buf) {
            self.retained_bytes
                .fetch_sub(returned.capacity(), Ordering::AcqRel);
        }
    }
}

struct FrameItem {
    seq: usize,
    frame: Frame,
    permit: BudgetPermit,
}

struct FormattedItem {
    seq: usize,
    buf: Vec<u8>,
    _permit: BudgetPermit,
}

fn resolve_workers(workers: usize) -> usize {
    if workers > 0 {
        return workers;
    }
    thread::available_parallelism()
        .map(|n| n.get().saturating_sub(1).clamp(1, 8))
        .unwrap_or(2)
}

fn validate_options(options: &ExportOptions) -> Result<()> {
    if options.max_inflight_bytes == 0 {
        return Err(StrucioError::InvalidData(
            "max_inflight_bytes must be > 0".to_string(),
        ));
    }
    if let Some(e) = options.energy_max
        && !e.is_finite()
    {
        return Err(StrucioError::InvalidData(
            "energy_max must be finite".to_string(),
        ));
    }
    if let Some(fm) = options.fmax_max
        && !fm.is_finite()
    {
        return Err(StrucioError::InvalidData(
            "fmax_max must be finite".to_string(),
        ));
    }
    match options.format {
        FormatKind::ExtXyz | FormatKind::Xyz | FormatKind::Poscar => Ok(()),
        FormatKind::AseTraj => {
            if options.compression != Compression::None {
                return Err(StrucioError::InvalidData(
                    "ASE .traj (ULM) export does not support stream compression".to_string(),
                ));
            }
            Ok(())
        }
        other => Err(StrucioError::unsupported(
            other.as_str(),
            "async export for this format is not yet implemented",
            Some("ase"),
        )),
    }
}

fn has_compressed_extension(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    let lower = name.to_ascii_lowercase();
    lower.ends_with(".gz")
        || lower.ends_with(".gzip")
        || lower.ends_with(".zst")
        || lower.ends_with(".zstd")
}

fn ensure_not_same_file(input_path: &Path, output_path: &Path) -> Result<()> {
    if !output_path.exists() {
        return Ok(());
    }
    let in_meta = std::fs::metadata(input_path).map_err(|e| StrucioError::io(input_path, e))?;
    let out_meta = std::fs::metadata(output_path).map_err(|e| StrucioError::io(output_path, e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if in_meta.dev() == out_meta.dev() && in_meta.ino() == out_meta.ino() {
            return Err(StrucioError::InvalidData(format!(
                "non-atomic export cannot overwrite its own input file '{}'",
                input_path.display()
            )));
        }
        Ok(())
    }
    #[cfg(not(unix))]
    {
        let _ = (in_meta, out_meta);
        if let (Ok(a), Ok(b)) = (
            std::fs::canonicalize(input_path),
            std::fs::canonicalize(output_path),
        ) && a == b
        {
            return Err(StrucioError::InvalidData(format!(
                "non-atomic export cannot overwrite its own input file '{}'",
                input_path.display()
            )));
        }
        Ok(())
    }
}

fn validate_scan_report(format: &'static str, report: &ScanReport) -> Result<()> {
    if !report.scan_completed || report.file_incomplete {
        let detail = report
            .warnings
            .first()
            .map(|w| format!("{}: {}", w.code, w.message))
            .unwrap_or_else(|| "incomplete or invalid input scan".to_string());
        return Err(StrucioError::parse(format, "scan", detail));
    }
    Ok(())
}

fn frame_passes_filter(frame: &Frame, energy_max: Option<f64>, fmax_max: Option<f64>) -> bool {
    if let Some(e_max) = energy_max
        && let Some(e) = frame.energy
        && e > e_max
    {
        return false;
    }
    if let Some(f_max) = fmax_max
        && let Some(fm) = frame.fmax(true)
        && fm > f_max
    {
        return false;
    }
    true
}

fn panic_message(payload: Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

fn record_panic(state: &SharedState, role: &str, payload: Box<dyn Any + Send>) {
    state.record_error(StrucioError::InvalidData(format!(
        "{role} thread panicked: {}",
        panic_message(payload)
    )));
}

fn recv_interruptible<T>(rx: &Receiver<T>, state: &SharedState) -> Option<T> {
    loop {
        if state.is_cancelled() || state.has_error() {
            return None;
        }
        match rx.recv_timeout(POLL_INTERVAL) {
            Ok(item) => {
                if state.is_cancelled() || state.has_error() {
                    return None;
                }
                return Some(item);
            }
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => return None,
        }
    }
}

fn send_interruptible<T>(
    tx: &Sender<T>,
    mut item: T,
    state: &SharedState,
) -> std::result::Result<(), ()> {
    loop {
        if state.is_cancelled() || state.has_error() {
            return Err(());
        }
        match tx.send_timeout(item, POLL_INTERVAL) {
            Ok(()) => return Ok(()),
            Err(SendTimeoutError::Timeout(returned)) => {
                item = returned;
            }
            Err(SendTimeoutError::Disconnected(_)) => return Err(()),
        }
    }
}

fn send_with_policy<T>(
    tx: &Sender<T>,
    mut item: T,
    state: &SharedState,
    policy: BackpressurePolicy,
    deadline: Option<Instant>,
) -> std::result::Result<(), PushError> {
    match policy {
        BackpressurePolicy::TryPush => match tx.try_send(item) {
            Ok(()) => Ok(()),
            Err(crossbeam_channel::TrySendError::Full(_)) => Err(PushError::Full),
            Err(crossbeam_channel::TrySendError::Disconnected(_)) => Err(closed_or_err(state)),
        },
        BackpressurePolicy::Block => loop {
            if state.is_cancelled() || state.has_error() {
                return Err(cancelled_or_err(state));
            }
            match tx.send_timeout(item, POLL_INTERVAL) {
                Ok(()) => return Ok(()),
                Err(SendTimeoutError::Timeout(returned)) => item = returned,
                Err(SendTimeoutError::Disconnected(_)) => return Err(closed_or_err(state)),
            }
        },
        BackpressurePolicy::WaitTimeout(_) => {
            let deadline = deadline.unwrap_or_else(Instant::now);
            match tx.try_send(item) {
                Ok(()) => return Ok(()),
                Err(crossbeam_channel::TrySendError::Disconnected(_)) => {
                    return Err(closed_or_err(state));
                }
                Err(crossbeam_channel::TrySendError::Full(returned)) => {
                    item = returned;
                }
            }
            loop {
                if state.is_cancelled() || state.has_error() {
                    return Err(cancelled_or_err(state));
                }
                let now = Instant::now();
                if now >= deadline {
                    return Err(PushError::Timeout);
                }
                let step = (deadline - now).min(POLL_INTERVAL);
                match tx.send_timeout(item, step) {
                    Ok(()) => return Ok(()),
                    Err(SendTimeoutError::Timeout(returned)) => item = returned,
                    Err(SendTimeoutError::Disconnected(_)) => return Err(closed_or_err(state)),
                }
            }
        }
    }
}

fn cancelled_or_err(state: &SharedState) -> PushError {
    if let Some(err) = state.first_error() {
        PushError::Failed(err)
    } else {
        PushError::Cancelled
    }
}

fn closed_or_err(state: &SharedState) -> PushError {
    if let Some(err) = state.first_error() {
        PushError::Failed(err)
    } else if state.is_cancelled() {
        PushError::Cancelled
    } else {
        PushError::Closed
    }
}

fn join_handles(state: &SharedState, role: &str, handles: &mut Vec<JoinHandle<()>>) {
    for h in handles.drain(..) {
        if let Err(payload) = h.join() {
            record_panic(state, role, payload);
        }
    }
}

fn spawn_text_stages(
    output_path: PathBuf,
    options: &ExportOptions,
    state: Arc<SharedState>,
) -> Result<(Sender<FrameItem>, Vec<JoinHandle<()>>, JoinHandle<()>)> {
    let workers = resolve_workers(options.workers);
    let queue_cap = (workers * 2).clamp(4, 64);
    let (tx_work, rx_work) = bounded::<FrameItem>(queue_cap);
    let (tx_out, rx_out) = bounded::<FormattedItem>(queue_cap);
    let pool = Arc::new(BufPool::new(queue_cap * 2, options.max_inflight_bytes));

    let format = options.format;
    let poscar_direct = options.poscar_direct;
    let mut worker_handles = Vec::with_capacity(workers);
    for idx in 0..workers {
        let rx = rx_work.clone();
        let tx = tx_out.clone();
        let pool = Arc::clone(&pool);
        let worker_state = Arc::clone(&state);
        let spawn_res = thread::Builder::new()
            .name(format!("strucio-fmt-{idx}"))
            .spawn(move || {
                let res = catch_unwind(AssertUnwindSafe(|| {
                    while let Some(item) = recv_interruptible(&rx, &worker_state) {
                        let mut buf = pool.pop();
                        let fmt_res = match format {
                            FormatKind::ExtXyz | FormatKind::Xyz => {
                                extxyz::format_frame_into(&item.frame, &mut buf)
                            }
                            FormatKind::Poscar => {
                                poscar::format_frame_into(&item.frame, poscar_direct, &mut buf)
                            }
                            _ => Err(StrucioError::unsupported(
                                format.as_str(),
                                "unsupported text export format",
                                Some("ase"),
                            )),
                        };
                        if let Err(err) = fmt_res {
                            worker_state.record_error(err);
                            pool.push(buf);
                            break;
                        }
                        if buf.capacity() > buf.len().saturating_mul(2).max(64 * 1024) {
                            buf.shrink_to_fit();
                        }
                        drop(item.frame);
                        let mut permit = item.permit;
                        permit.resize(buf.capacity().max(1));
                        let out_item = FormattedItem {
                            seq: item.seq,
                            buf,
                            _permit: permit,
                        };
                        if send_interruptible(&tx, out_item, &worker_state).is_err() {
                            break;
                        }
                    }
                }));
                if let Err(payload) = res {
                    record_panic(&worker_state, "formatter", payload);
                }
            });
        match spawn_res {
            Ok(h) => worker_handles.push(h),
            Err(e) => {
                state.cancel();
                drop(rx_work);
                drop(tx_out);
                drop(tx_work);
                join_handles(&state, "formatter", &mut worker_handles);
                return Err(StrucioError::io_plain(e));
            }
        }
    }
    drop(rx_work);
    drop(tx_out);

    let atomic = options.atomic;
    let compression = options.compression;
    let writer_state = Arc::clone(&state);
    let writer_handle = match thread::Builder::new()
        .name("strucio-writer".to_string())
        .spawn(move || {
            let caught = catch_unwind(AssertUnwindSafe(|| {
                let res = run_text_writer(
                    &output_path,
                    format,
                    atomic,
                    compression,
                    rx_out,
                    pool,
                    Arc::clone(&writer_state),
                );
                if let Err(err) = res {
                    writer_state.record_error(err);
                }
            }));
            if let Err(payload) = caught {
                record_panic(&writer_state, "writer", payload);
            }
            writer_state.finalize_state();
        }) {
        Ok(h) => h,
        Err(e) => {
            state.cancel();
            drop(tx_work);
            join_handles(&state, "formatter", &mut worker_handles);
            return Err(StrucioError::io_plain(e));
        }
    };

    Ok((tx_work, worker_handles, writer_handle))
}

fn run_text_writer(
    output_path: &Path,
    format: FormatKind,
    atomic: bool,
    compression: Compression,
    rx_out: Receiver<FormattedItem>,
    pool: Arc<BufPool>,
    state: Arc<SharedState>,
) -> Result<()> {
    let mut sink = OutputSink::open(output_path, atomic, compression, Arc::clone(&state))?;
    let mut next_seq: usize = 0;
    let mut pending: BTreeMap<usize, FormattedItem> = BTreeMap::new();

    while let Some(item) = recv_interruptible(&rx_out, &state) {
        if item.seq == next_seq {
            write_formatted(&mut sink, item, &pool, &state)?;
            next_seq += 1;
            while let Some(ready) = pending.remove(&next_seq) {
                if state.is_cancelled() || state.has_error() {
                    return Err(StrucioError::Cancelled);
                }
                write_formatted(&mut sink, ready, &pool, &state)?;
                next_seq += 1;
            }
        } else {
            pending.insert(item.seq, item);
        }
    }

    if state.has_error() {
        return Ok(());
    }
    if state.is_cancelled() {
        return Err(StrucioError::Cancelled);
    }
    if !pending.is_empty() {
        return Err(StrucioError::InvalidData(format!(
            "export pipeline exited with {} out-of-order frames pending (next_seq={next_seq})",
            pending.len()
        )));
    }
    match state.expected_count() {
        Some(expected) if expected == next_seq => {}
        Some(expected) => {
            return Err(StrucioError::InvalidData(format!(
                "export pipeline exited with missing frames (written={next_seq}, expected={expected})"
            )));
        }
        None => {
            return Err(StrucioError::InvalidData(
                "export producer exited before signalling clean completion".to_string(),
            ));
        }
    }
    if format == FormatKind::Poscar && state.frames_written() != 1 {
        return Err(StrucioError::InvalidData(format!(
            "POSCAR export requires exactly 1 selected frame, got {}",
            state.frames_written()
        )));
    }
    if !state.try_begin_commit() {
        return Err(StrucioError::Cancelled);
    }
    sink.commit()?;
    state.mark_committed();
    Ok(())
}

fn write_formatted(
    sink: &mut OutputSink,
    item: FormattedItem,
    pool: &BufPool,
    state: &SharedState,
) -> Result<()> {
    sink.write_all(&item.buf)?;
    state.inc_written();
    pool.push(item.buf);
    Ok(())
}

fn spawn_ase_traj_stage(
    output_path: PathBuf,
    atomic: bool,
    state: Arc<SharedState>,
) -> Result<(Sender<FrameItem>, JoinHandle<()>)> {
    let (tx_work, rx_work) = bounded::<FrameItem>(8);
    let writer_state = Arc::clone(&state);
    let handle = thread::Builder::new()
        .name("strucio-traj-writer".to_string())
        .spawn(move || {
            let caught = catch_unwind(AssertUnwindSafe(|| {
                let res =
                    run_ase_traj_writer(&output_path, atomic, rx_work, Arc::clone(&writer_state));
                if let Err(err) = res {
                    writer_state.record_error(err);
                }
            }));
            if let Err(payload) = caught {
                record_panic(&writer_state, "traj-writer", payload);
            }
            writer_state.finalize_state();
        })
        .map_err(StrucioError::io_plain)?;
    Ok((tx_work, handle))
}

fn run_ase_traj_writer(
    output_path: &Path,
    atomic: bool,
    rx_work: Receiver<FrameItem>,
    state: Arc<SharedState>,
) -> Result<()> {
    if atomic {
        let mut tmp = TempAtomicFile::create(output_path)?;
        let temp_path = tmp.temp_path().to_path_buf();
        let file = tmp.take_file();
        let mut writer = AseTrajWriter::from_file(file, temp_path)?;
        let mut written: usize = 0;
        while let Some(item) = recv_interruptible(&rx_work, &state) {
            writer.write_frame(&item.frame)?;
            state.inc_written();
            written += 1;
            drop(item);
        }
        verify_ready_to_commit(&state, written)?;
        let file = writer.finish_into_file()?;
        let len = file
            .metadata()
            .map_err(|e| StrucioError::io(tmp.temp_path(), e))?
            .len();
        tmp.restore_file(file);
        if !state.try_begin_commit() {
            return Err(StrucioError::Cancelled);
        }
        tmp.commit()?;
        state.add_bytes_written(len);
        state.mark_committed();
        Ok(())
    } else {
        let mut writer = AseTrajWriter::create(output_path)?;
        let mut written: usize = 0;
        while let Some(item) = recv_interruptible(&rx_work, &state) {
            writer.write_frame(&item.frame)?;
            state.inc_written();
            written += 1;
            drop(item);
        }
        verify_ready_to_commit(&state, written)?;
        if !state.try_begin_commit() {
            return Err(StrucioError::Cancelled);
        }
        writer.finish()?;
        let len = std::fs::metadata(output_path)
            .map_err(|e| StrucioError::io(output_path, e))?
            .len();
        state.add_bytes_written(len);
        state.mark_committed();
        Ok(())
    }
}

fn verify_ready_to_commit(state: &SharedState, written: usize) -> Result<()> {
    if state.has_error() {
        return Err(StrucioError::Cancelled);
    }
    if state.is_cancelled() {
        return Err(StrucioError::Cancelled);
    }
    match state.expected_count() {
        Some(expected) if expected == written => Ok(()),
        Some(expected) => Err(StrucioError::InvalidData(format!(
            "ASE .traj export exited with missing frames (written={written}, expected={expected})"
        ))),
        None => Err(StrucioError::InvalidData(
            "ASE .traj producer exited before signalling clean completion".to_string(),
        )),
    }
}

/// Lock-free handle allowing cancellation from another thread without holding writer/job locks.
#[derive(Clone)]
pub struct CancelHandle {
    state: Arc<SharedState>,
}

impl CancelHandle {
    pub fn cancel(&self) {
        let _ = self.state.cancel();
    }

    pub fn is_cancelled(&self) -> bool {
        self.state.is_cancelled()
    }
}

/// Handle to a running background export job.
///
/// Dropping the handle without calling `wait()` cancels the job and joins all threads cleanly,
/// leaving no orphaned `.tmp` files when `atomic=true`.
pub struct ExportJob {
    output_path: PathBuf,
    state: Arc<SharedState>,
    producer: Option<JoinHandle<()>>,
    workers: Vec<JoinHandle<()>>,
    writer: Option<JoinHandle<()>>,
}

impl ExportJob {
    /// Start an asynchronous export job from an in-memory vector of `Frame`s.
    pub fn from_frames<P: AsRef<Path>>(
        frames: Vec<Frame>,
        output_path: P,
        options: ExportOptions,
    ) -> Result<Self> {
        validate_options(&options)?;
        let output_path = output_path.as_ref().to_path_buf();
        let indices = options.selection.resolve(frames.len())?;
        let state = SharedState::new(options.max_inflight_bytes, Some(indices.len()));

        let (tx_work, mut workers, writer) = if options.format == FormatKind::AseTraj {
            let (tx, w) =
                spawn_ase_traj_stage(output_path.clone(), options.atomic, Arc::clone(&state))?;
            (tx, Vec::new(), w)
        } else {
            spawn_text_stages(output_path.clone(), &options, Arc::clone(&state))?
        };

        let prod_state = Arc::clone(&state);
        let energy_max = options.energy_max;
        let fmax_max = options.fmax_max;
        let producer = match thread::Builder::new()
            .name("strucio-producer".to_string())
            .spawn(move || {
                let tx_work = tx_work;
                let caught = catch_unwind(AssertUnwindSafe(|| {
                    let mut seq: usize = 0;
                    for idx in indices {
                        if prod_state.is_cancelled() || prod_state.has_error() {
                            return;
                        }
                        let frame = frames[idx].clone();
                        if !frame_passes_filter(&frame, energy_max, fmax_max) {
                            continue;
                        }
                        let bytes = estimate_frame_bytes(&frame);
                        let Ok(permit) = prod_state.acquire_blocking(bytes) else {
                            return;
                        };
                        prod_state.inc_read();
                        if send_interruptible(
                            &tx_work,
                            FrameItem { seq, frame, permit },
                            &prod_state,
                        )
                        .is_err()
                        {
                            return;
                        }
                        seq += 1;
                    }
                    prod_state.mark_intake_complete(seq);
                }));
                if let Err(payload) = caught {
                    record_panic(&prod_state, "producer", payload);
                }
                drop(tx_work);
            }) {
            Ok(h) => h,
            Err(e) => {
                state.cancel();
                join_handles(&state, "formatter", &mut workers);
                let _ = writer.join();
                return Err(StrucioError::io_plain(e));
            }
        };

        Ok(Self {
            output_path,
            state,
            producer: Some(producer),
            workers,
            writer: Some(writer),
        })
    }

    /// Start an asynchronous streaming export job directly from an input trajectory file.
    pub fn from_file<P: AsRef<Path>, Q: AsRef<Path>>(
        input_path: P,
        output_path: Q,
        options: ExportOptions,
    ) -> Result<Self> {
        validate_options(&options)?;
        let input_path = input_path.as_ref().to_path_buf();
        let output_path = output_path.as_ref().to_path_buf();
        if !options.atomic {
            ensure_not_same_file(&input_path, &output_path)?;
        }
        if has_compressed_extension(&input_path) {
            return Err(StrucioError::unsupported(
                "compressed",
                "compressed input reading is not yet implemented",
                Some("ase"),
            ));
        }
        if is_legacy_pickle_traj(&input_path) {
            return Err(StrucioError::unsupported(
                "pickle_traj",
                "legacy pickle .traj files are not parsed in Rust",
                Some("ase"),
            ));
        }
        let input_fmt = detect_format(&input_path).ok_or_else(|| {
            StrucioError::unsupported(
                "unknown",
                format!("cannot detect format of '{}'", input_path.display()),
                Some("ase"),
            )
        })?;
        match input_fmt {
            FormatKind::ExtXyz | FormatKind::Xyz | FormatKind::Poscar | FormatKind::AseTraj => {}
            other => {
                return Err(StrucioError::unsupported(
                    other.as_str(),
                    "streaming export reader for this input format is not yet implemented",
                    Some("ase"),
                ));
            }
        }

        let state = SharedState::new(options.max_inflight_bytes, None);
        let (tx_work, mut workers, writer) = if options.format == FormatKind::AseTraj {
            let (tx, w) =
                spawn_ase_traj_stage(output_path.clone(), options.atomic, Arc::clone(&state))?;
            (tx, Vec::new(), w)
        } else {
            spawn_text_stages(output_path.clone(), &options, Arc::clone(&state))?
        };

        let prod_state = Arc::clone(&state);
        let selection = options.selection.clone();
        let energy_max = options.energy_max;
        let fmax_max = options.fmax_max;
        let producer = match thread::Builder::new()
            .name("strucio-reader".to_string())
            .spawn(move || {
                // Keep tx_work alive until any error has been recorded so the writer
                // cannot observe EOF and commit a partial file before record_error runs.
                let tx_work = tx_work;
                let caught = catch_unwind(AssertUnwindSafe(|| {
                    run_file_producer(
                        &input_path,
                        input_fmt,
                        &selection,
                        energy_max,
                        fmax_max,
                        &tx_work,
                        &prod_state,
                    )
                }));
                match caught {
                    Ok(Ok(Some(emitted))) => {
                        prod_state.mark_intake_complete(emitted);
                    }
                    Ok(Ok(None)) => {}
                    Ok(Err(err)) => {
                        prod_state.record_error(err);
                    }
                    Err(payload) => {
                        record_panic(&prod_state, "reader", payload);
                    }
                }
                drop(tx_work);
            }) {
            Ok(h) => h,
            Err(e) => {
                state.cancel();
                join_handles(&state, "formatter", &mut workers);
                let _ = writer.join();
                return Err(StrucioError::io_plain(e));
            }
        };

        Ok(Self {
            output_path,
            state,
            producer: Some(producer),
            workers,
            writer: Some(writer),
        })
    }

    pub fn progress(&self) -> ExportProgress {
        self.state.progress()
    }

    pub fn is_finished(&self) -> bool {
        self.state.progress().state != JobState::Running
    }

    pub fn cancel(&self) {
        let _ = self.state.cancel();
    }

    pub fn cancel_handle(&self) -> CancelHandle {
        CancelHandle {
            state: Arc::clone(&self.state),
        }
    }

    /// Block until the export completes, fails, or is cancelled.
    pub fn wait(mut self) -> Result<ExportResult> {
        self.join_all();
        self.state.finalize_state();
        if let Some(err) = self.state.take_owned_error() {
            return Err(err);
        }
        let prog = self.state.progress();
        if prog.state == JobState::Cancelled {
            return Err(StrucioError::Cancelled);
        }
        if prog.state != JobState::Completed {
            return Err(StrucioError::InvalidData(
                "export job exited without completing".to_string(),
            ));
        }
        Ok(ExportResult {
            frames_written: prog.frames_written,
            bytes_written: prog.bytes_written,
            output_path: self.output_path.clone(),
            elapsed: prog.elapsed,
        })
    }

    fn join_all(&mut self) {
        if let Some(h) = self.producer.take()
            && let Err(payload) = h.join()
        {
            record_panic(&self.state, "producer", payload);
        }
        join_handles(&self.state, "formatter", &mut self.workers);
        if let Some(h) = self.writer.take()
            && let Err(payload) = h.join()
        {
            record_panic(&self.state, "writer", payload);
        }
    }
}

impl std::fmt::Debug for ExportJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExportJob")
            .field("output_path", &self.output_path)
            .field("progress", &self.progress())
            .finish()
    }
}

impl Drop for ExportJob {
    fn drop(&mut self) {
        if self.producer.is_some() || !self.workers.is_empty() || self.writer.is_some() {
            let _ = self.state.cancel();
            self.join_all();
        }
    }
}

/// Returns `Ok(Some(emitted))` on clean completion, or `Ok(None)` if aborted cooperatively.
fn run_file_producer(
    input_path: &Path,
    input_fmt: FormatKind,
    selection: &FrameSelection,
    energy_max: Option<f64>,
    fmax_max: Option<f64>,
    tx_work: &Sender<FrameItem>,
    state: &Arc<SharedState>,
) -> Result<Option<usize>> {
    let mut seq: usize = 0;
    match input_fmt {
        FormatKind::ExtXyz | FormatKind::Xyz => {
            let reader = ExtXyzReader::open(input_path, Some(&state.cancel))?;
            validate_scan_report("extxyz", reader.report())?;
            let indices = selection.resolve(reader.len())?;
            state.set_frames_total(indices.len());
            for idx in indices {
                if state.is_cancelled() || state.has_error() {
                    return Ok(None);
                }
                let idx_i64 = i64::try_from(idx).map_err(|_| {
                    StrucioError::InvalidData(format!("frame index {idx} overflows i64"))
                })?;
                let frame = reader.read_frame(idx_i64)?;
                if !frame_passes_filter(&frame, energy_max, fmax_max) {
                    continue;
                }
                let bytes = estimate_frame_bytes(&frame);
                let Ok(permit) = state.acquire_blocking(bytes) else {
                    return Ok(None);
                };
                state.inc_read();
                if send_interruptible(tx_work, FrameItem { seq, frame, permit }, state).is_err() {
                    return Ok(None);
                }
                seq += 1;
            }
        }
        FormatKind::AseTraj => {
            let reader = AseTrajReader::open(input_path, Some(&state.cancel))?;
            validate_scan_report("ase_traj", reader.report())?;
            let indices = selection.resolve(reader.len())?;
            state.set_frames_total(indices.len());
            for idx in indices {
                if state.is_cancelled() || state.has_error() {
                    return Ok(None);
                }
                let idx_i64 = i64::try_from(idx).map_err(|_| {
                    StrucioError::InvalidData(format!("frame index {idx} overflows i64"))
                })?;
                let frame = reader.read_frame(idx_i64)?;
                if !frame_passes_filter(&frame, energy_max, fmax_max) {
                    continue;
                }
                let bytes = estimate_frame_bytes(&frame);
                let Ok(permit) = state.acquire_blocking(bytes) else {
                    return Ok(None);
                };
                state.inc_read();
                if send_interruptible(tx_work, FrameItem { seq, frame, permit }, state).is_err() {
                    return Ok(None);
                }
                seq += 1;
            }
        }
        FormatKind::Poscar => {
            let indices = selection.resolve(1)?;
            state.set_frames_total(indices.len());
            if !indices.is_empty() {
                if state.is_cancelled() || state.has_error() {
                    return Ok(None);
                }
                let base_frame = poscar::read_path(input_path)?;
                if frame_passes_filter(&base_frame, energy_max, fmax_max) {
                    for _ in indices {
                        if state.is_cancelled() || state.has_error() {
                            return Ok(None);
                        }
                        let frame = base_frame.clone();
                        let bytes = estimate_frame_bytes(&frame);
                        let Ok(permit) = state.acquire_blocking(bytes) else {
                            return Ok(None);
                        };
                        state.inc_read();
                        if send_interruptible(tx_work, FrameItem { seq, frame, permit }, state)
                            .is_err()
                        {
                            return Ok(None);
                        }
                        seq += 1;
                    }
                }
            }
        }
        other => {
            return Err(StrucioError::unsupported(
                other.as_str(),
                "streaming export reader for this input format is not yet implemented",
                Some("ase"),
            ));
        }
    }
    Ok(Some(seq))
}

/// Streaming push-based asynchronous writer suitable for MD/optimization loops.
///
/// Dropping without calling `finish()` cancels the background pipeline and deletes any
/// uncommitted `.tmp` file when `atomic=true`.
pub struct AsyncWriter {
    output_path: PathBuf,
    format: FormatKind,
    energy_max: Option<f64>,
    fmax_max: Option<f64>,
    policy: BackpressurePolicy,
    state: Arc<SharedState>,
    tx_work: Option<Sender<FrameItem>>,
    next_seq: Mutex<usize>,
    workers: Vec<JoinHandle<()>>,
    writer: Option<JoinHandle<()>>,
}

impl AsyncWriter {
    pub fn create<P: AsRef<Path>>(
        output_path: P,
        options: ExportOptions,
        policy: BackpressurePolicy,
    ) -> Result<Self> {
        validate_options(&options)?;
        if options.selection != FrameSelection::All {
            return Err(StrucioError::InvalidData(
                "AsyncWriter does not support frame selection; use ExportJob instead".to_string(),
            ));
        }
        let output_path = output_path.as_ref().to_path_buf();
        let state = SharedState::new(options.max_inflight_bytes, None);
        let (tx_work, workers, writer) = if options.format == FormatKind::AseTraj {
            let (tx, w) =
                spawn_ase_traj_stage(output_path.clone(), options.atomic, Arc::clone(&state))?;
            (tx, Vec::new(), w)
        } else {
            spawn_text_stages(output_path.clone(), &options, Arc::clone(&state))?
        };

        Ok(Self {
            output_path,
            format: options.format,
            energy_max: options.energy_max,
            fmax_max: options.fmax_max,
            policy,
            state,
            tx_work: Some(tx_work),
            next_seq: Mutex::new(0),
            workers,
            writer: Some(writer),
        })
    }

    pub fn push(&self, frame: Frame) -> std::result::Result<(), PushError> {
        self.push_with_policy(frame, self.policy)
    }

    pub fn push_with_policy(
        &self,
        frame: Frame,
        policy: BackpressurePolicy,
    ) -> std::result::Result<(), PushError> {
        let Some(ref tx) = self.tx_work else {
            return Err(PushError::Closed);
        };
        if self.state.is_cancelled() || self.state.has_error() {
            return Err(cancelled_or_err(&self.state));
        }
        if !frame_passes_filter(&frame, self.energy_max, self.fmax_max) {
            return Ok(());
        }

        let deadline = match policy {
            BackpressurePolicy::WaitTimeout(d) => Some(Instant::now() + d),
            _ => None,
        };

        let bytes = estimate_frame_bytes(&frame);
        let permit = match policy {
            BackpressurePolicy::TryPush => self.state.try_acquire(bytes),
            BackpressurePolicy::Block => self.state.acquire_blocking(bytes),
            BackpressurePolicy::WaitTimeout(_) => {
                self.state
                    .acquire_deadline(bytes, deadline.unwrap_or_else(Instant::now))
            }
        }
        .map_err(|e| match e {
            AcquireError::Full => PushError::Full,
            AcquireError::Timeout => PushError::Timeout,
            AcquireError::Cancelled => cancelled_or_err(&self.state),
            AcquireError::Closed => closed_or_err(&self.state),
        })?;

        let mut seq_guard = match policy {
            BackpressurePolicy::TryPush => match self.next_seq.try_lock() {
                Ok(g) => g,
                Err(std::sync::TryLockError::WouldBlock) => return Err(PushError::Full),
                Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            },
            BackpressurePolicy::Block => self.next_seq.lock().unwrap_or_else(|e| e.into_inner()),
            BackpressurePolicy::WaitTimeout(_) => {
                let dl = deadline.unwrap_or_else(Instant::now);
                loop {
                    if self.state.is_cancelled() || self.state.has_error() {
                        return Err(cancelled_or_err(&self.state));
                    }
                    match self.next_seq.try_lock() {
                        Ok(g) => break g,
                        Err(std::sync::TryLockError::Poisoned(e)) => break e.into_inner(),
                        Err(std::sync::TryLockError::WouldBlock) => {
                            let now = Instant::now();
                            if now >= dl {
                                return Err(PushError::Timeout);
                            }
                            thread::sleep((dl - now).min(LOCK_RETRY_INTERVAL));
                        }
                    }
                }
            }
        };

        if self.state.is_cancelled() || self.state.has_error() {
            return Err(cancelled_or_err(&self.state));
        }
        let seq = *seq_guard;
        if self.format == FormatKind::Poscar && seq >= 1 {
            let err = StrucioError::InvalidData(
                "POSCAR AsyncWriter accepts at most 1 frame".to_string(),
            );
            return Err(PushError::Failed(Arc::new(err)));
        }
        send_with_policy(
            tx,
            FrameItem { seq, frame, permit },
            &self.state,
            policy,
            deadline,
        )?;
        *seq_guard = seq + 1;
        self.state.inc_read();
        Ok(())
    }

    pub fn progress(&self) -> ExportProgress {
        self.state.progress()
    }

    pub fn cancel(&self) {
        let _ = self.state.cancel();
    }

    pub fn cancel_handle(&self) -> CancelHandle {
        CancelHandle {
            state: Arc::clone(&self.state),
        }
    }

    /// Close the input channel, wait for all queued frames to be flushed and committed,
    /// and return the final export summary.
    pub fn finish(mut self) -> Result<ExportResult> {
        self.state.close_intake();
        let emitted = *self.next_seq.lock().unwrap_or_else(|e| e.into_inner());
        if !self.state.has_error() && !self.state.is_cancelled() {
            self.state.mark_intake_complete(emitted);
        }
        self.tx_work.take();
        self.join_all();
        self.state.finalize_state();
        if let Some(err) = self.state.take_owned_error() {
            return Err(err);
        }
        let prog = self.state.progress();
        if prog.state == JobState::Cancelled {
            return Err(StrucioError::Cancelled);
        }
        if prog.state != JobState::Completed {
            return Err(StrucioError::InvalidData(
                "async writer exited without completing".to_string(),
            ));
        }
        Ok(ExportResult {
            frames_written: prog.frames_written,
            bytes_written: prog.bytes_written,
            output_path: self.output_path.clone(),
            elapsed: prog.elapsed,
        })
    }

    fn join_all(&mut self) {
        self.tx_work.take();
        join_handles(&self.state, "formatter", &mut self.workers);
        if let Some(h) = self.writer.take()
            && let Err(payload) = h.join()
        {
            record_panic(&self.state, "writer", payload);
        }
    }
}

impl std::fmt::Debug for AsyncWriter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncWriter")
            .field("output_path", &self.output_path)
            .field("format", &self.format)
            .field("progress", &self.progress())
            .finish()
    }
}

impl Drop for AsyncWriter {
    fn drop(&mut self) {
        if self.tx_work.is_some() || !self.workers.is_empty() || self.writer.is_some() {
            let _ = self.state.cancel();
            self.join_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::budget::JobState;

    #[test]
    fn buf_pool_enforces_total_byte_cap_and_drops_oversized() {
        let pool = BufPool::new(16, 4 * 1024 * 1024); // cap = 1 MiB (MIN_POOL_TOTAL_BYTES)
        assert_eq!(pool.max_total_bytes, MIN_POOL_TOTAL_BYTES);

        // Oversized single buffer (> MAX_POOLED_BUF_BYTES) is never retained.
        let big = Vec::<u8>::with_capacity(MAX_POOLED_BUF_BYTES + 1024);
        pool.push(big);
        assert_eq!(pool.retained_bytes.load(Ordering::Acquire), 0);

        // Fill pool to its 1 MiB cap; third 512 KiB buffer must be discarded.
        let b1 = Vec::<u8>::with_capacity(512 * 1024);
        let b2 = Vec::<u8>::with_capacity(512 * 1024);
        let b3 = Vec::<u8>::with_capacity(512 * 1024);
        pool.push(b1);
        pool.push(b2);
        pool.push(b3);
        assert_eq!(pool.retained_bytes.load(Ordering::Acquire), 1024 * 1024);

        // Popping decrements retained_bytes back to zero.
        let _ = pool.pop();
        let _ = pool.pop();
        assert_eq!(pool.retained_bytes.load(Ordering::Acquire), 0);
    }

    #[test]
    fn permit_resize_tracks_buffer_capacity_and_releases_on_drop() {
        let state = SharedState::new(1024 * 1024, Some(1));
        {
            let mut permit = state.acquire_blocking(256).unwrap();
            assert_eq!(state.progress().inflight_bytes, 256);

            let mut buf = Vec::<u8>::with_capacity(4096);
            buf.extend_from_slice(b"hello");
            permit.resize(buf.capacity().max(1));
            assert_eq!(state.progress().inflight_bytes, 4096);

            buf.shrink_to_fit();
            permit.resize(buf.capacity().max(1));
            assert_eq!(state.progress().inflight_bytes, buf.capacity().max(1));
        }
        assert_eq!(state.progress().inflight_bytes, 0);
    }

    #[test]
    fn terminal_commit_boundary_and_panic_recording() {
        // Once try_begin_commit() succeeds, cancel() is a no-op and mark_committed() wins.
        let state = SharedState::new(4096, Some(1));
        assert!(state.try_begin_commit());
        assert!(!state.cancel());
        assert!(!state.is_cancelled());
        state.mark_committed();
        assert!(!state.cancel());
        state.finalize_state();
        assert_eq!(state.progress().state, JobState::Completed);

        // record_error ignores Cancelled and preserves the first operational error across panics.
        let s2 = SharedState::new(4096, Some(1));
        s2.record_error(StrucioError::Cancelled);
        assert!(!s2.has_error());
        s2.finalize_state();
        assert_eq!(s2.progress().state, JobState::Cancelled);

        let s3 = SharedState::new(4096, Some(1));
        s3.record_error(StrucioError::InvalidData("original failure".to_string()));
        record_panic(&s3, "formatter", Box::new("boom"));
        assert_eq!(
            s3.first_error().unwrap().to_string(),
            "invalid data: original failure"
        );
        s3.finalize_state();
        assert_eq!(s3.progress().state, JobState::Failed);

        // Pure panic without prior error is recorded and transitions to Failed.
        let s4 = SharedState::new(4096, Some(1));
        record_panic(&s4, "worker", Box::new("panic msg"));
        assert!(s4.first_error().unwrap().to_string().contains("panic msg"));
        s4.finalize_state();
        assert_eq!(s4.progress().state, JobState::Failed);
    }

    #[test]
    fn wait_timeout_enforces_single_deadline_under_budget_and_seq_lock_contention() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("deadline.extxyz");
        let mut opts = ExportOptions::new(FormatKind::ExtXyz);
        opts.max_inflight_bytes = 512;
        opts.workers = 1;
        let writer = Arc::new(
            AsyncWriter::create(&out, opts, BackpressurePolicy::WaitTimeout(Duration::from_millis(30)))
                .unwrap(),
        );

        // Hold next_seq mutex directly to simulate a stalled Block push holding the lock.
        let guard = writer.next_seq.lock().unwrap();
        let t0 = Instant::now();
        let res = writer.push_with_policy(
            Frame {
                numbers: vec![1],
                positions: vec![0.0, 0.0, 0.0],
                ..Frame::default()
            },
            BackpressurePolicy::WaitTimeout(Duration::from_millis(30)),
        );
        let dt = t0.elapsed();
        assert!(matches!(res, Err(PushError::Timeout)), "got {res:?}");
        assert!(dt < Duration::from_millis(150), "timeout took {dt:?}");

        // Zero-duration wait must return Timeout immediately when next_seq is contended.
        let t1 = Instant::now();
        let res_zero = writer.push_with_policy(
            Frame {
                numbers: vec![1],
                positions: vec![0.0, 0.0, 0.0],
                ..Frame::default()
            },
            BackpressurePolicy::WaitTimeout(Duration::ZERO),
        );
        assert!(matches!(res_zero, Err(PushError::Timeout)), "got {res_zero:?}");
        assert!(t1.elapsed() < Duration::from_millis(50));
        drop(guard);

        // Hold the full byte budget via a permit; WaitTimeout(0) must return Timeout immediately.
        let permit = writer.state.acquire_blocking(512).unwrap();
        let res_budget = writer.push_with_policy(
            Frame {
                numbers: vec![1],
                positions: vec![0.0, 0.0, 0.0],
                ..Frame::default()
            },
            BackpressurePolicy::WaitTimeout(Duration::ZERO),
        );
        assert!(
            matches!(res_budget, Err(PushError::Timeout)),
            "got {res_budget:?}"
        );
        drop(permit);

        // Combined multi-phase contention: budget is freed at ~25ms, then next_seq stays locked
        // until ~90ms. A single 55ms WaitTimeout must wait past 25ms AND still time out at ~55ms
        // (proving both phases share one absolute deadline instead of resetting per phase).
        let permit2 = writer.state.acquire_blocking(512).unwrap();
        let release_permit = thread::spawn(move || {
            thread::sleep(Duration::from_millis(25));
            drop(permit2);
        });
        let w_lock = Arc::clone(&writer);
        let (locked_tx, locked_rx) = crossbeam_channel::bounded(1);
        let hold_lock = thread::spawn(move || {
            let g = w_lock.next_seq.lock().unwrap();
            let _ = locked_tx.send(());
            thread::sleep(Duration::from_millis(95));
            drop(g);
        });
        locked_rx.recv().unwrap();
        let t2 = Instant::now();
        let res_combined = writer.push_with_policy(
            Frame {
                numbers: vec![1],
                positions: vec![0.0, 0.0, 0.0],
                ..Frame::default()
            },
            BackpressurePolicy::WaitTimeout(Duration::from_millis(55)),
        );
        let dt2 = t2.elapsed();
        assert!(
            matches!(res_combined, Err(PushError::Timeout)),
            "got {res_combined:?}"
        );
        assert!(dt2 >= Duration::from_millis(20), "returned too early: {dt2:?}");
        assert!(
            dt2 < Duration::from_millis(90),
            "exceeded shared 55ms deadline: {dt2:?}"
        );
        release_permit.join().unwrap();
        hold_lock.join().unwrap();

        let writer = Arc::try_unwrap(writer).unwrap();
        writer.cancel();
        let _ = writer.finish();
    }
}
