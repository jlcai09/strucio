//! Byte-bounded in-flight memory budget and shared pipeline coordination state.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use strucio_core::{ArrayData, CancelToken, Constraint, Frame, MetaValue, StrucioError};

/// Lifecycle state of an export job or streaming writer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum JobState {
    Running = 0,
    Completed = 1,
    Cancelled = 2,
    Failed = 3,
}

impl JobState {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Running,
            1 => Self::Completed,
            2 => Self::Cancelled,
            _ => Self::Failed,
        }
    }
}

/// Synchronized terminal transition controlling the commit boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TerminalState {
    Open,
    Committing,
    Committed,
    Cancelled,
    Failed,
}

/// Snapshot of live progress metrics for an `ExportJob` or `AsyncWriter`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExportProgress {
    pub frames_total: Option<usize>,
    pub frames_read: usize,
    pub frames_written: usize,
    pub bytes_written: u64,
    pub inflight_bytes: usize,
    pub state: JobState,
    pub elapsed: Duration,
}

/// Shared atomic/condvar state connecting producer, workers, and writer threads.
pub struct SharedState {
    pub cancel: CancelToken,
    pub limit_bytes: usize,
    budget: Mutex<BudgetInner>,
    cond: Condvar,
    has_total: AtomicU8,
    frames_total: AtomicUsize,
    frames_read: AtomicUsize,
    frames_written: AtomicUsize,
    bytes_written: AtomicU64,
    has_expected_count: AtomicBool,
    expected_count: AtomicUsize,
    state: AtomicU8,
    first_error: Mutex<Option<Arc<StrucioError>>>,
    start: Instant,
}

struct BudgetInner {
    used: usize,
    terminal: TerminalState,
    closed: bool,
}

/// RAII byte reservation inside `SharedState`. Drops release bytes and wake waiters.
pub struct BudgetPermit {
    state: Arc<SharedState>,
    bytes: usize,
}

impl BudgetPermit {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Update the accounted byte reservation to `new_bytes` without blocking.
    ///
    /// Used when converting an already-admitted `Frame` into its formatted byte buffer so
    /// live `inflight_bytes` tracks retained buffer capacity without risking cross-worker deadlocks.
    pub fn resize(&mut self, new_bytes: usize) {
        if new_bytes == self.bytes {
            return;
        }
        let mut inner = self.state.budget.lock().unwrap_or_else(|e| e.into_inner());
        if new_bytes < self.bytes {
            let delta = self.bytes - new_bytes;
            inner.used = inner.used.saturating_sub(delta);
            self.bytes = new_bytes;
            drop(inner);
            self.state.cond.notify_all();
        } else {
            let delta = new_bytes - self.bytes;
            inner.used = inner.used.saturating_add(delta);
            self.bytes = new_bytes;
        }
    }
}

impl Drop for BudgetPermit {
    fn drop(&mut self) {
        if self.bytes == 0 {
            return;
        }
        let mut inner = self.state.budget.lock().unwrap_or_else(|e| e.into_inner());
        inner.used = inner.used.saturating_sub(self.bytes);
        drop(inner);
        self.state.cond.notify_all();
    }
}

/// Failure reason returned by `SharedState::acquire_*`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcquireError {
    Full,
    Timeout,
    Cancelled,
    Closed,
}

impl SharedState {
    pub fn new(limit_bytes: usize, frames_total: Option<usize>) -> Arc<Self> {
        Arc::new(Self {
            cancel: CancelToken::new(),
            limit_bytes: limit_bytes.max(1),
            budget: Mutex::new(BudgetInner {
                used: 0,
                terminal: TerminalState::Open,
                closed: false,
            }),
            cond: Condvar::new(),
            has_total: AtomicU8::new(u8::from(frames_total.is_some())),
            frames_total: AtomicUsize::new(frames_total.unwrap_or(0)),
            frames_read: AtomicUsize::new(0),
            frames_written: AtomicUsize::new(0),
            bytes_written: AtomicU64::new(0),
            has_expected_count: AtomicBool::new(false),
            expected_count: AtomicUsize::new(0),
            state: AtomicU8::new(JobState::Running as u8),
            first_error: Mutex::new(None),
            start: Instant::now(),
        })
    }

    pub fn set_frames_total(&self, total: usize) {
        self.frames_total.store(total, Ordering::Release);
        self.has_total.store(1, Ordering::Release);
    }

    /// Record the exact sequence count produced by a clean, error-free, uncancelled producer.
    ///
    /// Writers require this count to match before committing so producer/worker failures or
    /// panics can never race ahead into atomic publication.
    pub fn mark_intake_complete(&self, count: usize) {
        self.expected_count.store(count, Ordering::Release);
        self.has_expected_count.store(true, Ordering::Release);
    }

    /// Returns `Some(count)` only if the producer/writer intake completed cleanly.
    pub fn expected_count(&self) -> Option<usize> {
        if self.has_expected_count.load(Ordering::Acquire) {
            Some(self.expected_count.load(Ordering::Acquire))
        } else {
            None
        }
    }

    pub fn inc_read(&self) {
        self.frames_read.fetch_add(1, Ordering::Relaxed);
    }

    pub fn inc_written(&self) {
        self.frames_written.fetch_add(1, Ordering::Relaxed);
    }

    pub fn add_bytes_written(&self, n: u64) {
        self.bytes_written.fetch_add(n, Ordering::Relaxed);
    }

    pub fn frames_written(&self) -> usize {
        self.frames_written.load(Ordering::Acquire)
    }

    pub fn bytes_written(&self) -> u64 {
        self.bytes_written.load(Ordering::Acquire)
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.is_cancelled()
    }

    /// Cooperatively cancel if the job has not yet crossed its commit boundary.
    ///
    /// Returns `true` if cancellation was initiated by this call.
    pub fn cancel(&self) -> bool {
        let mut inner = self.budget.lock().unwrap_or_else(|e| e.into_inner());
        match inner.terminal {
            TerminalState::Open => {
                inner.terminal = TerminalState::Cancelled;
                self.cancel.cancel();
                drop(inner);
                self.cond.notify_all();
                true
            }
            TerminalState::Committing
            | TerminalState::Committed
            | TerminalState::Cancelled
            | TerminalState::Failed => false,
        }
    }

    pub fn close_intake(&self) {
        let mut inner = self.budget.lock().unwrap_or_else(|e| e.into_inner());
        inner.closed = true;
        drop(inner);
        self.cond.notify_all();
    }

    /// Record the first operational error (ignoring cooperative `Cancelled`) and abort.
    pub fn record_error(&self, err: StrucioError) {
        if err.is_cancelled() {
            let _ = self.cancel();
            return;
        }
        {
            let mut slot = self.first_error.lock().unwrap_or_else(|e| e.into_inner());
            if slot.is_none() {
                *slot = Some(Arc::new(err));
            }
        }
        let mut inner = self.budget.lock().unwrap_or_else(|e| e.into_inner());
        if inner.terminal != TerminalState::Committed {
            inner.terminal = TerminalState::Failed;
            self.cancel.cancel();
        }
        drop(inner);
        self.cond.notify_all();
    }

    /// Non-destructively retrieve the immutable shared first error.
    pub fn first_error(&self) -> Option<Arc<StrucioError>> {
        self.first_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Extract the first error when the caller owns final teardown.
    pub fn take_owned_error(&self) -> Option<StrucioError> {
        let arc = self
            .first_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()?;
        Some(match Arc::try_unwrap(arc) {
            Ok(err) => err,
            Err(shared) => StrucioError::InvalidData(shared.to_string()),
        })
    }

    pub fn has_error(&self) -> bool {
        self.first_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .is_some()
    }

    /// Atomically cross the commit boundary if no error or cancellation has occurred.
    ///
    /// Once this returns `true`, `cancel()` becomes a no-op so publication and terminal
    /// status can never disagree.
    pub fn try_begin_commit(&self) -> bool {
        if self.has_error() {
            return false;
        }
        let mut inner = self.budget.lock().unwrap_or_else(|e| e.into_inner());
        if inner.terminal == TerminalState::Open && !self.cancel.is_cancelled() {
            inner.terminal = TerminalState::Committing;
            true
        } else {
            false
        }
    }

    /// Mark the job as durably committed after `sink.commit()` / `tmp.commit()` succeeded.
    pub fn mark_committed(&self) {
        let mut inner = self.budget.lock().unwrap_or_else(|e| e.into_inner());
        inner.terminal = TerminalState::Committed;
        self.state
            .store(JobState::Completed as u8, Ordering::Release);
        drop(inner);
        self.cond.notify_all();
    }

    pub fn finalize_state(&self) {
        let terminal = self
            .budget
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .terminal;
        let next = if self.has_error() || terminal == TerminalState::Failed {
            JobState::Failed
        } else if terminal == TerminalState::Committed {
            JobState::Completed
        } else if terminal == TerminalState::Cancelled || self.is_cancelled() {
            JobState::Cancelled
        } else {
            JobState::Running
        };
        self.state.store(next as u8, Ordering::Release);
    }

    pub fn progress(&self) -> ExportProgress {
        let total = if self.has_total.load(Ordering::Acquire) != 0 {
            Some(self.frames_total.load(Ordering::Acquire))
        } else {
            None
        };
        let inflight_bytes = self.budget.lock().unwrap_or_else(|e| e.into_inner()).used;
        ExportProgress {
            frames_total: total,
            frames_read: self.frames_read.load(Ordering::Acquire),
            frames_written: self.frames_written.load(Ordering::Acquire),
            bytes_written: self.bytes_written.load(Ordering::Acquire),
            inflight_bytes,
            state: JobState::from_u8(self.state.load(Ordering::Acquire)),
            elapsed: self.start.elapsed(),
        }
    }

    fn is_aborted(terminal: TerminalState) -> bool {
        matches!(
            terminal,
            TerminalState::Cancelled | TerminalState::Failed | TerminalState::Committed
        )
    }

    pub fn try_acquire(self: &Arc<Self>, bytes: usize) -> Result<BudgetPermit, AcquireError> {
        let bytes = bytes.max(1);
        let mut inner = self.budget.lock().unwrap_or_else(|e| e.into_inner());
        if Self::is_aborted(inner.terminal) {
            return Err(AcquireError::Cancelled);
        }
        if inner.closed {
            return Err(AcquireError::Closed);
        }
        if inner.used == 0 || inner.used.saturating_add(bytes) <= self.limit_bytes {
            inner.used = inner.used.saturating_add(bytes);
            return Ok(BudgetPermit {
                state: Arc::clone(self),
                bytes,
            });
        }
        Err(AcquireError::Full)
    }

    pub fn acquire_blocking(self: &Arc<Self>, bytes: usize) -> Result<BudgetPermit, AcquireError> {
        let bytes = bytes.max(1);
        let mut inner = self.budget.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if Self::is_aborted(inner.terminal) {
                return Err(AcquireError::Cancelled);
            }
            if inner.closed {
                return Err(AcquireError::Closed);
            }
            if inner.used == 0 || inner.used.saturating_add(bytes) <= self.limit_bytes {
                inner.used = inner.used.saturating_add(bytes);
                return Ok(BudgetPermit {
                    state: Arc::clone(self),
                    bytes,
                });
            }
            inner = self.cond.wait(inner).unwrap_or_else(|e| e.into_inner());
        }
    }

    pub fn acquire_deadline(
        self: &Arc<Self>,
        bytes: usize,
        deadline: Instant,
    ) -> Result<BudgetPermit, AcquireError> {
        let bytes = bytes.max(1);
        let mut inner = self.budget.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if Self::is_aborted(inner.terminal) {
                return Err(AcquireError::Cancelled);
            }
            if inner.closed {
                return Err(AcquireError::Closed);
            }
            if inner.used == 0 || inner.used.saturating_add(bytes) <= self.limit_bytes {
                inner.used = inner.used.saturating_add(bytes);
                return Ok(BudgetPermit {
                    state: Arc::clone(self),
                    bytes,
                });
            }
            let now = Instant::now();
            if now >= deadline {
                return Err(AcquireError::Timeout);
            }
            let (guard, wait_res) = self
                .cond
                .wait_timeout(inner, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            inner = guard;
            if wait_res.timed_out()
                && inner.used != 0
                && inner.used.saturating_add(bytes) > self.limit_bytes
            {
                if Self::is_aborted(inner.terminal) {
                    return Err(AcquireError::Cancelled);
                }
                if inner.closed {
                    return Err(AcquireError::Closed);
                }
                return Err(AcquireError::Timeout);
            }
        }
    }
}

/// Conservative heap-memory estimate for a `Frame`, used for byte-bounded backpressure.
pub fn estimate_frame_bytes(frame: &Frame) -> usize {
    let mut total: usize = 256;
    total = total.saturating_add(frame.numbers.len().saturating_mul(std::mem::size_of::<i32>()));
    total = total.saturating_add(frame.positions.len().saturating_mul(std::mem::size_of::<f64>()));
    if let Some(ref v) = frame.velocities {
        total = total.saturating_add(v.len().saturating_mul(std::mem::size_of::<f64>()));
    }
    if let Some(ref v) = frame.momenta {
        total = total.saturating_add(v.len().saturating_mul(std::mem::size_of::<f64>()));
    }
    if let Some(ref v) = frame.forces {
        total = total.saturating_add(v.len().saturating_mul(std::mem::size_of::<f64>()));
    }
    if let Some(ref v) = frame.magmoms {
        total = total.saturating_add(v.len().saturating_mul(std::mem::size_of::<f64>()));
    }
    if let Some(ref v) = frame.charges {
        total = total.saturating_add(v.len().saturating_mul(std::mem::size_of::<f64>()));
    }
    if let Some(ref v) = frame.masses {
        total = total.saturating_add(v.len().saturating_mul(std::mem::size_of::<f64>()));
    }
    if let Some(ref v) = frame.tags {
        total = total.saturating_add(v.len().saturating_mul(std::mem::size_of::<i32>()));
    }
    for c in &frame.constraints {
        total = total.saturating_add(match c {
            Constraint::FixAtoms { indices } => {
                indices.len().saturating_mul(std::mem::size_of::<u32>())
            }
            Constraint::FixCartesian { .. } | Constraint::FixScaled { .. } => {
                std::mem::size_of::<u32>() + 3
            }
            Constraint::Unknown { raw_json } => raw_json.len().saturating_add(32),
        });
    }
    for (k, v) in &frame.arrays {
        total = total.saturating_add(k.len().saturating_add(32));
        total = total.saturating_add(match v {
            ArrayData::I32 { data, .. } => data.len().saturating_mul(4),
            ArrayData::I64 { data, .. } => data.len().saturating_mul(8),
            ArrayData::F32 { data, .. } => data.len().saturating_mul(4),
            ArrayData::F64 { data, .. } => data.len().saturating_mul(8),
            ArrayData::Bool { data, .. } => data.len(),
            ArrayData::Str { data, .. } => data.iter().map(|s| s.len().saturating_add(24)).sum(),
        });
    }
    for (k, v) in &frame.info {
        total = total.saturating_add(k.len().saturating_add(32));
        total = total.saturating_add(estimate_meta_bytes(v));
    }
    total
}

fn estimate_meta_bytes(v: &MetaValue) -> usize {
    match v {
        MetaValue::Null | MetaValue::Bool(_) | MetaValue::Int(_) | MetaValue::Float(_) => 16,
        MetaValue::String(s) => s.len().saturating_add(24),
        MetaValue::IntVec(d) => d.len().saturating_mul(8).saturating_add(24),
        MetaValue::FloatVec(d) => d.len().saturating_mul(8).saturating_add(24),
        MetaValue::Matrix { data, .. } => data.len().saturating_mul(8).saturating_add(32),
        MetaValue::Json(j) => j.to_string().len().saturating_add(32),
    }
}
