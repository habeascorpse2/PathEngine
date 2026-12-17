//! Script and engine console log buffer.

use std::time::Instant;

/// Severity level for a [`LogEntry`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LogLevel {
    Info,
    Warn,
    Error,
}

/// A single timestamped entry recorded in [`ConsoleLog`].
#[derive(Debug, Clone, PartialEq)]
pub struct LogEntry {
    pub timestamp_sec: f64,
    pub level: LogLevel,
    pub source: String,
    pub message: String,
}

/// In-memory console log shared between the scripting runtime and editor UI.
#[derive(Debug, Clone)]
pub struct ConsoleLog {
    entries: Vec<LogEntry>,
    start_time: Instant,
    sim_time_sec: Option<f64>,
}

impl Default for ConsoleLog {
    fn default() -> Self {
        Self::new()
    }
}

impl ConsoleLog {
    /// Creates an empty [`ConsoleLog`] anchored at the current instant.
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            start_time: Instant::now(),
            sim_time_sec: None,
        }
    }

    /// Temporarily overrides timestamps with a simulation time in seconds, or `None` to
    /// fall back to wall-clock elapsed time since creation.
    pub fn set_sim_time(&mut self, time_sec: Option<f64>) {
        self.sim_time_sec = time_sec;
    }

    /// Records an informational log entry.
    pub fn info(&mut self, source: impl Into<String>, message: impl Into<String>) {
        self.push(LogLevel::Info, source, message);
    }

    /// Records a warning log entry.
    pub fn warn(&mut self, source: impl Into<String>, message: impl Into<String>) {
        self.push(LogLevel::Warn, source, message);
    }

    /// Records an error log entry.
    pub fn error(&mut self, source: impl Into<String>, message: impl Into<String>) {
        self.push(LogLevel::Error, source, message);
    }

    /// Records a log entry at the given [`LogLevel`].
    pub fn log(&mut self, level: LogLevel, source: impl Into<String>, message: impl Into<String>) {
        self.push(level, source, message);
    }

    /// Returns all recorded log entries in chronological order.
    #[inline]
    pub fn entries(&self) -> &[LogEntry] {
        &self.entries
    }

    /// Clears all recorded log entries.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Returns the number of recorded entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if no entries have been recorded.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn push(&mut self, level: LogLevel, source: impl Into<String>, message: impl Into<String>) {
        let source = source.into();
        let message = message.into();
        let timestamp_sec = self
            .sim_time_sec
            .unwrap_or_else(|| self.start_time.elapsed().as_secs_f64());

        match level {
            LogLevel::Info => log::info!("[{source}] {message}"),
            LogLevel::Warn => log::warn!("[{source}] {message}"),
            LogLevel::Error => log::error!("[{source}] {message}"),
        }

        self.entries.push(LogEntry {
            timestamp_sec,
            level,
            source,
            message,
        });
    }
}
