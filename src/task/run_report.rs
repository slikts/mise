//! The JSON report `mise run --report-file` and `--report-dir` write when the run ends.
//!
//! Every task the run schedules is listed, in the order the run created it, with how it
//! ended. A task the run never reached stays `not_run`, so a reader can tell "skipped
//! because up to date" from "never started because something else failed".
//!
//! An entry is an occurrence: its index is bound to a graph node when the graph is scheduled
//! ([`RunReport::schedule_graph`]), and the job of that node starts that entry. Two parents
//! can run the same task, so the task alone does not say which entry a job belongs to.
//!
//! With `task.report_detail = "graph"` the report also has those indexes as IDs, the edges
//! between them and where each task came from.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

use eyre::Context;
use itertools::Itertools;
use serde::Serialize;

use crate::Result;
use crate::file::display_path;
use crate::task::{Deps, Task, TaskEdgeKind, TaskKey, task_key};

/// The env var that sets `mise run --report-dir`. The tasks a run starts get it, as each
/// nested `mise run` writes a file of its own there.
pub use mise_util::env::TASK_REPORT_DIR_ENV as REPORT_DIR_ENV;
/// Set alongside [`REPORT_DIR_ENV`] to the same path when a task passes its report directory
/// on, so the nested run knows it inherited the directory rather than being asked for it.
pub use mise_util::env::TASK_REPORT_DIR_INHERITED_ENV as REPORT_DIR_INHERITED_ENV;
/// The env var that sets `mise run --report-file`. mise removes it from the environment of
/// the tasks it runs, so a nested `mise run` does not overwrite the outer run's report.
pub use mise_util::env::TASK_REPORT_FILE_ENV as REPORT_FILE_ENV;
/// `<run_id>:<id>` of the task that started this `mise run`. Set for the tasks of a run whose
/// report has graph detail, and removed for those of any other, which have no ID to name.
pub(crate) use mise_util::env::TASK_REPORT_PARENT_ENV as REPORT_PARENT_ENV;

/// Bumped when a field changes meaning or goes away; new fields do not bump it.
const REPORT_VERSION: u32 = 1;

/// How one task ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskReportStatus {
    /// Ran and exited 0.
    Passed,
    /// Failed, then passed when it was retried.
    Flaky,
    /// Ran, or failed to start, and did not succeed.
    Failed,
    /// Stopped by an interrupt, by `--timeout`, or by mise after another task failed.
    Cancelled,
    /// Not run: sources up to date, `skip_if` met, or listed in `task.skip`.
    Skipped,
    /// Its result was restored from the artifact cache.
    Cached,
    /// Scheduled, but the run ended before it started.
    NotRun,
}

/// How the whole run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RunReportStatus {
    Passed,
    Failed,
    Cancelled,
    TimedOut,
}

/// One execution of a task. A task can run more than once in a run: two parents that each
/// run the same nested task get an entry each.
struct Entry {
    name: String,
    args: Vec<String>,
    /// The versions of a matrix cell, for a task that runs as one.
    matrix: Option<crate::task::task_matrix::MatrixCell>,
    status: TaskReportStatus,
    exit_code: Option<i32>,
    started: Option<(SystemTime, Instant)>,
    ended: Option<(SystemTime, Instant)>,
    /// Time spent waiting for the task's locks, in waits that are over.
    lock_wait: Duration,
    /// When the wait for a lock that is still going on began.
    lock_wait_since: Option<Instant>,
    /// How many times its commands ran, once they did.
    attempts: Option<u32>,
    /// The entry whose `run` started the graph this one is in.
    parent: Option<usize>,
    tags: Vec<String>,
    config_source: PathBuf,
    /// Where it runs, once its job resolved that.
    dir: Option<PathBuf>,
    /// The artifact cache key it was looked up under.
    cache_key: Option<String>,
}

impl Entry {
    /// Adds a wait still going on to `lock_wait`, ending it at `now`.
    fn end_lock_wait(&mut self, now: Instant) {
        if let Some(since) = self.lock_wait_since.take() {
            self.lock_wait += now.saturating_duration_since(since);
        }
    }
}

/// How the target of an [`Edge`] was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum Resolution {
    /// In the graph that declares the edge.
    Scheduled,
    /// Left out of that graph, because the task that started it had seen it finish.
    CompletedEarlier,
}

/// A declaration that links two entries.
#[derive(Debug, Serialize)]
struct Edge {
    from: usize,
    kind: TaskEdgeKind,
    to: Option<usize>,
    /// The name of the target when `to` cannot say which entry it is.
    #[serde(skip_serializing_if = "Option::is_none")]
    to_task: Option<String>,
    resolution: Resolution,
}

#[derive(Default)]
struct State {
    tasks: Vec<Entry>,
    edges: Vec<Edge>,
    timed_out: bool,
}

/// Collects what happened to each task of a run. Shared by the run and its task jobs, and
/// kept outside the run itself so a `--timeout` that drops the run can still write it.
pub struct RunReport {
    started: (SystemTime, Instant),
    state: Mutex<State>,
    /// Unique to the run, on any machine: runs on several can share a report directory.
    run_id: String,
    /// The report has graph detail.
    graph: bool,
    /// `--report-dir`.
    dir: Option<PathBuf>,
    /// The run got the directory from the task that started it.
    dir_inherited: bool,
}

#[derive(Serialize)]
struct TaskJson<'a> {
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<usize>,
    name: String,
    args: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    matrix: Option<&'a crate::task::task_matrix::MatrixCell>,
    status: TaskReportStatus,
    exit_code: Option<i32>,
    duration_ms: Option<u128>,
    started_at: Option<String>,
    ended_at: Option<String>,
    lock_wait_ms: Option<u128>,
    attempts: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    provenance: Option<TaskProvenanceJson<'a>>,
}

#[derive(Serialize)]
struct TaskProvenanceJson<'a> {
    parent: Option<usize>,
    tags: Vec<String>,
    config_source: String,
    dir: Option<String>,
    cache: CacheJson<'a>,
}

#[derive(Serialize)]
struct CacheJson<'a> {
    cache_key: Option<&'a str>,
    restored: bool,
}

#[derive(Serialize)]
struct RunJson<'a> {
    version: u32,
    status: RunReportStatus,
    started_at: String,
    ended_at: String,
    duration_ms: u128,
    tasks: Vec<TaskJson<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    provenance: Option<RunProvenanceJson<'a>>,
}

#[derive(Serialize)]
struct RunProvenanceJson<'a> {
    run_id: &'a str,
    /// The task of another run that started this one, as `<run_id>:<id>`.
    parent: Option<String>,
    edges: Vec<Edge>,
}

/// Redacts an argument as terminal output is, with every redaction the run registered by the
/// time the report is written: a task's own `redact = true` env values are registered only
/// when the task starts, after it was scheduled.
fn redact_arg(arg: &str) -> String {
    mise_util::redactions::redact_output_in_arg(arg)
}

fn redact_path(path: &Path) -> String {
    redact_arg(&path.to_string_lossy())
}

fn timestamp(time: SystemTime) -> String {
    jiff::Timestamp::try_from(time)
        .map(|t| t.to_string())
        .unwrap_or_default()
}

impl Default for RunReport {
    fn default() -> Self {
        Self::new()
    }
}

impl RunReport {
    pub fn new() -> Self {
        Self {
            started: (SystemTime::now(), Instant::now()),
            state: Mutex::new(State::default()),
            run_id: uuid::Uuid::new_v4().to_string(),
            graph: false,
            dir: None,
            dir_inherited: false,
        }
    }

    /// Adds IDs, edges and provenance to the report.
    pub fn with_graph(mut self, graph: bool) -> Self {
        self.graph = graph;
        self
    }

    /// Publishes the report in `dir`, an absolute path, under a name no other run uses.
    pub fn with_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.dir = dir;
        self
    }

    /// Only warns when the report cannot be written in the directory. Nobody asked the run for
    /// that report, and the task that started it may be in a sandbox that denies the write.
    pub fn with_dir_inherited(mut self, inherited: bool) -> Self {
        self.dir_inherited = inherited;
        self
    }

    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// Whether the report wants what only graph detail shows.
    pub(crate) fn has_graph(&self) -> bool {
        self.graph
    }

    /// What a `mise run` that the task `id` starts names as its parent.
    pub(crate) fn parent_ref(&self, id: usize) -> Option<String> {
        self.graph.then(|| format!("{}:{id}", self.run_id))
    }

    fn add(state: &mut State, task: &Task, parent: Option<usize>) -> usize {
        state.tasks.push(Entry {
            name: task.name.clone(),
            args: task.args.clone(),
            matrix: task.matrix_cell.clone(),
            status: TaskReportStatus::NotRun,
            exit_code: None,
            started: None,
            ended: None,
            lock_wait: Duration::ZERO,
            lock_wait_since: None,
            attempts: None,
            parent,
            tags: task.tags.clone(),
            config_source: task.config_source.clone(),
            dir: None,
            cache_key: None,
        });
        state.tasks.len() - 1
    }

    /// Lists every task `deps` will try to run and binds each to its entry. Each graph lists a
    /// task once, so a task two parents run is listed twice, and one that only one of them
    /// reaches stays `not_run` in the other. `parent` is the entry whose `run` made the graph.
    pub fn schedule_graph(&self, deps: &mut Deps, parent: Option<usize>) {
        let mut state = self.state.lock().unwrap();
        let ids: HashMap<TaskKey, usize> = deps
            .all_in_creation_order()
            .into_iter()
            .map(|task| (task_key(task), Self::add(&mut state, task, parent)))
            .collect();
        if self.graph {
            let edge = |from, to: &TaskKey, kind| {
                let (to_id, resolution) = match ids.get(to) {
                    Some(id) => (Some(*id), Resolution::Scheduled),
                    None => (deps.report_id(to), Resolution::CompletedEarlier),
                };
                Edge {
                    from,
                    kind,
                    to: to_id,
                    to_task: to_id.is_none().then(|| to.0.clone()),
                    resolution,
                }
            };
            if let Some(parent) = parent {
                let roots = deps.roots().iter();
                state
                    .edges
                    .extend(roots.map(|root| edge(parent, root, TaskEdgeKind::Run)));
            }
            // A task the graph left out made its own edges when it was scheduled.
            let declared = deps.declared_edges().iter().unique();
            state.edges.extend(
                declared.filter_map(|(from, to, kind)| Some(edge(*ids.get(from)?, to, *kind))),
            );
        }
        drop(state);
        deps.bind_report_ids(ids);
    }

    /// Records that the job of `task`, a node of `deps`, started, and returns its entry's ID.
    pub fn start_task(&self, deps: &Deps, task: &Task) -> usize {
        let id = deps
            .report_id(&task_key(task))
            .unwrap_or_else(|| Self::add(&mut self.state.lock().unwrap(), task, None));
        self.start(id);
        id
    }

    fn start(&self, id: usize) {
        self.state.lock().unwrap().tasks[id].started = Some((SystemTime::now(), Instant::now()));
    }

    /// Records the directory a started task runs in.
    pub(crate) fn record_dir(&self, id: usize, dir: PathBuf) {
        self.state.lock().unwrap().tasks[id].dir = Some(dir);
    }

    /// Records the key a started task is looked up under in the artifact cache.
    pub(crate) fn record_cache_key(&self, id: usize, key: &str) {
        self.state.lock().unwrap().tasks[id].cache_key = Some(key.to_string());
    }

    /// Records that a started task has to wait for a lock. A task still waiting when it
    /// ends, or when the report is written, waited until then.
    pub fn start_lock_wait(&self, id: usize) {
        self.state.lock().unwrap().tasks[id].lock_wait_since = Some(Instant::now());
    }

    /// Records that a task got the locks it was waiting for.
    pub fn end_lock_wait(&self, id: usize) {
        self.state.lock().unwrap().tasks[id].end_lock_wait(Instant::now());
    }

    /// Records how a started task ended. `NotRun` takes back the start of a task that was
    /// abandoned before it ran anything.
    pub fn finish(&self, id: usize, status: TaskReportStatus, exit_code: Option<i32>) {
        let mut state = self.state.lock().unwrap();
        let timed_out = state.timed_out;
        let entry = &mut state.tasks[id];
        if status == TaskReportStatus::NotRun {
            entry.status = status;
            entry.exit_code = None;
            entry.started = None;
            entry.ended = None;
            entry.lock_wait = Duration::ZERO;
            entry.lock_wait_since = None;
            entry.attempts = None;
            return;
        }
        let now = (SystemTime::now(), Instant::now());
        entry.started.get_or_insert(now);
        entry.ended = Some(now);
        entry.end_lock_wait(now.1);
        entry.exit_code = exit_code;
        // After `--timeout`, a task that fails was stopped by mise.
        entry.status = if timed_out && status == TaskReportStatus::Failed {
            TaskReportStatus::Cancelled
        } else if status == TaskReportStatus::Passed && entry.attempts.is_some_and(|n| n > 1) {
            TaskReportStatus::Flaky
        } else {
            status
        };
    }

    /// Records how many times a started task's commands ran.
    pub fn record_attempts(&self, id: usize, attempts: u32) {
        self.state.lock().unwrap().tasks[id].attempts = Some(attempts);
    }

    pub fn mark_timed_out(&self) {
        self.state.lock().unwrap().timed_out = true;
    }

    /// Builds the report. A task still running when the run ended was cancelled.
    pub fn to_json(&self, run_failed: bool, interrupted: bool) -> Result<String> {
        let mut state = self.state.lock().unwrap();
        let now = (SystemTime::now(), Instant::now());
        for entry in state.tasks.iter_mut() {
            if entry.started.is_some() && entry.ended.is_none() {
                entry.ended = Some(now);
                entry.end_lock_wait(now.1);
                entry.status = TaskReportStatus::Cancelled;
            }
        }
        let any = |status| state.tasks.iter().any(|e| e.status == status);
        let status = if state.timed_out {
            RunReportStatus::TimedOut
        } else if any(TaskReportStatus::Failed) {
            RunReportStatus::Failed
        } else if interrupted || any(TaskReportStatus::Cancelled) {
            RunReportStatus::Cancelled
        } else if run_failed {
            RunReportStatus::Failed
        } else {
            RunReportStatus::Passed
        };
        // In the order they started, then the tasks that never did, in schedule order.
        let tasks = state
            .tasks
            .iter()
            .enumerate()
            .sorted_by_key(|(_, e)| (e.started.is_none(), e.started.map(|(_, at)| at)))
            .map(|(id, e)| TaskJson {
                id: self.graph.then_some(id),
                name: match self.graph {
                    true => redact_arg(&e.name),
                    false => e.name.clone(),
                },
                args: e.args.iter().map(|arg| redact_arg(arg)).collect(),
                matrix: e.matrix.as_ref(),
                status: e.status,
                exit_code: e.exit_code,
                duration_ms: match (e.started, e.ended) {
                    (Some((_, start)), Some((_, end))) => Some((end - start).as_millis()),
                    _ => None,
                },
                started_at: e.started.map(|(t, _)| timestamp(t)),
                ended_at: e.ended.map(|(t, _)| timestamp(t)),
                lock_wait_ms: e.started.map(|_| e.lock_wait.as_millis()),
                attempts: e.attempts,
                provenance: self.graph.then(|| TaskProvenanceJson {
                    parent: e.parent,
                    tags: e.tags.iter().map(|tag| redact_arg(tag)).collect(),
                    config_source: redact_path(&e.config_source),
                    dir: e.dir.as_deref().map(redact_path),
                    cache: CacheJson {
                        cache_key: e.cache_key.as_deref(),
                        restored: e.status == TaskReportStatus::Cached,
                    },
                }),
            })
            .collect();
        let provenance = self.graph.then(|| RunProvenanceJson {
            run_id: &self.run_id,
            parent: std::env::var(REPORT_PARENT_ENV)
                .ok()
                .filter(|parent| !parent.is_empty()),
            edges: state
                .edges
                .iter()
                .map(|edge| Edge {
                    to_task: edge.to_task.as_deref().map(redact_arg),
                    ..*edge
                })
                .collect(),
        });
        let json = RunJson {
            version: REPORT_VERSION,
            status,
            started_at: timestamp(self.started.0),
            ended_at: timestamp(now.0),
            duration_ms: (now.1 - self.started.1).as_millis(),
            tasks,
            provenance,
        };
        Ok(serde_json::to_string_pretty(&json)? + "\n")
    }

    /// Publishes `json` in the report directory, if there is one. The file is renamed into
    /// place when it is whole, from a name that does not end in `.json`.
    fn publish(&self, json: &str) -> Result<()> {
        let Some(dir) = &self.dir else {
            return Ok(());
        };
        let path = dir.join(format!("{}.json", self.run_id));
        let written = crate::file::create_dir_all(dir)
            .and_then(|_| crate::file::write_atomic(&path, json))
            .wrap_err_with(|| format!("failed to write {}", display_path(&path)));
        match written {
            Err(err) if self.dir_inherited => {
                warn!("{err:#}");
                Ok(())
            }
            written => written,
        }
    }
}

/// Writes a run's report once, when the run returns or when its future is dropped.
///
/// A Ctrl-C before the tasks start (while tools install, say) makes mise drop the command's
/// future instead of letting it return, so the write must also happen on drop. That run is
/// reported as cancelled.
pub struct RunReportWriter {
    /// `--report-file`. The report directory is the report's own.
    path: Option<PathBuf>,
    report: Arc<RunReport>,
    written: bool,
    child_report_dir: Option<tempfile::TempDir>,
}

impl RunReportWriter {
    pub fn new(path: Option<PathBuf>, report: Arc<RunReport>) -> Self {
        Self {
            path,
            report,
            written: false,
            child_report_dir: None,
        }
    }

    /// `--report-dir`, which a `mise` child publishes its report in by itself.
    pub fn report_dir(&self) -> Option<&Path> {
        self.report.dir()
    }

    /// Whether [`Self::report_dir`] was inherited from an enclosing task run.
    pub fn report_dir_inherited(&self) -> bool {
        self.report.dir_inherited
    }

    /// Gives the child a private staging path. The writer keeps it through
    /// cancellation, even if the worktree containing the tasks is removed first.
    pub fn stage_child_report(&mut self, base: &Path) -> Result<PathBuf> {
        let mut builder = tempfile::Builder::new();
        builder.prefix("task-report-");
        #[cfg(unix)]
        builder.permissions(std::os::unix::fs::PermissionsExt::from_mode(0o700));
        let dir = builder
            .tempdir_in(base)
            .wrap_err("failed to create a directory for the child task report")?;
        let path = dir.path().join("report.json");
        self.child_report_dir = Some(dir);
        Ok(path)
    }

    /// Writes the report for a run that returned.
    pub fn finish(mut self, run_failed: bool, interrupted: bool) -> Result<()> {
        self.written = true;
        self.write(run_failed, interrupted)
    }

    fn write(&self, run_failed: bool, interrupted: bool) -> Result<()> {
        if let Some(dir) = &self.child_report_dir {
            match std::fs::read(dir.path().join("report.json")) {
                // It is in the report directory already: a run writes its file last.
                Ok(bytes) => return self.write_file(&bytes),
                // The child may have failed or been interrupted before writing.
                Err(err) if err.kind() == std::io::ErrorKind::NotFound && run_failed => {}
                Err(err) => {
                    self.write_own(true, interrupted)?;
                    return Err(err).wrap_err("failed to read the child task report");
                }
            }
        }
        self.write_own(run_failed, interrupted)
    }

    /// Writes this run's report wherever it was asked for, one place failing or not.
    fn write_own(&self, run_failed: bool, interrupted: bool) -> Result<()> {
        let json = self.report.to_json(run_failed, interrupted)?;
        let published = self.report.publish(&json);
        self.write_file(json.as_bytes())?;
        published
    }

    /// Replaces the report file atomically, so a reader never sees half.
    fn write_file(&self, bytes: &[u8]) -> Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        crate::file::write_atomic(path, bytes)
            .wrap_err_with(|| format!("failed to write {}", display_path(path)))
    }
}

impl Drop for RunReportWriter {
    fn drop(&mut self) {
        if self.written {
            return;
        }
        if let Err(err) = self.write(true, true) {
            warn!("{err:#}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task(name: &str) -> Task {
        Task {
            name: name.to_string(),
            ..Default::default()
        }
    }

    fn schedule(report: &RunReport, task: &Task) -> usize {
        RunReport::add(&mut report.state.lock().unwrap(), task, None)
    }

    fn start(report: &RunReport, task: &Task) -> usize {
        let id = schedule(report, task);
        report.start(id);
        id
    }

    fn report_json(report: &RunReport, run_failed: bool) -> serde_json::Value {
        serde_json::from_str(&report.to_json(run_failed, false).unwrap()).unwrap()
    }

    #[test]
    fn lists_tasks_in_schedule_order_with_their_status() {
        let report = RunReport::new();
        let (a, c) = (task("a"), task("c"));
        let b = Task {
            args: vec!["x".to_string()],
            ..task("b")
        };
        let a = schedule(&report, &a);
        let b = schedule(&report, &b);
        schedule(&report, &c);
        report.start(b);
        report.finish(b, TaskReportStatus::Failed, Some(3));
        // Two starts in the same tick would keep schedule order.
        std::thread::sleep(std::time::Duration::from_millis(2));
        report.start(a);
        report.finish(a, TaskReportStatus::Passed, Some(0));

        let json = report_json(&report, true);
        assert_eq!(json["status"], "failed");
        assert_eq!(json["version"], 1);
        let tasks = json["tasks"].as_array().unwrap();
        // Started tasks in start order, then the rest in schedule order.
        let names: Vec<_> = tasks.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["b", "a", "c"]);
        assert_eq!(tasks[0]["status"], "failed");
        assert_eq!(tasks[0]["exit_code"], 3);
        assert_eq!(tasks[0]["args"][0], "x");
        assert!(tasks[0]["duration_ms"].is_u64());
        assert_eq!(tasks[1]["status"], "passed");
        assert_eq!(tasks[2]["status"], "not_run");
        assert!(tasks[2]["started_at"].is_null());
        assert!(tasks[2]["duration_ms"].is_null());
    }

    #[test]
    fn a_task_that_passes_on_a_retry_is_flaky() {
        let report = RunReport::new();
        let (a, b, c) = (task("a"), task("b"), task("c"));
        let id = start(&report, &a);
        report.record_attempts(id, 2);
        report.finish(id, TaskReportStatus::Passed, Some(0));
        let id = start(&report, &b);
        report.record_attempts(id, 3);
        report.finish(id, TaskReportStatus::Failed, Some(1));
        let id = start(&report, &c);
        report.record_attempts(id, 1);
        report.finish(id, TaskReportStatus::Passed, Some(0));

        let json = report_json(&report, true);
        let status = |name: &str| {
            let task = json["tasks"]
                .as_array()
                .unwrap()
                .iter()
                .find(|t| t["name"] == name)
                .unwrap();
            (task["status"].clone(), task["attempts"].clone())
        };
        assert_eq!(status("a"), ("flaky".into(), 2.into()));
        assert_eq!(status("b"), ("failed".into(), 3.into()));
        assert_eq!(status("c"), ("passed".into(), 1.into()));
    }

    #[test]
    fn a_task_still_running_at_a_timeout_is_cancelled() {
        let report = RunReport::new();
        let a = task("a");
        start(&report, &a);
        report.mark_timed_out();

        let json = report_json(&report, true);
        assert_eq!(json["status"], "timed_out");
        assert_eq!(json["tasks"][0]["status"], "cancelled");
        assert!(json["tasks"][0]["ended_at"].is_string());
    }

    #[test]
    fn counts_lock_waits_and_only_them() {
        let report = RunReport::new();
        let (a, b, c) = (task("a"), task("b"), task("c"));
        schedule(&report, &c);
        let id = start(&report, &a);
        // Two waits add up; the time between them is not one. The instants are given, so
        // the sum is exact however the test is scheduled.
        let t0 = Instant::now();
        for start in [0, 1000] {
            let entry = &mut report.state.lock().unwrap().tasks[id];
            entry.lock_wait_since = Some(t0 + Duration::from_millis(start));
            entry.end_lock_wait(t0 + Duration::from_millis(start + 20));
        }
        report.finish(id, TaskReportStatus::Passed, Some(0));
        let id = start(&report, &b);
        report.finish(id, TaskReportStatus::Passed, Some(0));

        let json = report_json(&report, false);
        assert_eq!(json["tasks"][0]["lock_wait_ms"], 40);
        assert_eq!(json["tasks"][1]["lock_wait_ms"], 0);
        assert!(json["tasks"][2]["lock_wait_ms"].is_null());
    }

    #[test]
    fn a_wait_cut_short_by_the_end_of_the_run_counts() {
        let report = RunReport::new();
        let (a, b) = (task("a"), task("b"));
        // One task fails while waiting, one is still waiting when the report is written.
        let failed = start(&report, &a);
        report.start_lock_wait(failed);
        std::thread::sleep(Duration::from_millis(20));
        report.finish(failed, TaskReportStatus::Failed, Some(1));
        let waiting = start(&report, &b);
        report.start_lock_wait(waiting);
        std::thread::sleep(Duration::from_millis(20));

        let json = report_json(&report, true);
        for task in json["tasks"].as_array().unwrap() {
            assert!(task["lock_wait_ms"].as_u64().unwrap() >= 20, "{task}");
        }
    }

    #[test]
    fn a_task_killed_by_the_timeout_is_cancelled() {
        let report = RunReport::new();
        let a = task("a");
        let id = start(&report, &a);
        report.mark_timed_out();
        report.finish(id, TaskReportStatus::Failed, None);

        assert_eq!(
            report_json(&report, true)["tasks"][0]["status"],
            "cancelled"
        );
    }

    #[test]
    fn a_task_abandoned_before_it_started_is_not_run() {
        let report = RunReport::new();
        let a = task("a");
        let id = start(&report, &a);
        report.finish(id, TaskReportStatus::NotRun, None);

        let json = report_json(&report, false);
        assert_eq!(json["tasks"][0]["status"], "not_run");
        assert!(json["tasks"][0]["started_at"].is_null());
    }

    #[test]
    fn skipped_and_cached_tasks_pass_the_run() {
        let report = RunReport::new();
        let (a, b) = (task("a"), task("b"));
        let id = start(&report, &a);
        report.finish(id, TaskReportStatus::Skipped, None);
        let id = start(&report, &b);
        report.finish(id, TaskReportStatus::Cached, None);

        let json = report_json(&report, false);
        assert_eq!(json["status"], "passed");
        assert_eq!(json["tasks"][0]["status"], "skipped");
        assert_eq!(json["tasks"][1]["status"], "cached");
    }

    #[test]
    fn arguments_get_the_redactions_registered_after_scheduling() {
        let report = RunReport::new();
        let a = Task {
            args: vec![
                "run-report-late-secret-4f1c".to_string(),
                "https://user:pw@example.com/x".to_string(),
            ],
            ..task("a")
        };
        schedule(&report, &a);
        // A task's `redact = true` env values are registered when it starts.
        {
            let mut redactor = mise_util::redactions::GLOBAL_REDACTOR.lock().unwrap();
            *redactor = redactor.with_additional(["run-report-late-secret-4f1c".to_string()]);
        }

        let json = report_json(&report, false);
        let args = json["tasks"][0]["args"].to_string();
        assert!(!args.contains("run-report-late-secret-4f1c"), "{args}");
        assert!(!args.contains("pw@"), "{args}");
    }

    /// A secret that is a whole URL is matched in the argument as written,
    /// before its query token is marked, so its host and path stay hidden.
    #[test]
    fn an_argument_that_is_a_registered_url_is_hidden_whole() {
        let url = "https://run-report-host-7d2e.example/private?token=T&path=HIDDEN";
        let report = RunReport::new();
        schedule(
            &report,
            &Task {
                args: vec![url.to_string()],
                ..task("a")
            },
        );
        {
            let mut redactor = mise_util::redactions::GLOBAL_REDACTOR.lock().unwrap();
            *redactor = redactor.with_additional([url.to_string()]);
        }

        let json = report_json(&report, false);
        assert_eq!(json["tasks"][0]["args"][0], "[redacted]");
    }

    #[test]
    fn a_dropped_writer_reports_a_cancelled_run() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("report.json");
        let report = Arc::new(RunReport::new());
        schedule(&report, &task("a"));
        drop(RunReportWriter::new(Some(path.clone()), report));

        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(json["status"], "cancelled");
        assert_eq!(json["tasks"][0]["status"], "not_run");
    }

    #[test]
    fn a_finished_writer_writes_once() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("report.json");
        let writer = RunReportWriter::new(Some(path.clone()), Arc::new(RunReport::new()));
        writer.finish(false, false).unwrap();

        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        assert_eq!(json["status"], "passed");
    }

    #[test]
    fn each_execution_of_a_task_gets_its_own_entry() {
        let report = RunReport::new();
        let a = task("a");
        // Two parents schedule and run the same nested task at the same time.
        let first = schedule(&report, &a);
        let second = schedule(&report, &a);
        report.start(first);
        report.start(second);
        report.finish(first, TaskReportStatus::Failed, Some(1));
        report.finish(second, TaskReportStatus::Passed, Some(0));

        let json = report_json(&report, true);
        assert_eq!(json["status"], "failed");
        let statuses: Vec<_> = json["tasks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["status"].as_str().unwrap())
            .collect();
        assert_eq!(statuses, ["failed", "passed"]);
    }

    #[test]
    fn a_task_scheduled_twice_and_run_once_keeps_a_not_run_entry() {
        let report = RunReport::new();
        let a = task("a");
        let id = schedule(&report, &a);
        schedule(&report, &a);
        report.start(id);
        report.finish(id, TaskReportStatus::Passed, Some(0));

        let json = report_json(&report, false);
        let statuses: Vec<_> = json["tasks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["status"].as_str().unwrap())
            .collect();
        assert_eq!(statuses, ["passed", "not_run"]);
    }

    #[test]
    fn a_run_that_fails_before_any_task_is_failed() {
        let json = report_json(&RunReport::new(), true);
        assert_eq!(json["status"], "failed");
        assert_eq!(json["tasks"].as_array().unwrap().len(), 0);
    }

    /// The complete reports in `dir`, panicking on one that is not whole.
    fn read_reports(dir: &Path) -> Vec<serde_json::Value> {
        std::fs::read_dir(dir)
            .unwrap()
            .map(|file| file.unwrap().path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "json"))
            .map(|path| {
                let bytes = std::fs::read(&path).unwrap();
                serde_json::from_slice(&bytes)
                    .unwrap_or_else(|err| panic!("{} is not whole: {err}", path.display()))
            })
            .collect()
    }

    #[test]
    fn a_reader_of_the_report_directory_never_sees_a_partial_report() {
        const WRITERS: usize = 4;
        const RUNS: usize = 10;
        let dir = tempfile::tempdir().unwrap();
        // Long enough to need many writes, and written many times over while being read.
        let long = Task {
            args: vec!["x".repeat(1024); 1024],
            ..task("a")
        };
        let reads = std::thread::scope(|scope| {
            let writers: Vec<_> = (0..WRITERS)
                .map(|_| {
                    scope.spawn(|| {
                        for _ in 0..RUNS {
                            let report = RunReport::new().with_dir(Some(dir.path().to_path_buf()));
                            schedule(&report, &long);
                            RunReportWriter::new(None, Arc::new(report))
                                .finish(false, false)
                                .unwrap();
                        }
                    })
                })
                .collect();
            let mut reads = 0;
            while writers.iter().any(|writer| !writer.is_finished()) {
                reads += read_reports(dir.path()).len();
            }
            reads
        });
        assert!(reads > 0, "nothing was read while reports were written");
        assert_eq!(read_reports(dir.path()).len(), WRITERS * RUNS);
        // Nothing else is left behind, such as a temporary file.
        assert_eq!(
            std::fs::read_dir(dir.path()).unwrap().count(),
            WRITERS * RUNS
        );
    }

    #[test]
    fn a_report_file_that_cannot_be_written_does_not_stop_the_directory_report() {
        let root = tempfile::tempdir().unwrap();
        let reports = root.path().join("reports");
        let report = Arc::new(RunReport::new().with_dir(Some(reports.clone())));
        let missing = root.path().join("missing/report.json");
        let err = RunReportWriter::new(Some(missing), report)
            .finish(false, false)
            .unwrap_err();
        assert!(err.to_string().starts_with("failed to write"), "{err}");
        assert_eq!(read_reports(&reports).len(), 1);
    }

    /// With `mise run --at`, the child publishes its report in the directory itself, and this
    /// writer only does when the child wrote none.
    #[test]
    fn the_directory_gets_one_report_whether_or_not_a_child_wrote_it() {
        for child_wrote in [true, false] {
            let root = tempfile::tempdir().unwrap();
            let (reports, file) = (root.path().join("reports"), root.path().join("file.json"));
            let new = |path| {
                let report = RunReport::new().with_dir(Some(reports.clone()));
                RunReportWriter::new(Some(path), Arc::new(report))
            };
            let mut writer = new(file.clone());
            let staged = writer.stage_child_report(root.path()).unwrap();
            if child_wrote {
                new(staged).finish(true, false).unwrap();
            }
            writer.finish(true, false).unwrap();

            let published = read_reports(&reports);
            assert_eq!(published.len(), 1);
            let copy: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&file).unwrap()).unwrap();
            assert_eq!(copy, published[0]);
        }
    }
}
